"""Exact batched Lights Out solver."""

import os


BLOCK = 2048
MAX_SIDE = 16  # Also exercise larger grids than the judging range of 3..10.


def chase(h, w, lights, first):
    """Return the presses and the extra row needed to clear the last row."""
    above = [0] * w
    current = first
    presses = []
    for i in range(0, h*w, w):
        presses.extend(current)
        padded = [0, *current, 0]
        below = [lights[i+j] ^ above[j] ^ padded[j] ^ padded[j+1] ^ padded[j+2]
                 for j in range(w)]
        above, current = current, below
    return presses, current


def first_row(h, w, lights):
    _, residual = chase(h, w, lights, [0] * w)
    _, matrix = chase(h, w, [0] * (h*w), [1 << i for i in range(w)])
    # One coefficient mask per equation, one packed RHS for the whole batch.
    pivots = {}
    for row, rhs in zip(matrix, residual):
        while row:
            j = row.bit_length() - 1
            if j not in pivots:
                pivots[j] = row, rhs
                break
            other, value = pivots[j]
            row ^= other
            rhs ^= value
        else:
            if rhs:
                raise ValueError("unsolvable board")

    first = []
    basis = []
    count = 1
    for j in range(w):
        if j in pivots:
            row, value = pivots[j]
            flags = 0
            for i in range(j):
                if row >> i & 1:
                    flags ^= basis[i]
                    value ^= first[i]
            first.append(value)
            basis.append(flags)
        else:
            first.append(0)
            basis.append(count)
            count *= 2
    return first, basis, count


def weights(presses, flags, count, ones):
    """All candidate weights via a sparse Walsh-Hadamard transform."""
    costs = [0] * count
    sizes = [0] * count
    for p, f in zip(presses, flags):
        costs[f] += p
        sizes[f] += 1

    # A group with s cells and p presses contributes 2p-s to the
    # signed sum. Toggling the group simply negates that contribution.
    for i, size in enumerate(sizes):
        if size:
            costs[i] = (costs[i] << 1) - size * ones
    # The constant term shifts every transformed result to twice the
    # press count. Intermediate signed sums need no lane masking since
    # the transform uses only addition and subtraction.
    costs[0] += len(presses) * ones
    half = 1
    while half < count:
        for start in range(0, count, 2*half):
            mid = start + half
            if not sizes[mid]:
                costs[mid:mid+half] = costs[start:mid]
                continue
            sizes[start] += sizes[mid]
            for i in range(start, mid):
                a, b = costs[i], costs[i+half]
                costs[i] = a + b
                costs[i+half] = a - b
        half *= 2
    return [x >> 1 for x in costs]


def minimize(presses, flags, count, ones, bits):
    costs = weights(presses, flags, count, ones)
    best = costs[0]
    winner = 0
    guard = ones << (bits - 1)
    full = (1 << bits) - 1
    for choice in range(1, count):
        weight = costs[choice]
        # Compare all lanes without letting a borrow cross a lane boundary.
        better = ((best + guard - weight) & guard) >> (bits - 1)
        mask = better * full
        best ^= (best ^ weight) & mask
        winner = (winner ^ (winner & mask)) | (choice * better)

    changes = [0]
    for i in range(count.bit_length() - 1):
        toggle = (winner >> i) & ones
        changes += [c ^ toggle for c in changes]
    return [p ^ changes[f] for p, f in zip(presses, flags)]


def batch(h, w, boards, record, prefix):
    """Transpose fixed-size records into one packed integer per cell."""
    n = len(boards)
    data = b"".join(boards)
    # Each board gets one byte, or two if its weight needs the guard bit.
    spacing = 1 if h*w < 128 else 2
    ones = int.from_bytes((b"\1" + bytes(spacing-1)) * n, "little")
    offsets = [r*(w+1)+c for r in range(h) for c in range(w)]
    lights = []
    for i in offsets:
        column = data[prefix+i::record]
        if spacing > 1:
            wide = bytearray(2*n)
            wide[::2] = column
            column = wide
        lights.append(int.from_bytes(column, "little") & ones)

    first, basis, count = first_row(h, w, lights)
    presses, _ = chase(h, w, lights, first)
    if count > 1:
        flags, _ = chase(h, w, [0] * (h*w), basis)
        presses = minimize(presses, flags, count, ones, spacing*8)

    stride = h * (w + 1) + 1
    output = bytearray(b"\n" * (stride-1) + b"\0") * n
    ascii_zero = 48 * ones
    if spacing == 1:
        for i, p in zip(offsets, presses):
            output[i::stride] = (p | ascii_zero).to_bytes(n, "little")
    else:
        for i, p in zip(offsets, presses):
            output[i::stride] = (p | ascii_zero).to_bytes(2*n, "little")[::2]
    answers = bytes(output).split(b"\0")
    answers.pop()
    return answers


def solve(data):
    # A space occurs only in a header. A split record contains the width,
    # all rows, and the next height. Its length and width determine h.
    records = data.split(b" ")
    records[-1] += b"0"  # dummy next height
    # Widths 3..9 start with different digits. For 10..16 use the
    # second digit as an index in the unused low part of the table.
    max_record = MAX_SIDE * (MAX_SIDE + 1) + 4
    table = [[None] * (max_record + 1) for _ in range(ord("9") + 1)]
    table[ord("1")] = None
    order = []
    groups = []
    it = iter(records)
    next(it)
    for record in it:
        # Keep exactly one trailing digit, even before a two-digit height.
        if record[-2] != 10:
            record = record[:-1]
        row = table[record[0]]
        if row is None:
            row = table[record[1] - 48]
        key = len(record)
        boards = row[key]
        if boards is None:
            prefix = record.index(b"\n") + 1
            w = int(record[:prefix])
            h = (len(record) - prefix) // (w + 1)
            boards = row[key] = []
            groups.append((h, w, boards, key, prefix))
        boards.append(record)
        order.append(boards)
    del records

    # Reuse each list as a stack. Each position in order points at the
    # stack from which the corresponding answer should be taken.
    for h, w, boards, size, prefix in groups:
        # Bound the working set of the transform even for a very common size.
        if len(boards) <= BLOCK:
            boards[:] = batch(h, w, boards, size, prefix)
        else:
            for i in range(0, len(boards), BLOCK):
                boards[i:i+BLOCK] = batch(h, w, boards[i:i+BLOCK], size, prefix)
        boards.reverse()
    return order


def main():
    source = os.getenv("MAKEFUN_INPUT_DIR", "/input")
    target = os.getenv("MAKEFUN_OUTPUT_DIR", "/output")
    name, = os.listdir(source)
    with open(source + "/" + name, "rb") as f:
        order = solve(f.read())
    with open(target + "/" + name[:-3] + ".out", "wb") as f:
        for i in range(0, len(order), 4096):
            f.write(b"".join(map(list.pop, order[i:i+4096])))


if __name__ == "__main__":
    main()
