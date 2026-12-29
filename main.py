"""Exact batched Lights Out solver."""

import os


BLOCK = 3200
MAX_SIDE = 16  # Also exercise larger grids than the judging range of 3..10.


def chase(h, w, lights, first):
    """Force the next h rows, given an initial press row."""
    above = [0] * w
    current = first
    presses = first.copy()
    for i in range(0, h*w, w):
        padded = [0, *current, 0]
        below = [lights[i+j] ^ above[j] ^ padded[j] ^ padded[j+1] ^ padded[j+2]
                 for j in range(w)]
        presses.extend(below)
        above, current = current, below
    return presses


def first_row(h, w, lights, shift, lights_mask):
    # In the high bits chase the coefficients of each first-row variable.
    # The low bits simultaneously chase every board with an empty first row.
    variables = [1 << (shift+i) for i in range(w)]
    residual = chase(h, w, lights, variables)[-w:]
    pivots = [0] * w
    for row in residual:
        while row.bit_length() > shift:
            j = row.bit_length() - shift - 1
            if not pivots[j]:
                pivots[j] = row
                break
            row ^= pivots[j]
        else:
            if row:
                raise ValueError("unsolvable board")

    first = []
    count = 1
    for row in pivots:
        if row:
            value = row & lights_mask
            flags = row >> shift
            for i, previous in enumerate(first):
                if flags >> i & 1:
                    value ^= previous
            first.append(value)
        else:
            # Reuse the high bits for the free variables in the second chase.
            first.append(count << shift)
            count *= 2
    return first, count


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
            sizes[start] = 1
            for i in range(start, mid):
                a, b = costs[i], costs[i+half]
                costs[i] = a + b
                costs[i+half] = a - b
        half *= 2
    return costs


def minimize(presses, flags, count, ones, bits):
    costs = weights(presses, flags, count, ones)
    # Keep costs doubled. Two solutions differ by a nullspace vector,
    # so their weights differ by at most its support. For 9x9 this is
    # at most 48 cells and for 8x9 (or 9x8) it is 30. Other singular
    # contest boards have fewer than 64 cells.
    best = costs[0]
    winner = 0
    guard = ones << (bits - 1)
    full = (1 << bits) - 1
    for choice in range(1, count):
        weight = costs[choice]
        # A borrow from the preceding lane can subtract one. Since
        # costs are even and the difference fits a signed lane, this
        # can only change which of two tied minima we choose.
        better = ((weight - best) & guard) >> (bits - 1)
        mask = better * full
        best ^= (best ^ weight) & mask
        winner ^= (winner & mask) ^ (choice * better)

    changes = [0]
    for i in range(count.bit_length() - 1):
        toggle = (winner >> i) & ones
        changes += [c ^ toggle for c in changes]
    return [p ^ changes[f] for p, f in zip(presses, flags)]


def batch(h, w, boards, record, prefix):
    """Transpose fixed-size records into one packed integer per cell."""
    n = len(boards)
    data = b"".join(boards)
    # The extra-wide extension also allows larger weight differences.
    spacing = 1 if h*w < 64 or (h <= 10 and w <= 10) else 2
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

    shift = spacing * n * 8
    first, count = first_row(h, w, lights, shift, ones)
    presses = chase(h-1, w, lights, first)
    if count > 1:
        flags = [p >> shift for p in presses]
        presses = [p & ones for p in presses]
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


def solve(records):
    # Each record starts with the width and ends with the next height.
    # Bucket the two possible lengths separately to avoid a branch per board.
    table = [None] * 58
    limit = MAX_SIDE * (MAX_SIDE + 1) + 6
    wide = []
    table[49] = [wide] * limit
    groups = []
    for w in range(3, MAX_SIDE + 1):
        prefix = 2 if w < 10 else 3
        row = table[48+w if w < 10 else w-10] = [None] * limit
        for h in range(3, MAX_SIDE + 1):
            size = h * (w+1) + prefix + 1
            boards = row[size] = []
            extra = row[size+1] = []
            groups.append((h, w, boards, extra, size, prefix))
    order = [table[r[0]][len(r)] for r in records]
    # append always returns None, so any exhausts the map without a result list.
    any(map(list.append, order, records))
    records.clear()
    wide_order = [table[r[1]-48][len(r)] for r in wide]
    any(map(list.append, wide_order, wide))
    wide.clear()

    # Reuse each list as a stack. Each position in order points at the
    # stack from which the corresponding answer should be taken.
    for h, w, boards, extra, size, prefix in groups:
        if extra:
            boards.extend([r[:-1] for r in extra])
        if not boards:
            continue
        # Bound the working set of the transform even for a very common size.
        if len(boards) <= BLOCK:
            boards[:] = batch(h, w, boards, size, prefix)
        else:
            for i in range(0, len(boards), BLOCK):
                boards[i:i+BLOCK] = batch(h, w, boards[i:i+BLOCK], size, prefix)
        if extra:
            n = len(extra)
            extra[:] = boards[-n:]
            del boards[-n:]
            extra.reverse()
        boards.reverse()
    wide.extend(map(list.pop, wide_order))
    wide.reverse()
    return order


def main():
    source = os.getenv("MAKEFUN_INPUT_DIR", "/input")
    target = os.getenv("MAKEFUN_OUTPUT_DIR", "/output")
    name, = os.listdir(source)
    with open(source + "/" + name, "rb") as f:
        records = f.read().split(b" ")
    records.pop(0)  # count and first height
    records[-1] += b"0"  # dummy next height
    order = solve(records)
    with open(target + "/" + name[:-3] + ".out", "wb") as f:
        for i in range(0, len(order), 8192):
            f.write(b"".join(map(list.pop, order[i:i+8192])))


if __name__ == "__main__":
    main()
