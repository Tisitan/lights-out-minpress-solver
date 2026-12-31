"""Exact batched Lights Out solver."""

import os
from itertools import batched


BLOCK = 4608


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
    """Score each pair of solutions differing in the last free variable."""
    costs = [0] * count
    active = [False] * count
    # Give each cell a baseline cost of one, then add +1 for a press
    # or -1 for a non-press. Toggling a group negates its contribution.
    # Bias the two halves for the final minimum described below.
    pairs = count // 2
    guard = ones << 7
    costs[0] = (len(presses) - 127) * ones
    costs[pairs] = guard
    active[0] = active[pairs] = True
    for p, f in zip(presses, flags):
        costs[f] += p - (p ^ ones)
        active[f] = True

    # Run the sparse Walsh-Hadamard transform up to the last stage.
    # Linear operations are exact even with signed intermediate values.
    half = 1
    while half < pairs:
        for start in range(0, count, 2*half):
            mid = start + half
            if not active[mid]:
                costs[mid:mid+half] = costs[start:mid]
                continue
            if not active[start]:
                active[start] = True
                for i in range(start, mid):
                    b = costs[i+half]
                    costs[i], costs[i+half] = b, -b
                continue
            for i in range(start, mid):
                a, b = costs[i], costs[i+half]
                costs[i] = a + b
                costs[i+half] = a - b
        half *= 2
    # The usual last step gives A+B and A-B, twice the two press counts.
    # We have a = A-127 and b = B+128. B sums at most 81 signs, so b
    # fits in one byte and its high bit is set exactly when B >= 0.
    # Adding b to a gives A+B+1. Complementing b first gives A-B.
    # Thus the low bit records which solution attained the smaller count.
    for i in range(pairs):
        b = costs[i+pairs]
        flip = ((b & guard) >> 7) * 255
        costs[i] += b ^ flip
    del costs[pairs:]
    return costs


def minimize(presses, flags, count, ones):
    costs = weights(presses, flags, count, ones)
    # Two solutions differ by a nullspace vector. Its support is at
    # most 48 cells on 9x9, 30 on 8x9 or 9x8, and at most 48 on all
    # other singular shapes. Doubled differences plus a tag fit in int8.
    # Scan choices backwards. Store the winner XOR the current choice,
    # so selecting a new winner only requires clearing that byte. The
    # XORs between successive choices are 1, 3, 1, 7, 1, 3, 1, ...
    deltas = [ones]
    last = count.bit_length() - 2
    for bit in range(1, last):
        deltas = deltas + [ones * ((2 << bit) - 1)] + deltas

    # A dummy high byte stays set in best and keeps subtractions positive.
    top = ones.bit_length() + 7
    best = costs.pop() | (192 << top)
    guard = (ones << 7) | (128 << top)
    winner = 0
    for weight, delta in zip(reversed(costs), deltas):
        # A borrow can turn a positive difference into zero, but never
        # negative. Equal scores can be resolved either way.
        keep = (((best - weight) & guard) >> 7) * 255
        best = weight ^ ((best ^ weight) & keep)
        winner = (winner ^ delta) & keep

    # The last pair index is zero. A zero tag selects the upper half.
    winner |= ((best ^ ones) & ones) << last
    changes = [0]
    for i in range(count.bit_length() - 1):
        toggle = (winner >> i) & ones
        changes += [c ^ toggle for c in changes]
    return [p ^ changes[f] for p, f in zip(presses, flags)]


def batch(h, w, boards, record, prefix):
    """Transpose fixed-size records into one packed integer per cell."""
    n = len(boards)
    data = b"".join(boards)
    ones = int.from_bytes(b"\1" * n)
    stride = h * (w + 1)
    offsets = [r+c for r in range(0, stride, w+1) for c in range(w)]
    if n == 1:
        lights = [data[prefix+i] & 1 for i in offsets]
    else:
        decode = int.from_bytes
        lights = [decode(data[prefix+i::record]) & ones for i in offsets]
    shift = n * 8
    first, count = first_row(h, w, lights, shift, ones)
    presses = chase(h-1, w, lights, first)
    if count > 1:
        flags = [p >> shift for p in presses]
        presses = [p & ones for p in presses]
        presses = minimize(presses, flags, count, ones)

    output = bytearray(b"\n") * (stride * n)
    if n == 1:
        for i, p in zip(offsets, presses):
            output[i] = 48 + p
        return (output,)
    ascii_zero = 48 * ones
    for i, p in zip(offsets, presses):
        output[i::stride] = (p ^ ascii_zero).to_bytes(n)
    # Each record is already the right size. Cut the buffer directly
    # without adding a separator and looking for it again.
    if n < 16:
        return [output[i:i+stride] for i in range(0, len(output), stride)]
    from _struct import Struct
    return Struct(("%ds" % stride) * n).unpack(output)


def solve(records):
    # Each record starts with the width and ends with the next height.
    # Bucket the two possible lengths separately to avoid a branch per board.
    table = [None] * 58
    groups = []
    # Width 10 is the only width starting with ASCII '1'.
    for w in range(3, 11):
        prefix = 2 if w < 10 else 3
        row = table[48+w if w < 10 else 49] = [None] * 116
        for h in range(3, 11):
            size = h * (w+1) + prefix + 1
            boards = row[size] = []
            extra = row[size+1] = []
            groups.append((h, w, boards, extra, size, prefix))
    order = [table[r[0]][len(r)] for r in records]
    # append always returns None, so any exhausts the map without a result list.
    any(map(list.append, order, records))
    records.clear()

    # Releasing the most numerous records first lets their storage be
    # reused for answers as we work down to the smaller groups.
    groups.sort(key=lambda group: -len(group[2]))
    # Reuse each list as a stack. Each position in order points at the
    # stack from which the corresponding answer should be taken.
    for h, w, boards, extra, size, prefix in groups:
        if extra:
            boards.extend([r[:-1] for r in extra])
        if not boards:
            continue
        # Bound the working set of the transform even for a very common size.
        for i in range(0, len(boards), BLOCK):
            boards[i:i+BLOCK] = batch(h, w, boards[i:i+BLOCK], size, prefix)
        if extra:
            n = len(extra)
            extra[:] = boards[-n:]
            del boards[-n:]
            extra.reverse()
        boards.reverse()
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
        for chunk in batched(map(list.pop, order), 16384):
            f.write(b"".join(chunk))


if __name__ == "__main__":
    main()
    # Both files are already closed. No interpreter shutdown hooks are needed.
    os._exit(0)
