"""Exact batched Lights Out solver."""

import gc
import posix

gc.disable()

_ST256 = {}
_Struct = None
_F99 = None


def chase(h, w, lights, first):
    """Force the next h rows, given an initial press row."""
    cu = first
    presses = first.copy()
    ext = presses.extend
    w1 = w - 1
    bl = [
        lights[0] ^ cu[0] ^ cu[1],
        *[lights[j] ^ cu[j - 1] ^ cu[j] ^ cu[j + 1] for j in range(1, w1)],
        lights[w1] ^ cu[w1 - 1] ^ cu[w1],
    ]
    ext(bl)
    ab, cu = cu, bl
    for i in range(w, h * w, w):
        bl = [
            lights[i] ^ ab[0] ^ cu[0] ^ cu[1],
            *[
                lights[i + j] ^ ab[j] ^ cu[j - 1] ^ cu[j] ^ cu[j + 1]
                for j in range(1, w1)
            ],
            lights[i + w1] ^ ab[w1] ^ cu[w1 - 1] ^ cu[w1],
        ]
        ext(bl)
        ab, cu = cu, bl
    return presses


def first_row(h, w, lights, shift, mask):
    """Solve for the first press row across all packed boards simultaneously."""
    residual = chase(h, w, lights, [1 << (shift + i) for i in range(w)])[-w:]
    pivots = [0] * w
    for row in residual:
        while row.bit_length() > shift:
            j = row.bit_length() - shift - 1
            if not pivots[j]:
                pivots[j] = row
                break
            row ^= pivots[j]

    first = []
    count = 1
    for row in pivots:
        if row:
            value = row & mask
            flags = row >> shift
            for i, previous in enumerate(first):
                if flags >> i & 1:
                    value ^= previous
            first.append(value)
        else:
            first.append(count << shift)
            count *= 2
    return first, count


def minimize(presses, flags, count, ones):
    """Select an exact minimum-press solution for every board in the batch."""
    costs = [0] * count
    active = [False] * count
    pairs = count >> 1
    guard = ones << 7
    nz = 0
    for p, f in zip(presses, flags):
        if f:
            costs[f] += p - (p ^ ones)
            active[f] = True
            nz += 1
    costs[0] = (nz - 127) * ones
    costs[pairs] += guard
    active[0] = active[pairs] = True

    half = 1
    while half < pairs:
        for start in range(0, count, 2 * half):
            mid = start + half
            if not active[mid]:
                costs[mid:mid + half] = costs[start:mid]
                continue
            if not active[start]:
                active[start] = True
                for i in range(start, mid):
                    b = costs[i + half]
                    costs[i], costs[i + half] = b, -b
                continue
            for i in range(start, mid):
                a, b = costs[i], costs[i + half]
                costs[i] = a + b
                costs[i + half] = a - b
        half <<= 1

    for i in range(pairs):
        b = costs[i + pairs]
        costs[i] += b ^ (((b & guard) >> 7) * 255)
    del costs[pairs:]

    deltas = [ones]
    last = count.bit_length() - 2
    for bit in range(1, last):
        deltas = deltas + [ones * ((2 << bit) - 1)] + deltas

    top = ones.bit_length() + 7
    best = costs.pop() | (192 << top)
    guard2 = guard | (128 << top)
    winner = 0
    for weight, delta in zip(reversed(costs), deltas):
        keep = (((best - weight) & guard2) >> 7) * 255
        best = weight ^ ((best ^ weight) & keep)
        winner = (winner ^ delta) & keep

    winner |= ((best ^ ones) & ones) << last
    nb = count.bit_length() - 1
    mid_b = nb >> 1
    lo = [0]
    hi = [0]
    for i in range(mid_b):
        t = (winner >> i) & ones
        lo += [c ^ t for c in lo]
    for i in range(mid_b, nb):
        t = (winner >> i) & ones
        hi += [c ^ t for c in hi]
    lm = (1 << mid_b) - 1
    ch = {}
    for f in set(flags):
        if f:
            a, b = lo[f & lm], hi[f >> mid_b]
            ch[f] = (a ^ b) if (a and b) else (a or b)
    return [p ^ ch[f] if f else p for p, f in zip(presses, flags)]


def _unpack(output, stride, n):
    """Cut a packed output buffer into n fixed-stride board byte strings."""
    if n < 16:
        return [output[i:i + stride] for i in range(0, len(output), stride)]
    global _Struct
    if _Struct is None:
        from _struct import Struct as _Struct
    if n < 256:
        return _Struct(("%ds" % stride) * n).unpack(output)
    st = _ST256.get(stride)
    if st is None:
        st = _ST256[stride] = _Struct(("%ds" % stride) * 256)
    out = []
    ext = out.extend
    uf = st.unpack_from
    step = stride * 256
    end = (n >> 8) * step
    off = 0
    while off < end:
        ext(uf(output, off))
        off += step
    rem = n & 255
    if rem:
        ext(_Struct(("%ds" % stride) * rem).unpack_from(output, off))
    return out


def batch(h, w, boards, record, prefix):
    """Transpose fixed-size records into one packed integer per cell."""
    n = len(boards)
    stride = h * (w + 1)
    offsets = [r + c for r in range(0, stride, w + 1) for c in range(w)]
    if n == 1:
        data = boards[0]
        lights = [data[prefix + i] & 1 for i in offsets]
        first, count = first_row(h, w, lights, 8, 1)
        presses = chase(h - 1, w, lights, first)
        if count > 1:
            presses = minimize(
                [p & 1 for p in presses], [p >> 8 for p in presses], count, 1
            )
        output = bytearray(b"\n") * stride
        for i, p in zip(offsets, presses):
            output[i] = 48 + p
        return (output,)

    data = b"".join(boards)
    decode = int.from_bytes
    lights = [decode(data[prefix + i::record], "little") for i in offsets]
    if h == 9 and w == 9:
        # On 9x9, one particular first row has only cell (0,0) active,
        # equal to the XOR of 30 input lights; skip Chase 1 & elimination.
        f0 = 0
        for r in (9, 18, 36, 45, 63, 72):
            f0 ^= (
                lights[r] ^ lights[r + 2] ^ lights[r + 4]
                ^ lights[r + 6] ^ lights[r + 8]
            )
        presses = chase(8, 9, lights, [f0, 0, 0, 0, 0, 0, 0, 0, 0])
        global _F99
        if _F99 is None:
            _F99 = tuple(
                chase(8, 9, [0] * 81, [84, 138, 151, 10, 133, 162, 134, 11, 192])
            )
        presses = minimize(presses, _F99, 256, decode(b"\1" * n, "little"))
    else:
        shift = n * 8
        mask = (1 << shift) - 1
        first, count = first_row(h, w, lights, shift, mask)
        presses = chase(h - 1, w, lights, first)
        if count > 1:
            flags = [p >> shift for p in presses]
            presses = minimize(
                [p & mask for p in presses], flags, count, decode(b"\1" * n, "little")
            )

    output = bytearray(b"\n") * (stride * n)
    az = decode(b"0" * n, "little")
    for i, p in zip(offsets, presses):
        output[i::stride] = (p if p & 16 else p ^ az).to_bytes(n, "little")
    return _unpack(output, stride, n)


def solve(records):
    """Bucket puzzles by shape, solve each shape in batches, and keep order."""
    table = [None] * 58
    groups = []
    for w in range(3, 11):
        prefix = 2 if w < 10 else 3
        row = table[48 + w if w < 10 else 49] = [None] * 116
        for h in range(3, 11):
            size = h * (w + 1) + prefix + 1
            boards = row[size] = []
            extra = row[size + 1] = []
            groups.append((h, w, boards, extra, size, prefix))
    order = [table[r[0]][len(r)] for r in records]
    any(map(list.append, order, records))
    records.clear()

    groups.sort(key=lambda group: -len(group[2]))
    for h, w, boards, extra, size, prefix in groups:
        if extra:
            boards.extend([r[:-1] for r in extra])
        n_b = len(boards)
        if not n_b:
            continue
        cap = 440000 // size
        k = (n_b + cap - 1) // cap
        blk = (n_b + k - 1) // k
        for i in range(0, n_b, blk):
            boards[i:i + blk] = batch(h, w, boards[i:i + blk], size, prefix)
        if extra:
            n = len(extra)
            extra[:] = boards[-n:]
            del boards[-n:]
            extra.reverse()
        boards.reverse()
    return order


def main():
    env = posix.environ
    source = env.get(b"MAKEFUN_INPUT_DIR", b"/input")
    target = env.get(b"MAKEFUN_OUTPUT_DIR", b"/output")
    name, = posix.listdir(source)
    fd = posix.open(source + b"/" + name, posix.O_RDONLY)
    sz = posix.fstat(fd).st_size
    raw = posix.read(fd, sz)
    while len(raw) < sz:
        raw += posix.read(fd, sz - len(raw))
    posix.close(fd)
    records = raw.split(b" ")
    del raw
    records.pop(0)
    records[-1] += b"0"

    order = solve(records)

    out_fd = posix.open(
        target + b"/" + name[:-3] + b".out",
        posix.O_WRONLY | posix.O_CREAT | posix.O_TRUNC,
        0o666,
    )
    chunks = (map(list.pop, order),)
    if len(order) > 8192:
        from itertools import batched
        chunks = batched(map(list.pop, order), 8192)
    for chunk in chunks:
        buf = b"".join(chunk)
        while buf:
            buf = buf[posix.write(out_fd, buf):]
    posix.close(out_fd)


if __name__ == "__main__":
    main()
    posix._exit(0)
