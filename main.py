"""Exact batched Lights Out solver."""

import gc
import posix
from itertools import batched

gc.disable()

_ST128 = {}
_Struct = None
_R0F = {}
_F99 = None
_RANK0 = {(4, 4), (5, 3), (8, 6), (9, 4)}


def chase(h, w, lights, first):
    """Force the next h rows, given an initial press row."""
    ab = [0] * w
    cu = first
    presses = first.copy()
    ext = presses.extend
    w1 = w - 1
    for i in range(0, h * w, w):
        bl = [
            lights[i] ^ ab[0] ^ cu[0] ^ cu[1],
            *[lights[i + j] ^ ab[j] ^ cu[j - 1] ^ cu[j] ^ cu[j + 1] for j in range(1, w1)],
            lights[i + w1] ^ ab[w1] ^ cu[w1 - 1] ^ cu[w1],
        ]
        ext(bl)
        ab, cu = cu, bl
    return presses


def first_row(h, w, lights, shift, mask):
    """Solve for the first press row across all packed boards simultaneously."""
    pivots = [0] * w
    for row in chase(h, w, lights, [1 << (shift + i) for i in range(w)])[-w:]:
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
            v = row & mask
            fl = row >> shift
            for i, prev in enumerate(first):
                if fl >> i & 1:
                    v ^= prev
            first.append(v)
        else:
            first.append(count << shift)
            count <<= 1
    return first, count


def minimize_byte(presses, flags, count, ones):
    """Exact byte-lane WHT minimizer for singular shapes (small n or dim <= 6)."""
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
        for st in range(0, count, half << 1):
            mid = st + half
            if not active[mid]:
                costs[mid:mid + half] = costs[st:mid]
                continue
            if not active[st]:
                active[st] = True
                for i in range(st, mid):
                    b = costs[i + half]
                    costs[i], costs[i + half] = b, -b
                continue
            for i in range(st, mid):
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
    lo, hi = [0], [0]
    for i in range(mid_b):
        t = (winner >> i) & ones
        lo += [c ^ t for c in lo]
    for i in range(mid_b, nb):
        t = (winner >> i) & ones
        hi += [c ^ t for c in hi]
    lm = (1 << mid_b) - 1
    ch = {f: lo[f & lm] ^ hi[f >> mid_b] for f in set(flags) if f}
    return [p ^ ch[f] if f else p for p, f in zip(presses, flags)]


def minimize_9x9(presses, flags, full):
    """Exact 1-bit-per-board 5-bit minimizer specialized for 9x9 (_F99)."""
    by_f = {}
    for p, f in zip(presses, flags):
        if f:
            by_f.setdefault(f, []).append(p)
    sl = [None] * 256
    par = [0] * 256
    for f, ps in by_f.items():
        m = len(ps)
        if m == 1:
            sl[f] = (ps[0] ^ full,)
            par[f] = 1
        elif m == 2:
            p1, p2 = ps
            sl[f] = ((p1 ^ p2) ^ full, (p1 | p2) ^ full)
        else:
            p1, p2, p3, p4 = ps
            a0, a1 = (p1 ^ p2) ^ full, (p1 | p2) ^ full
            b0, b1 = (p3 ^ p4) ^ full, (p3 | p4) ^ full
            x1 = a1 ^ b1
            c = a0 & b0
            sl[f] = (a0 ^ b0, x1 ^ c, x1 ^ b1 ^ (x1 & (b1 ^ c)))

    z1 = (0,)
    for half, km in ((1, 3), (2, 3), (4, 3), (8, 4), (16, 5), (32, 5), (64, 6)):
        for st in range(0, 256, half << 1):
            for i in range(st, st + half):
                j = i + half
                va, vb = sl[i], sl[j]
                if vb is None:
                    if va is not None:
                        sl[j], par[j] = va, par[i]
                    continue
                if va is None:
                    if par[j]:
                        sl[i], par[i] = vb, 1
                        sl[j] = tuple(x ^ full for x in vb)
                        continue
                    va = z1
                pi, pj = par[i], par[j]
                par[i] = par[j] = pi ^ pj
                ka, kb, sa, sb = len(va), len(vb), va[-1], vb[-1]
                a0, b0 = va[0], vb[0]
                x = a0 ^ b0
                s0, c = (x ^ full, a0 | b0) if (pi & pj) else (x, a0 & b0)
                d0, br = (x ^ full, b0 | (a0 ^ full)) if ((1 - pi) & pj) else (x, x & b0)
                rs, rd = [s0], [d0]
                for b in range(1, km - 1):
                    ab = va[b] if b < ka else sa
                    bb = vb[b] if b < kb else sb
                    x = ab ^ bb
                    rs.append(x ^ c)
                    rd.append(x ^ br)
                    c = bb ^ (x & (bb ^ c))
                    br ^= x & (br ^ bb)
                x = (va[km - 1] if km - 1 < ka else sa) ^ (vb[km - 1] if km - 1 < kb else sb)
                rs.append(x ^ c)
                rd.append(x ^ br)
                sl[i], sl[j] = tuple(rs), tuple(rd)

    cur_v, wins = [], []
    for i in range(128):
        va, vb = sl[i], sl[i + 128]
        sl[i] = sl[i + 128] = None
        inv = vb[5] ^ full
        wins.append([inv])
        b0 = vb[0]
        cb = b0 ^ inv
        c = cb ^ ((va[0] ^ cb) & b0)
        ss = []
        for b in range(1, 5):
            cb = vb[b] ^ inv
            x = va[b] ^ cb
            ss.append(x ^ c)
            c = cb ^ (x & (cb ^ c))
        s1, s2, s3, s4 = ss
        cur_v.append((s1, s2, s3 ^ full, s4 ^ s3, va[5] ^ c ^ (s4 & s3)))
    del sl

    for lv in range(7):
        nv, nw = [], []
        for i in range(0, len(cur_v), 2):
            u, v = cur_v[i], cur_v[i + 1]
            lt = 0
            ds = []
            for ub, vb in zip(u, v):
                d = ub ^ vb
                lt ^= d & (ub ^ lt)
                ds.append(d)
            if lv < 6:
                nv.append([ub ^ (d & lt) for ub, d in zip(u, ds)])
            w = [a ^ ((a ^ b) & lt) for a, b in zip(wins[i], wins[i + 1])]
            w.append(lt)
            nw.append(w)
        cur_v, wins = nv, nw

    w_bits = wins[0][1:] + [wins[0][0]]
    del cur_v, wins
    lo_t, hi_t = [0], [0]
    for i in range(4):
        t = w_bits[i]; lo_t += [c ^ t for c in lo_t]
    for i in range(4, 8):
        t = w_bits[i]; hi_t += [c ^ t for c in hi_t]
    ch = {f: lo_t[f & 15] ^ hi_t[f >> 4] for f in by_f}
    return [p ^ ch[f] if f else p for p, f in zip(presses, flags)]


def _unpack_into(dst, buf, off, stride, n):
    """Unpack n fixed-stride boards from buf at off into list dst (reversed)."""
    ext = dst.extend
    if n >= 16:
        global _Struct
        if _Struct is None:
            from _struct import Struct as _Struct
        if n >= 128:
            st = _ST128.get(stride)
            if st is None:
                st = _ST128[stride] = _Struct(("%ds" % stride) * 128)
            uf = st.unpack_from
            step = stride * 128
            end = off + (n >> 7) * step
            while off < end:
                ext(uf(buf, off))
                off += step
            n &= 127
        if n >= 16:
            ext(_Struct(("%ds" % stride) * n).unpack_from(buf, off))
            dst.reverse()
            return
    if n:
        bb = bytes(buf[off:off + n * stride])
        ext(bb[i:i + stride] for i in range(0, len(bb), stride))
    dst.reverse()


def solve_9x9(parts, n):
    """1-bit-per-board solver for large 9x9 batches."""
    offs = tuple(r + c for r in range(0, 90, 10) for c in range(9))
    cols = [[] for _ in range(81)]
    for data in parts:
        for col, j in zip(cols, offs):
            col.append(data[2 + j::93])
    parts.clear()
    lights = [int(b"".join(c), 2) for c in cols]
    del cols

    global _F99
    if _F99 is None:
        _F99 = tuple(chase(8, 9, [0] * 81, [84, 138, 151, 10, 133, 162, 134, 11, 192]))
    f0 = 0
    for r in (9, 18, 36, 45, 63, 72):
        f0 ^= lights[r] ^ lights[r + 2] ^ lights[r + 4] ^ lights[r + 6] ^ lights[r + 8]
    presses = minimize_9x9(chase(8, 9, lights, [f0, 0, 0, 0, 0, 0, 0, 0, 0]), _F99, (1 << n) - 1)
    del lights

    fmt = f"0{n}b"
    buf = bytearray(b"\n") * (90 * n)
    for j, p in zip(offs, presses):
        buf[j::90] = format(p, fmt).encode()
    return buf


def solve_byte(h, w, data, record, prefix):
    """8-bit-per-board solver for all non-9x9 shapes and tiny 9x9 batches."""
    n = len(data) // record
    stride = h * (w + 1)
    if h >= w:
        hs, ws = h, w
        offs = [r + c for r in range(0, stride, w + 1) for c in range(w)]
    else:
        hs, ws = w, h
        offs = [r * (w + 1) + c for c in range(w) for r in range(h)]

    decode = int.from_bytes
    lights = [decode(data[prefix + i::record], "little") for i in offs]
    if (hs, ws) in _RANK0:
        presses = chase(hs - 1, ws, lights, [0] * ws)
        flags = _R0F.get((hs, ws))
        if flags is None:
            flags = _R0F[(hs, ws)] = tuple(
                chase(hs - 1, ws, [0] * (hs * ws), [1 << i for i in range(ws)])
            )
        presses = minimize_byte(presses, flags, 1 << ws, decode(b"\1" * n, "little"))
    else:
        shift = n * 8
        mask = (1 << shift) - 1
        first, count = first_row(hs, ws, lights, shift, mask)
        presses = chase(hs - 1, ws, lights, first)
        if count > 1:
            presses = minimize_byte(
                [p & mask for p in presses],
                [p >> shift for p in presses],
                count,
                decode(b"\1" * n, "little"),
            )

    output = bytearray(b"\n") * (stride * n)
    az = decode(b"0" * n, "little")
    for i, p in zip(offs, presses):
        output[i::stride] = (p if p & 16 else p ^ az).to_bytes(n, "little")
    return output


def main():
    env = posix.environ
    source = env.get(b"MAKEFUN_INPUT_DIR", b"/input")
    target = env.get(b"MAKEFUN_OUTPUT_DIR", b"/output")
    name, = posix.listdir(source)
    fd = posix.open(source + b"/" + name, posix.O_RDONLY)
    rem = posix.fstat(fd).st_size

    table = [None] * 58
    groups = []
    for w in range(3, 11):
        prefix = 2 if w < 10 else 3
        row = table[48 + w if w < 10 else 49] = [None] * 116
        for h in range(3, 11):
            size = h * (w + 1) + prefix + 1
            b = row[size] = []
            e = row[size + 1] = []
            groups.append((h, w, b, e, size, prefix, [], [], [], []))
    dummy = []
    table[48] = [None, dummy]

    chunk_sz = 512 * 1024
    orders = []
    tail = b""
    first = True
    while rem > 0:
        part = posix.read(fd, chunk_sz if rem > chunk_sz else rem)
        if not part:
            break
        rem -= len(part)
        recs = part.split(b" ")
        del part
        if len(recs) == 1:
            tail += recs[0]
            if rem > 0:
                continue
            recs = [tail + b"0"]
        else:
            recs[0] = b"0" if first else tail + recs[0]
            first = False
            if rem > 0:
                tail = recs.pop()
            else:
                recs[-1] += b"0"
        o = [table[r[0]][len(r)] for r in recs]
        any(map(list.append, o, recs))
        del recs
        dummy.clear()
        orders.append(o)
        for _, _, b, e, _, _, pb, pe, cb, ce in groups:
            nb = len(b)
            cb.append(nb)
            if nb:
                pb.append(b"".join(b))
                b.clear()
            ne = len(e)
            ce.append(ne)
            if ne:
                pe.append(b"".join([r[:-1] for r in e]))
                e.clear()
    posix.close(fd)

    work = [
        ((nb + ne) * g[4], g, nb, nb + ne)
        for g in groups
        if (nb := sum(g[8])) + (ne := sum(g[9]))
    ]
    work.sort(reverse=True)

    active = []
    for _, (h, w, b, e, size, prefix, pb, pe, cb, ce), nb_tot, n_tot in work:
        stride = h * (w + 1)
        if h == 9 and w == 9 and n_tot >= 256:
            if pe:
                pb.append(b"".join(pe))
                pe.clear()
            out_buf = solve_9x9(pb, n_tot)
        else:
            if pe:
                pb.extend(pe)
                pe.clear()
            data = pb[0] if len(pb) == 1 else b"".join(pb)
            pb.clear()
            out_buf = solve_byte(h, w, data, size, prefix)
            del data
        active.append([b, e, stride, out_buf, 0, nb_tot * stride, cb, ce])

    out_fd = posix.open(
        target + b"/" + name[:-3] + b".out",
        posix.O_WRONLY | posix.O_CREAT | posix.O_TRUNC,
        0o666,
    )
    for k, o in enumerate(orders):
        if k == 0:
            dummy.append(b"")
        for g in active:
            if c := g[6][k]:
                _unpack_into(g[0], g[3], g[4], g[2], c)
                g[4] += c * g[2]
            if c := g[7][k]:
                _unpack_into(g[1], g[3], g[5], g[2], c)
                g[5] += c * g[2]
        for ch in batched(map(list.pop, o), 4096):
            buf = b"".join(ch)
            while buf:
                buf = buf[posix.write(out_fd, buf):]
        o.clear()
    posix.close(out_fd)


if __name__ == "__main__":
    main()
    posix._exit(0)
