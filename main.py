"""64-Maze Blitz: fastest shortest-path solver for a batch of mazes.

Reads the batch from the only file in /input and writes one answer per
maze to the matching file in /output (falling back to stdin/stdout when
/input is absent, for local runs).

Method: bidirectional breadth-first search, expanding one layer from
each end in strict alternation, so the first time a layer touches a
cell visited from the other end the total distance is exact. Two
engines share that scheme and are picked per maze by wall density:

- open mazes: frontier and visited sets are Python big-int bitsets
  (one bit per cell), so a whole layer expands with a few C-level
  shifts/ands;
- wall-dense mazes (serpentine/perfect corridors, where the frontier
  stays tiny but the path is long): frontiers are plain lists of flat
  cell indices over a bytearray grid.

The grid keeps its input stride (columns + 1, the newline acting as a
wall) with a wall row padded above and below, so neighbour offsets are
-1/+1/-stride/+stride with no bounds checks and no row wrap-around.
Open cells are exactly the bytes > 35 ('.'=46, 'E'=69, 'S'=83), while
walls (35) and newlines (10) are <= 35.
"""

from os import listdir

# Byte -> '1' for open cells, '0' otherwise, for building bitsets.
_TO_BITS = bytes(49 if i > 35 else 48 for i in range(256))


def _bibfs_list(g, s, e, w):
    """Bidirectional BFS with list frontiers over a mutable bytearray."""
    g[s] = 1
    g[e] = 2
    fa = [s]
    fb = [e]
    da = 0
    db = 0
    while fa and fb:
        nxt = []
        ap = nxt.append
        for u in fa:
            n = u - 1
            v = g[n]
            if v > 35:
                g[n] = 1
                ap(n)
            elif v == 2:
                return da + db + 1
            n = u + 1
            v = g[n]
            if v > 35:
                g[n] = 1
                ap(n)
            elif v == 2:
                return da + db + 1
            n = u - w
            v = g[n]
            if v > 35:
                g[n] = 1
                ap(n)
            elif v == 2:
                return da + db + 1
            n = u + w
            v = g[n]
            if v > 35:
                g[n] = 1
                ap(n)
            elif v == 2:
                return da + db + 1
        fa = nxt
        da += 1
        if not fa:
            break
        nxt = []
        ap = nxt.append
        for u in fb:
            n = u - 1
            v = g[n]
            if v > 35:
                g[n] = 2
                ap(n)
            elif v == 1:
                return da + db + 1
            n = u + 1
            v = g[n]
            if v > 35:
                g[n] = 2
                ap(n)
            elif v == 1:
                return da + db + 1
            n = u - w
            v = g[n]
            if v > 35:
                g[n] = 2
                ap(n)
            elif v == 1:
                return da + db + 1
            n = u + w
            v = g[n]
            if v > 35:
                g[n] = 2
                ap(n)
            elif v == 1:
                return da + db + 1
        fb = nxt
        db += 1
    return -1


def _bibfs_bits(g, s, e, w):
    """Bidirectional BFS with big-int bitset frontiers.

    Bit i of a mask is cell i counted from the end of the grid bytes,
    matching int(binary_string, 2); shifting left by 1 therefore moves
    to the previous cell, shifting by the stride to the row above.
    """
    n = len(g)
    open_mask = int(g.translate(_TO_BITS), 2)
    fa = 1 << (n - 1 - s)
    fb = 1 << (n - 1 - e)
    va = fa
    vb = fb
    # Open cells not yet visited from each end; a fresh layer is the
    # expansion masked by avail, which still contains the other end's
    # visited cells so the meeting test below can see them.
    avail_a = open_mask ^ fa
    avail_b = open_mask ^ fb
    da = 0
    db = 0
    while fa and fb:
        fa = ((fa << 1) | (fa >> 1) | (fa << w) | (fa >> w)) & avail_a
        if fa & vb:
            return da + db + 1
        avail_a ^= fa
        va |= fa
        da += 1
        if not fa:
            break
        fb = ((fb << 1) | (fb >> 1) | (fb << w) | (fb >> w)) & avail_b
        if fb & va:
            return da + db + 1
        avail_b ^= fb
        vb |= fb
        db += 1
    return -1


def solve(data):
    nl = data.find(b"\n")
    t = int(data[:nl])
    pos = nl + 1
    out = []
    ap = out.append
    for _ in range(t):
        nl = data.find(b"\n", pos)
        sp = data.find(b" ", pos, nl)
        r = int(data[pos:sp])
        c = int(data[sp + 1:nl])
        pos = nl + 1
        w = c + 1
        size = r * w
        raw = data[pos:pos + size]
        pos += size
        g = b"#" * w + raw + b"#" * w
        s = g.find(83)
        e = g.find(69)
        sr, sc = divmod(s, w)
        er, ec = divmod(e, w)
        manhattan = abs(sr - er) + abs(sc - ec)
        if manhattan == 1:
            ap("1")
        elif manhattan <= 6 or (r * c >= 4000 and raw.count(35) * 25 >= r * c * 11):
            # Close ends, or a large wall-dense maze: list frontiers.
            ap(str(_bibfs_list(bytearray(g), s, e, w)))
        else:
            ap(str(_bibfs_bits(g, s, e, w)))
    return ("\n".join(out) + "\n").encode()


def main():
    try:
        name = listdir("/input")[0]
    except (FileNotFoundError, IndexError):
        from sys import stdin, stdout
        stdout.buffer.write(solve(stdin.buffer.read()))
        return
    with open("/input/" + name, "rb") as fh:
        data = fh.read()
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open("/output/" + out_name, "wb") as fh:
        fh.write(solve(data))


if __name__ == "__main__":
    main()
