import os

# Translate tables: maze chars -> ASCII '0'/'1' for int(..., 2) bit grids,
# ASCII '0'/'1' -> 0/1 bytes, and 0..3 plane values -> grid marks.
TAB_BIT = bytes(49 if i in (46, 83, 69) else 48 for i in range(256))
TAB_01 = bytes(1 if i == 49 else 0 for i in range(256))
TAB_MARK = bytes([46, 35, 65, 66] + [0] * 252)


def cell_bidir(g, W, FA, FB, da, db):
    # Bidirectional BFS, expanding the smaller frontier one level at a time.
    # Marks in g: '.' free, '#'/'\n' wall, 'A' side A, 'B' side B.
    # First contact edge joins the expanding frontier to the other frontier,
    # so its length is exactly da + db + 1.
    while FA and FB:
        if len(FA) <= len(FB):
            F, mark, other, is_a = FA, 65, 66, True
        else:
            F, mark, other, is_a = FB, 66, 65, False
        if len(F) == 1:
            # Follow a forced corridor without per-level list overhead.
            x = F[0]
            steps = 0
            cnt = 1
            while steps < 256:
                cnt = 0
                free_n = -1
                n = x - 1
                v = g[n]
                if v == 46:
                    cnt = 1
                    free_n = n
                elif v == other:
                    return da + db + 1 + steps
                n = x + 1
                v = g[n]
                if v == 46:
                    cnt += 1
                    free_n = n
                elif v == other:
                    return da + db + 1 + steps
                n = x - W
                v = g[n]
                if v == 46:
                    cnt += 1
                    free_n = n
                elif v == other:
                    return da + db + 1 + steps
                n = x + W
                v = g[n]
                if v == 46:
                    cnt += 1
                    free_n = n
                elif v == other:
                    return da + db + 1 + steps
                if cnt != 1:
                    break
                g[free_n] = mark
                x = free_n
                steps += 1
            if is_a:
                da += steps
                FA = [x] if cnt else []
            else:
                db += steps
                FB = [x] if cnt else []
            if not cnt:
                return -1
            if steps:
                continue
        nxt = []
        ap = nxt.append
        for x in F:
            n = x - 1
            v = g[n]
            if v == 46:
                g[n] = mark
                ap(n)
            elif v == other:
                return da + db + 1
            n = x + 1
            v = g[n]
            if v == 46:
                g[n] = mark
                ap(n)
            elif v == other:
                return da + db + 1
            n = x - W
            v = g[n]
            if v == 46:
                g[n] = mark
                ap(n)
            elif v == other:
                return da + db + 1
            n = x + W
            v = g[n]
            if v == 46:
                g[n] = mark
                ap(n)
            elif v == other:
                return da + db + 1
        if is_a:
            FA = nxt
            da += 1
        else:
            FB = nxt
            db += 1
    return -1


def cell_solve(maze, W, si, ei, intlist):
    # The maze bytes are already a padded grid: '\n' is the right pad column.
    padded = b'#' * W + maze + b'#' * (W + 1)
    g = list(padded) if intlist else bytearray(padded)
    s = W + si
    e = W + ei
    g[s] = 65
    g[e] = 66
    return cell_bidir(g, W, [s], [e], 0, 0)


def bit_uni(maze, W, si, ei):
    # Bit-parallel BFS: the whole grid is one big int, one bit per byte of
    # maze text ('\n' bits are 0 and act as the pad column).
    L = len(maze)
    free = int(maze.translate(TAB_BIT), 2)
    f = 1 << (L - 1 - si)
    tbit = 1 << (L - 1 - ei)
    rem = free ^ f
    d = 0
    while f:
        nxt = ((f << 1) | (f >> 1) | (f << W) | (f >> W)) & rem
        if nxt & tbit:
            return d + 1
        rem ^= nxt
        f = nxt
        d += 1
    return -1


def unpack_switch(maze, free, W, L, fA, fB, visA, visB, da, db):
    # Convert bit-parallel state to a cell grid and finish with cell BFS.
    intlist = L > 60000
    if visA.bit_count() + visB.bit_count() <= 16000:
        padded = b'#' * W + maze + b'#' * (W + 1)
        g = list(padded) if intlist else bytearray(padded)
        for vis, mark in ((visA, 65), (visB, 66)):
            s = format(vis, 'b').zfill(L).encode()
            pos = s.find(b'1')
            while pos >= 0:
                g[pos + W] = mark
                pos = s.find(b'1', pos + 1)
    else:
        full = (1 << L) - 1
        plane0 = (full ^ free) | visB
        plane1 = visA | visB
        b0 = format(plane0, 'b').zfill(L).encode().translate(TAB_01)
        b1 = format(plane1, 'b').zfill(L).encode().translate(TAB_01)
        combined = (int.from_bytes(b0, 'big')
                    | (int.from_bytes(b1, 'big') << 1)).to_bytes(L, 'big')
        padded = b'#' * W + combined.translate(TAB_MARK) + b'#' * (W + 1)
        g = list(padded) if intlist else bytearray(padded)

    def extract(f):
        if f.bit_count() <= 128:
            out = []
            while f:
                lsb = f & -f
                out.append(L - lsb.bit_length() + W)
                f ^= lsb
            return out
        s = format(f, 'b').zfill(L).encode()
        out = []
        pos = s.find(b'1')
        while pos >= 0:
            out.append(pos + W)
            pos = s.find(b'1', pos + 1)
        return out

    return cell_bidir(g, W, extract(fA), extract(fB), da, db)


def hybrid(maze, W, si, ei):
    # Bidirectional bit-parallel BFS expanding the smaller frontier in
    # batches. Switches to cell BFS if the frontier stays tiny/flat
    # (corridor-like, long path), or drops to unidirectional bit BFS once
    # the frontier is clearly growing (open/random/pillar-like).
    L = len(maze)
    free = int(maze.translate(TAB_BIT), 2)
    fA = 1 << (L - 1 - si)
    fB = 1 << (L - 1 - ei)
    sbit, ebit = fA, fB
    visA, visB = fA, fB
    rem = free ^ fA ^ fB
    da = db = 0
    tiny = max(4, L // 40000)
    flat_thresh = max(8, L // 8000)
    big = max(32, L // 2400)
    hist = []
    while fA and fB:
        pa = fA.bit_count()
        pb = fB.bit_count()
        exp = da + db
        mn = pa if pa < pb else pb
        mx = pb if pa < pb else pa
        F = pa + pb
        prevF = None
        for e0, f0 in reversed(hist):
            if e0 <= exp - 64:
                prevF = f0
                break
        hist.append((exp, F))
        if (exp >= 32 and pa <= 2 and pb <= 2) or (exp >= 64 and mn <= tiny) or \
                (exp >= 128 and mn <= flat_thresh and prevF and F < prevF * 1.25):
            return unpack_switch(maze, free, W, L, fA, fB, visA, visB, da, db)
        if exp >= 128 and mn > tiny and mn * 2 >= mx and prevF and \
                (F >= prevF * 1.5 or mn >= big):
            if da >= db:
                f, remu, tbit, d = fA, free ^ visA, ebit, da
            else:
                f, remu, tbit, d = fB, free ^ visB, sbit, db
            while f:
                nxt = ((f << 1) | (f >> 1) | (f << W) | (f >> W)) & remu
                if nxt & tbit:
                    return d + 1
                remu ^= nxt
                f = nxt
                d += 1
            return -1
        if pa <= pb:
            for _ in range(16):
                ex = (fA << 1) | (fA >> 1) | (fA << W) | (fA >> W)
                if ex & visB:
                    return da + db + 1
                nxt = ex & rem
                if not nxt:
                    return -1
                rem ^= nxt
                visA |= nxt
                fA = nxt
                da += 1
        else:
            for _ in range(16):
                ex = (fB << 1) | (fB >> 1) | (fB << W) | (fB >> W)
                if ex & visA:
                    return da + db + 1
                nxt = ex & rem
                if not nxt:
                    return -1
                rem ^= nxt
                visB |= nxt
                fB = nxt
                db += 1
    return -1


def solve(maze):
    C = maze.find(b'\n')
    if C < 0:
        C = len(maze)
        R = 1
    else:
        R = (len(maze) + 1) // (C + 1)
    W = C + 1
    N = C * R
    si = maze.find(b'S')
    ei = maze.find(b'E')
    sr, sc = divmod(si, W)
    er, ec = divmod(ei, W)
    man = abs(sr - er) + abs(sc - ec)
    if man == 1:
        return 1
    if b'#' not in maze:
        return man
    if N <= 1500:
        return bit_uni(maze, W, si, ei)
    L = len(maze)
    if L > 12288:
        # Sampled wall density (16 chunks) is enough to route the solver.
        seg = L // 16
        room = seg - 384
        tot = 0
        for i in range(16):
            a = i * seg + (i * 373) % room
            tot += maze[a:a + 384].count(b'#')
        dens = tot / 6144
    else:
        dens = maze.count(b'#') / N
    if dens >= 0.52:
        return cell_solve(maze, W, si, ei, False)
    if dens >= 0.48:
        return cell_solve(maze, W, si, ei, N > 60000)
    if man <= 30 and N > 20000:
        return cell_solve(maze, W, si, ei, False)
    return hybrid(maze, W, si, ei)


def main():
    indir = os.environ.get('MAKEFUN_INPUT_DIR') or '/input'
    outdir = os.environ.get('MAKEFUN_OUTPUT_DIR') or '/output'
    name = None
    for entry in os.listdir(indir):
        if entry.endswith('.in'):
            name = entry
            break
    if name is None:
        return
    with open(indir + '/' + name, 'rb') as fh:
        data = fh.read()
    if b'\r' in data:
        data = data.replace(b'\r\n', b'\n')
    data = data.rstrip(b'\n')
    answers = [str(solve(maze)) for maze in data.split(b'\n\n')] if data else []
    os.makedirs(outdir, exist_ok=True)
    out = ('\n'.join(answers) + '\n') if answers else ''
    with open(outdir + '/' + name[:-3] + '.out', 'wb') as fh:
        fh.write(out.encode())


if __name__ == '__main__':
    main()
