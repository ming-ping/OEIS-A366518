"""(x,y) orbit check: within each b-orbit, the archived (x, y) must be one representative per
Stab(a,b)-orbit on the 32 x 32 boundary pairs, with w = |orbit| * w_x * w_y (w_x = 2 iff x = 0, w_y = 2 iff y = 0
in the stored convention).  The duality's action on (x, y) is fixed by trying 4 natural conventions.
usage: xy_check.py POS ..."""
import sys, os, io, struct, tarfile, glob
import numpy as np, zstandard
argv = sys.argv[1:]; sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "borbits_check.py")).read().split("ok_all = True")[0].replace("HERE = os.path.dirname(os.path.abspath(__file__))", f"HERE = {HERE!r}"))
perms = list(permutations(range(5)))
S4 = [sum(1 << i for i in c) for c in combinations(range(5), 4)]
def px(p, x): return sum(1 << S4.index(sum(1 << p[b] for b in range(5) if S4[j] >> b & 1)) for j in range(5) if x >> j & 1)
def py(p, y): return sum(1 << p[i] for i in range(5) if y >> i & 1)
cmap = [S4.index(31 ^ (1 << i)) for i in range(5)]           # 1-set i <-> 4-set = complement
def c14(y): return sum(1 << cmap[i] for i in range(5) if y >> i & 1)
def c41(x): return sum(1 << i for i in range(5) if x >> cmap[i] & 1)
CONV = {"swap": lambda x, y: (c14(y), c41(x)), "swap~": lambda x, y: (c14(31 ^ y), c41(31 ^ x)),
        "swap~x": lambda x, y: (c14(y), c41(31 ^ x)), "swap~y": lambda x, y: (c14(31 ^ y), c41(x))}
def group_xy(conv):
    out = []
    for k, p in enumerate(perms):
        out.append((acts[2 * k], lambda x, y, p=p: (px(p, x), py(p, y))))
        out.append((acts[2 * k + 1], lambda x, y, p=p: CONV[conv](px(p, x), py(p, y))))
    return out
def check(pos, conv):
    mem = members(pos)
    T2 = mem["borbits"]; _, nb, rep_a, _ = struct.unpack_from("<IIII", T2, 8)
    bs = [struct.unpack_from("<H", T2, 32 + 256 * i)[0] for i in range(nb)]
    raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(mem["slices"])).read()
    N = struct.unpack_from("<IIQQ", raw, 8)[2]
    bi = np.frombuffer(raw, "<u4", N, 32); X = np.frombuffer(raw, "<u2", N, 32 + 4 * N); Y = np.frombuffer(raw, "<u2", N, 32 + 6 * N)
    W = np.frombuffer(raw, "<u8", N, 32 + 8 * N)
    a = their_to_my[rep_a]; Gxy = group_xy(conv)
    starts = np.flatnonzero(np.r_[True, bi[1:] != bi[:-1]]); ends = np.r_[starts[1:], N]
    for s, e in zip(starts, ends):
        b = their_to_my[bs[bi[s]]]
        st = [h for g, h in Gxy if g[a] == a and g[b] == b]
        orbs_xy = set()
        for i in range(s, e):
            x, y = int(X[i]), int(Y[i])
            o = frozenset(h(x, y) for h in st)
            wxy = (2 if x == 0 else 1) * (2 if y == 0 else 1)
            if o in orbs_xy or int(W[i]) != len(o) * wxy: return False
            orbs_xy.add(o)
        if sum(len(o) for o in orbs_xy) != 1024: return False
    return True
if __name__ == "__main__":
    for pos in map(int, argv):
        res = {c: check(pos, c) for c in CONV}
        print(pos, res, flush=True)
