"""Slice-by-slice independent check of archive tail levels.
For each archived slice (b-orbit rep b, x, y) of level pos, recompute c_0..c_4 with slc.c (my own trace
formulation and tables) and compare with the archived 192-bit moments.  Their state numbering is
rebuilt from the GPU code's enumeration rule (subsets ordered by mask value); bits are translated to my
lexicographic order.  The tail level sets (which orbit sits at which pos) are read from the
archived per-level representatives (Tier 2, field rep_a).
usage: slicecheck.py POS [POS ...]"""
import sys, os, io, struct, subprocess, time
from itertools import combinations
import numpy as np, zstandard
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from archive_data import members, has_slices
src = open(os.path.join(HERE, "../strata/strata.py")).read().split("# L_x[alpha], U_y[beta]")[0].replace("import numpy as np\n", "")
ns = {}; exec(src, ns)
lohi, orbs, kmin = ns["lohi"], ns["orbs"], ns["kmin"]
myidx = {s: i for i, s in enumerate(lohi)}
# orbit (my index) at each archive pos, from notes/04
k9 = sorted([i for i, k in enumerate(kmin) if k == 9], key=lambda i: -len(orbs[i]))
k10 = [i for i, k in enumerate(kmin) if k == 10]
POS_KNOWN = {81: k10[0], 80: k9[2], 79: k9[1], 78: k9[0], 77: 71, 76: 31, 75: 64, 74: 80, 73: 30, 72: 69}
# their numbering: layer_sets = masks in increasing value; mine = itertools.combinations order
def lay(k): return [m for m in range(32) if bin(m).count("1") == k]
def lex(k): return [sum(1 << i for i in c) for c in combinations(range(5), k)]
T2L, T3L = [lex(2).index(m) for m in lay(2)], [lex(3).index(m) for m in lay(3)]
def tr(mask, T): return sum(1 << T[i] for i in range(10) if mask >> i & 1)
lay2, lay3 = lay(2), lay(3)
def their_states():
    lo_to_hi = [sum(1 << j for j in range(10) if lay2[i] & lay3[j] == lay2[i]) for i in range(10)]
    out = []
    for lo in range(1024):
        req = 0
        for i in range(10):
            if lo >> i & 1: req |= lo_to_hi[i]
        fr = 1023 ^ req; sub = fr
        while True:
            out.append((lo, req | sub))
            if sub == 0: break
            sub = (sub - 1) & fr
    return out
THEIR = their_states(); assert len(THEIR) == 6212
their_to_my = [myidx[(tr(l, T2L), tr(h, T3L))] for l, h in THEIR]
my_to_their = {m: t for t, m in enumerate(their_to_my)}
def _rep_orbit(pos):
    T2 = members(pos)["borbits"]
    rep = struct.unpack_from("<IIII", T2, 8)[2]
    mine = their_to_my[rep]
    return next(i for i, o in enumerate(orbs) if mine in o)
POS = {}
def load(pos):
    mem = members(pos)
    T2 = mem["borbits"]; _, nb, rep_a, mult_a = struct.unpack_from("<IIII", T2, 8)
    bs = [struct.unpack_from("<HH", T2, 32 + 256 * i) for i in range(nb)]
    raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(mem["slices"])).read()
    _, _, N, fl = struct.unpack_from("<IIQQ", raw, 8); off = 32
    def arr(dt):
        nonlocal off
        a = np.frombuffer(raw, dtype=dt, count=N, offset=off); off += a.nbytes; return a
    bi, x, y, w = arr("<u4"), arr("<u2"), arr("<u2"), arr("<u8")
    C = [[arr("<u8") for _ in range(3)] for _ in range(6 if fl & 1 else 5)]
    ncol = 6 if (fl & 1 and os.environ.get("SLC", "slc3") == "slc3") else 5
    cs = [[int(C[m][0][i]) + (int(C[m][1][i]) << 64) + (int(C[m][2][i]) << 128) for m in range(ncol)] for i in range(N)]
    return rep_a, bs, bi, x, y, cs
def run(pos, yflip, procs=10):
    t0 = time.time()
    rep_a, bs, bi, x, y, cs = load(pos)
    for p in range(pos, 82):
        if p not in POS: POS[p] = _rep_orbit(p)
    for p, o in POS_KNOWN.items():
        if p >= pos: assert POS[p] == o, (p, POS[p], o)     # agrees with the greedy identification
    V = [v for p, o in POS.items() if p >= pos for v in orbs[o]]
    B = set(orbs[POS[pos]])
    assert their_to_my[rep_a] in B, "rep_a not in the identified orbit"
    pos_in_V = {v: i for i, v in enumerate(V)}
    head = f"{len(V)}\n" + "\n".join(f"{lohi[v][0]} {lohi[v][1]} {int(v in B)}" for v in V) + "\n"
    a = pos_in_V[their_to_my[rep_a]]
    jobs = [(a, pos_in_V[their_to_my[bs[bi[i]][0]]], int(x[i]), (31 ^ int(y[i])) if yflip else int(y[i])) for i in range(len(bi))]
    sel = list(range(len(jobs)))
    if os.environ.get("PART"):                      # PART=i/n: check every n-th slice starting at i
        pi, pn = map(int, os.environ["PART"].split("/")); sel = sel[pi::pn]
    ch = [sel[i::procs] for i in range(procs)]
    def work(idx):
        inp = head + f"{len(idx)}\n" + "\n".join("%d %d %d %d" % jobs[i] for i in idx) + "\n"
        o = subprocess.run([os.path.join(HERE, os.environ.get("SLC", "slc3"))], input=inp, capture_output=True, text=True, check=True)
        return idx, [[(int(t.split(":")[0]) << 128) | int(t.split(":")[1]) if ":" in t else int(t) for t in l.split()] for l in o.stdout.split("\n") if l]
    from concurrent.futures import ThreadPoolExecutor
    bad = 0
    with ThreadPoolExecutor(procs) as ex:
        for idx, res in ex.map(work, [c for c in ch if c]):
            assert len(res) == len(idx), (len(res), len(idx))
            for i, r in zip(idx, res):
                if r != cs[i]: bad += 1
    return len(sel), bad, len(V), time.time() - t0
if __name__ == "__main__":
    for p in map(int, sys.argv[1:]):
        for yflip in ((0,) if os.environ.get("NEGCTL") else (1, 0)):
            n, bad, nV, dt = run(p, yflip)
            print(f"pos {p}{' part '+os.environ['PART'] if os.environ.get('PART') else ''}: |V|={nV} slices={n} mismatches={bad} (y {'complemented' if yflip else 'as stored'}) {dt:.1f}s", flush=True)
            if bad == 0: break
