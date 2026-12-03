"""Per-LEVEL check of the archive tail: value(pos) = S(levels >= pos) - S(levels >= pos+1), with
S(set) the restricted band count (all six middle fibres in the given orbits), computed by st.c.
Tail order in the archive: pos 81 = k10, then k = 9 orbits ordered 78 (size 60), 79 (20), 80 (10)."""
import os, sys, subprocess, time
from itertools import permutations
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "strata.py")).read().split("# L_x[alpha], U_y[beta]")[0].replace("import numpy as np\n", "")
ns = {}; exec(src, ns)
lohi, orbs, kmin, S2, S3, pmask, idx = (ns[k] for k in ("lohi", "orbs", "kmin", "S2", "S3", "pmask", "idx"))
perms = list(permutations(range(5)))
def S_of(orbit_ids, procs=10):
    U = [v for i in orbit_ids for v in orbs[i]]
    pos = {v: i for i, v in enumerate(U)}
    act = [[pos[idx[(pmask(p, lohi[v][0], S2), pmask(p, lohi[v][1], S3))]] for v in U] for p in perms]
    reps, seen1 = [], set()
    for a in range(len(U)):
        if a in seen1: continue
        o1 = {g[a] for g in act}; seen1 |= o1
        stab = [g for g in act if g[a] == a]; seen2 = set()
        for b in range(len(U)):
            if b in seen2: continue
            o2 = {g[b] for g in stab}; seen2 |= o2
            reps.append((a, b, len(o1) * len(o2)))
    head = f"{len(U)}\n" + "\n".join(f"{lohi[v][0]} {lohi[v][1]}" for v in U) + "\n"
    ch = [reps[i::procs] for i in range(procs)]
    def work(c):
        o = subprocess.run([os.path.join(HERE, os.environ.get("STBIN", "st"))], input=head + f"{len(c)}\n" + "\n".join(f"{a} {b} {w}" for a, b, w in c) + "\n",
                           capture_output=True, text=True)
        if o.returncode: raise RuntimeError(o.stderr)
        return int(o.stdout)
    with ThreadPoolExecutor(procs) as ex:
        return sum(ex.map(work, [c for c in ch if c]))
ARCH = {81: 5598813339319110892648458841, 80: 510043681985214362189452683790,
        79: 2172201447267268468885785548086840, 78: 84280113614446195949400809896567380}
k10 = [i for i, k in enumerate(kmin) if k == 10]
k9 = sorted([i for i, k in enumerate(kmin) if k == 9], key=lambda i: -len(orbs[i]))   # 60, 20, 10
order = k9 + k10                                     # pos 78, 79, 80, 81
prev = 0
for p in (81, 80, 79, 78):
    t = time.time(); s = S_of(order[p - 78:]); v = s - prev; prev = s
    print(f"pos {p}: orbit size {len(orbs[order[p-78]])}  value {v}  archive {ARCH[p]}  {'MATCH' if v == ARCH[p] else 'DIFF'}  {time.time()-t:.1f}s", flush=True)
