"""Driver for st.c: restricted strata S(k >= kappa), (a,b) reduced modulo S5, split over processes."""
import sys, os, subprocess, time
from itertools import permutations
from concurrent.futures import ThreadPoolExecutor
sys.argv_saved = sys.argv; sys.argv = [sys.argv[0]]
import importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
# reuse the orbit/k machinery from strata.py without numpy
src = open(os.path.join(HERE, "strata.py")).read()
src = src.split("# L_x[alpha], U_y[beta]")[0].replace("import numpy as np\n", "")
ns = {}; exec(src, ns)
lohi, orbs, kmin, S2, S3, pmask, idx = ns["lohi"], ns["orbs"], ns["kmin"], ns["S2"], ns["S3"], ns["pmask"], ns["idx"]
ARCH = {10: 5598813339319110892648458841, 9: 86452825105395449632648784897338010,
        8: 315941439838917459973841426084904275760, 7: 11098081183719637536436676921642794056990,
        6: 42361708158143201520420890845869835059295}
perms = list(permutations(range(5)))
def run(kap, procs=10):
    U = [v for o, k in zip(orbs, kmin) if k >= kap for v in o]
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
        o = subprocess.run([os.path.join(HERE, "st")], input=head + f"{len(c)}\n" + "\n".join(f"{a} {b} {w}" for a, b, w in c) + "\n",
                           capture_output=True, text=True)
        if o.returncode: raise RuntimeError(o.stderr)
        return int(o.stdout)
    with ThreadPoolExecutor(procs) as ex:
        return sum(ex.map(work, ch)), len(U), len(reps)
if __name__ == "__main__":
    for kap in map(int, sys.argv_saved[1:]):
        t = time.time(); s, nU, nr = run(kap)
        want = sum(v for k, v in ARCH.items() if k >= kap)
        print(f"k>={kap}: |U|={nU} reps={nr} S={s} archive={want} {'MATCH' if s == want else 'DIFF'} {time.time()-t:.0f}s", flush=True)
