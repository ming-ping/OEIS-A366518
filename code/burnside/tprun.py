"""Driver for tp.c: S5-orbit representatives of (u1, u2) in J(5;2,3) (up-set form), split over processes."""
import os, sys, subprocess, time
from itertools import combinations, permutations
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
S2 = [sum(1 << i for i in c) for c in combinations(range(5), 2)]
S3 = [sum(1 << i for i in c) for c in combinations(range(5), 3)]
def up(m): return sum(1 << j for j in range(10) if any(m >> i & 1 and S2[i] & S3[j] == S2[i] for i in range(10)))
J = []
for lm in range(1024):
    req = up(lm); fr = 1023 ^ req; sub = fr
    while True:
        J.append((lm, req | sub))
        if sub == 0: break
        sub = (sub - 1) & fr
assert len(J) == 6212
idx = {s: i for i, s in enumerate(J)}
def ptab(p, S):
    t = [S.index(sum(1 << p[b] for b in range(5) if S[i] >> b & 1)) for i in range(10)]
    return [sum(1 << t[i] for i in range(10) if m >> i & 1) for m in range(1024)]
perms = list(permutations(range(5)))
act = [[idx[(T2[l], T3[h])] for (l, h) in J] for T2, T3 in ((ptab(p, S2), ptab(p, S3)) for p in perms)]
reps = []
seen1 = set()
for u1 in range(len(J)):
    if u1 in seen1: continue
    orb1 = {a[u1] for a in act}; seen1 |= orb1
    stab = [a for a in act if a[u1] == u1]
    seen2 = set()
    for u2 in range(len(J)):
        if u2 in seen2: continue
        o2 = {a[u2] for a in stab}; seen2 |= o2
        reps.append((u1, u2, len(orb1) * len(o2)))
assert sum(w for _, _, w in reps) == len(J) ** 2
print("reps", len(reps), flush=True)
procs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
ch = [reps[i::procs] for i in range(procs)]
def work(c):
    inp = f"{len(c)}\n" + "\n".join(f"{J[a][0]} {J[a][1]} {J[b][0]} {J[b][1]} {w}" for a, b, w in c) + "\n"
    o = subprocess.run([os.path.join(HERE, "tp")], input=inp, capture_output=True, text=True)
    if o.returncode: raise RuntimeError(o.stderr)
    return int(o.stdout)
t = time.time()
with ThreadPoolExecutor(procs) as ex:
    tot = sum(ex.map(work, ch))
print("21111111", tot, f"{time.time()-t:.0f}s", flush=True)
