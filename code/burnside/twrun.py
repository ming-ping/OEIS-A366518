"""Driver for twc.c: Fix(c o pi) at n = 9 for complement-twisted involutions with no self-paired
middle fibre (pi_A in {id, (01)}).  Representatives of the first fibre are taken modulo the
centraliser of pi_B in S5 (it commutes with the twist and acts on every fibre simultaneously)."""
import sys, os, subprocess, json, time
from itertools import combinations, permutations
from concurrent.futures import ThreadPoolExecutor

S2 = [sum(1 << i for i in c) for c in combinations(range(5), 2)]
S3 = [sum(1 << i for i in c) for c in combinations(range(5), 3)]

def img(p, s): return sum(1 << p[i] for i in range(5) if s >> i & 1)

def states():
    up = []
    for pm in range(1024):
        u = 0
        for i in range(10):
            if pm >> i & 1:
                for j in range(10):
                    if S2[i] & S3[j] == S2[i]: u |= 1 << j
        up.append(u)
    return [(pm, qm) for pm in range(1024) for qm in range(1024) if qm & up[pm] == 0]

def fam(mask, S): return [S[i] for i in range(10) if mask >> i & 1]
def tomask(sets, S): return sum(1 << S.index(s) for s in sets)

def run(piA, piB, procs=12):
    J = states(); idx = {s: k for k, s in enumerate(J)}
    full = 31
    def sig_state(k):
        pm, qm = J[k]
        P = fam(pm, S2); Q = fam(qm, S3)
        # (P, Q) -> (sigma Q, sigma P): sigma(u) = B - pi_B(u); 3-sets -> 2-sets, 2-sets -> 3-sets
        nP = [full ^ img(piB, q) for q in Q]; nQ = [full ^ img(piB, p) for p in P]
        return idx[(tomask(nP, S2), tomask(nQ, S3))]
    sg = [sig_state(k) for k in range(len(J))]
    assert all(sg[sg[k]] == k for k in range(len(J)))
    # representatives: tau-orbits of middle 2-subsets of A
    A = range(4)
    mids = [frozenset(c) for c in combinations(A, 2)]
    tau = lambda T: frozenset(A) - frozenset(piA[i] for i in T)
    reps, seen = [], set()
    for T in mids:
        if T in seen: continue
        assert tau(T) != T, "self-paired middle fibre not supported"
        seen |= {T, tau(T)}; reps.append(T)
    var = {}
    for v, T in enumerate(reps): var[T] = (v, 0); var[tau(T)] = (v, 1)
    spec = [[var[T] for T in mids if i in T] for i in A]
    # centraliser of pi_B in S5 acting on states
    C = [p for p in permutations(range(5)) if all(p[piB[i]] == piB[p[i]] for i in range(5))]
    def act(p, k):
        pm, qm = J[k]
        return idx[(tomask([img(p, s) for s in fam(pm, S2)], S2), tomask([img(p, s) for s in fam(qm, S3)], S3))]
    seen = set(); orb = []
    for k in range(len(J)):
        if k in seen: continue
        o = {act(p, k) for p in C}; seen |= o; orb.append((k, len(o)))
    head = f"{len(J)}\n" + "\n".join(f"{pm} {qm}" for pm, qm in J) + "\n" + "\n".join(map(str, sg)) + "\n"
    head += "\n".join(" ".join(f"{v} {pr}" for v, pr in row) for row in spec) + "\n"
    chunks = [orb[i::procs] for i in range(procs)]
    def work(ch):
        inp = head + f"{len(ch)}\n" + "\n".join(f"{k} {w}" for k, w in ch) + "\n"
        out = subprocess.run([os.path.join(os.path.dirname(os.path.abspath(__file__)), "twc")], input=inp, capture_output=True, text=True)
        if out.returncode: raise RuntimeError(out.stderr)
        return int(out.stdout)
    with ThreadPoolExecutor(procs) as ex:
        tot = sum(ex.map(work, chunks))
    return tot, len(orb), len(C)

if __name__ == "__main__":
    name = sys.argv[1]
    cfg = {"c*": ([0, 1, 2, 3], [0, 1, 2, 3, 4]),
           "c*21111111": ([0, 1, 2, 3], [0, 1, 2, 4, 3]),
           "c*2211111": ([0, 1, 2, 3], [0, 2, 1, 4, 3]),
           "c*222111": ([1, 0, 2, 3], [0, 2, 1, 4, 3])}[name]
    t = time.time(); v, no, nc = run(*cfg, procs=int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    print(name, v, f"orbits={no} |C|={nc} {time.time()-t:.0f}s", flush=True)
