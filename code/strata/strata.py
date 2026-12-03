"""Independent recomputation of the tail strata S(k >= kappa) of C_full(9;4,5).

A configuration's orbit level is the minimum level of its six middle fibres, so
S(k >= kappa) = number of band antichains of B9 = B4 x B5 whose six middle fibres all lie in
orbits with k >= kappa.  It is evaluated with my own derivation (antichain view):
   S = sum_{x,y} w_x w_y sum_{a,b in U} Tr((K1 K2)^2),
   K1[u,v] = L_x(hi(a)&hi(u)&hi(v)) U_y(lo(b)|lo(u)|lo(v)),  K2[u,v] = L_x(hi(b)&hi(u)&hi(v)) U_y(lo(a)|lo(u)|lo(v)),
in the monotone-function view (fibre f_T as an up-set; lo = true 2-sets, hi = true 3-sets), which is
the view in which the solver defines levels.  (In the antichain view the full total is the same, but
restricted counts differ, because a fibre's state is not the same object.)  Arithmetic: float64 matmuls
modulo eight primes < 2^20 (exact), recombined by CRT.
Orbits and k follow d9_band_cuda.cu: fibre as up-set (lo = P, hi = Q | up(P)), k = min |hi| over
the orbit under S5 x <monotone duality (lo,hi) -> (comp(~hi), comp(~lo))>.
"""
import sys, time
import numpy as np
from itertools import combinations, permutations

S1 = [1 << i for i in range(5)]
S2 = [sum(1 << i for i in c) for c in combinations(range(5), 2)]
S3 = [sum(1 << i for i in c) for c in combinations(range(5), 3)]
S4 = [sum(1 << i for i in c) for c in combinations(range(5), 4)]
def bits(m): return [i for i in range(10) if m >> i & 1]
up23 = [sum(1 << j for j in range(10) if S2[i] & S3[j] == S2[i]) for i in range(10)]
def upm(pm):
    u = 0
    for i in bits(pm): u |= up23[i]
    return u
J = [(pm, qm) for pm in range(1024) for qm in range(1024) if qm & upm(pm) == 0]
N = len(J); assert N == 6212
lohi = [(pm, qm | upm(pm)) for pm, qm in J]
idx = {s: k for k, s in enumerate(lohi)}
def pmask(perm, m, S):
    return sum(1 << S.index(sum(1 << perm[t] for t in range(5) if S[i] >> t & 1)) for i in bits(m))
comp32 = [S2.index(31 ^ s) for s in S3]  # 3-set j -> index of complementary 2-set
comp23 = [S3.index(31 ^ s) for s in S2]
def dual(lo, hi):
    nlo = sum(1 << comp32[j] for j in range(10) if not hi >> j & 1)
    nhi = sum(1 << comp23[i] for i in range(10) if not lo >> i & 1)
    return nlo, nhi
perms = list(permutations(range(5)))
seen = [-1] * N; orbs = []
for k in range(N):
    if seen[k] >= 0: continue
    o = set()
    for p in perms:
        lo, hi = pmask(p, lohi[k][0], S2), pmask(p, lohi[k][1], S3)
        o.add(idx[(lo, hi)]); o.add(idx[dual(lo, hi)])
    for v in o: seen[v] = len(orbs)
    orbs.append(sorted(o))
kmin = [min(bin(lohi[v][1]).count("1") for v in o) for o in orbs]
print("orbits", len(orbs), "sizes", sorted(len(o) for o in orbs)[:5], "...", flush=True)

# L_x[alpha], U_y[beta]
L = np.zeros((32, 1024), dtype=np.int64); U = np.zeros((32, 1024), dtype=np.int64)
for x in range(32):
    for al in range(1024):
        t = 0
        for pm in range(1024):
            if pm & ~al: continue
            t += 2 ** sum(1 for j in range(5) if not x >> j & 1 and not any(S3[i] & S4[j] == S3[i] for i in bits(pm)))
        L[x, al] = t
for y in range(32):
    for be in range(1024):
        t = 0
        allowed = 1023 & ~be
        for qm in range(1024):
            if qm & ~allowed: continue
            t += 2 ** sum(1 for j in range(5) if not y >> j & 1 and not any(S1[j] & S2[i] == S1[j] for i in bits(qm)))
        U[y, be] = t
assert L.max() <= 1450 and U.max() <= 1450
w = np.array([2 if x == 0 else 1 for x in range(32)])
PR = [1048573, 1048571, 1048549, 1048517, 1048507, 1048497, 1048447, 1048433]

def S_of(states):
    st = np.array(states)
    # monotone (up-set) view: singleton tables use AND of the middles' hi masks, triple tables OR of lo masks
    al = np.array([lohi[s][1] for s in states]); P = np.array([lohi[s][0] for s in states])
    n = len(states)
    tot = [0] * len(PR)
    for ai in range(n):
        for bi in range(n):
            A1 = al[ai] & al[:, None] & al[None, :]; B1 = P[bi] | P[:, None] | P[None, :]
            A2 = al[bi] & al[:, None] & al[None, :]; B2 = P[ai] | P[:, None] | P[None, :]
            # batch over (x,y): K[x,y] = L[x, A] * U[y, B]
            LA1, UB1, LA2, UB2 = L[:, A1], U[:, B1], L[:, A2], U[:, B2]  # (32,n,n)
            for pi, p in enumerate(PR):
                K1 = ((LA1 % p)[:, None] * (UB1 % p)[None, :]) % p   # (32,32,n,n)
                K2 = ((LA2 % p)[:, None] * (UB2 % p)[None, :]) % p
                M = np.fmod(np.matmul(K1.astype(np.float64), K2.astype(np.float64)), p)
                T = np.fmod(np.einsum("xyij,xyji->xy", M, M), p).astype(np.int64)
                tot[pi] = (tot[pi] + int((w[:, None] * w[None, :] * T % p).sum())) % p
    # CRT
    x, M = 0, 1
    for r, p in zip(tot, PR):
        x += M * ((r - x) * pow(M, -1, p) % p); M *= p
    return x

ARCH = {10: 5598813339319110892648458841, 9: 86452825105395449632648784897338010,
        8: 315941439838917459973841426084904275760, 7: 11098081183719637536436676921642794056990}
if __name__ == "__main__":
    kap_list = [int(a) for a in sys.argv[1:]] or [10, 9, 8]
    for kap in kap_list:
        Ustates = [v for o, k in zip(orbs, kmin) if k >= kap for v in o]
        t = time.time(); s = S_of(Ustates)
        want = sum(v for k, v in ARCH.items() if k >= kap)
        print(f"k>={kap}: |U|={len(Ustates)} S={s}  archive={want}  {'MATCH' if s == want else 'DIFF'}  {time.time()-t:.1f}s", flush=True)
