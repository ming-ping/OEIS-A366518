"""Independent check of the archive's b-orbit decomposition: for each level, compute the orbits of
Stab(a) (inside S5 x monotone duality, order 240) on V_pos myself, and check that the archived
b representatives meet every orbit exactly once with mult_b = orbit size.  Also checks orb_sz."""
import sys, os, struct, tarfile, glob
from itertools import combinations, permutations
sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "slicecheck.py")).read().split("def load(pos):")[0].replace("HERE = os.path.dirname(os.path.abspath(__file__))", f"HERE = {HERE!r}"))
S2 = [sum(1 << i for i in c) for c in combinations(range(5), 2)]; S3 = [sum(1 << i for i in c) for c in combinations(range(5), 3)]
def pm(p, m, S): return sum(1 << S.index(sum(1 << p[b] for b in range(5) if S[i] >> b & 1)) for i in range(10) if m >> i & 1)
c23 = [S3.index(31 ^ S2[i]) for i in range(10)]          # 2-set i -> index of its complement 3-set
def dual(lo, hi):
    lo2 = sum(1 << i for i in range(10) if not (hi >> c23[i] & 1))
    hi2 = sum(1 << c23[i] for i in range(10) if not (lo >> i & 1))
    return lo2, hi2
G = []
for p in permutations(range(5)):
    G.append(lambda s, p=p: (pm(p, s[0], S2), pm(p, s[1], S3)))
    G.append(lambda s, p=p: dual(*(pm(p, s[0], S2), pm(p, s[1], S3))))
acts = [[myidx[g(lohi[v])] for v in range(6212)] for g in G]
ok_all = True
for pos in range(82):
    T2 = members(pos)["borbits"]
    _, nb, rep_a, mult_a = struct.unpack_from("<IIII", T2, 8)
    recs = [struct.unpack_from("<HHI", T2, 32 + 256 * i) for i in range(nb)]
    if pos not in POS: POS[pos] = _rep_orbit(pos)
    a = their_to_my[rep_a]
    orb_a = {g[a] for g in acts}
    stab = [g for g in acts if g[a] == a]
    # V = levels >= pos, from rep_a of every level
    for p in range(pos, 82):
        if p not in POS: POS[p] = _rep_orbit(p)
    V = {v for p in range(pos, 82) for v in orbs[POS[p]]}
    seen, ok = {}, len(orb_a) == mult_a
    for b, add_b, mb in recs:
        bm = their_to_my[b]
        o = frozenset(g[bm] for g in stab)
        ok &= o <= V and o not in seen and len(o) == mb and add_b == int(bm in orb_a)
        seen[o] = 1
    ok &= sum(len(o) for o in seen) == len(V)
    ok_all &= ok
    if not ok: print("level", pos, "FAILS")
print("all 82 levels: b-orbits = Stab(a)-orbits of V exactly once, mult_b = orbit size, add_b = [b in orbit of a], mult_a = |orbit|:", ok_all)
