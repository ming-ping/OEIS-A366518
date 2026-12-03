"""Band P-coefficient formula (Van Hirtum-style shift-two split, specialised to a band).

C_full(m+2; k, k+1) = |[t_{k+2}, t_k]| in FD(m+2), t_r(S) = [|S| >= r].
Splitting two coordinates, f = (f_00, f_01, f_10, f_11) with f_T in [t_{k+2-|T|}, t_{k-|T|}] on B_m:

  C_full(m+2;k,k+1) = sum_{alpha <= beta in I} |[t_{k+2}, t_k ^ alpha]| * 2^{comp(beta \\ alpha)} * |[t_k v beta, t_{k-2}]|

with I = [t_{k+1}, t_{k-1}] on B_m (= band antichains of B_m on ranks k-1, k) and comp = number of
connected components of beta \\ alpha in the comparability graph.  We check it against brute force.
"""
import sys
from itertools import combinations

def run(m, k):
    ranks = {r: [sum(1 << i for i in c) for c in combinations(range(m), r)] for r in range(m + 1)}
    def upsets(rlo):
        """Up-sets inside ranks (rlo, rlo+1), encoded as (lo_mask, hi_mask) over index lists."""
        lo, hi = ranks.get(rlo, []), ranks.get(rlo + 1, [])
        out = []
        for a in range(1 << len(lo)):
            need = 0
            for i, s in enumerate(lo):
                if a >> i & 1:
                    for j, t in enumerate(hi):
                        if s & t == s: need |= 1 << j
            free = [j for j in range(len(hi)) if not need >> j & 1]
            for b in range(1 << len(free)):
                h = need
                for t, j in enumerate(free):
                    if b >> t & 1: h |= 1 << j
                out.append((a, h))
        return out
    I = upsets(k - 1)  # f_01 in [t_{k+1}, t_{k-1}]: free on ranks k-1, k
    lo, hi = ranks[k - 1], ranks[k]
    # A(alpha) = #{g in [t_{k+2}, t_k] (free on ranks k, k+1) with g <= alpha}; alpha is 1 on rank >= k+1
    rk, rk1 = ranks[k], ranks.get(k + 1, [])
    def A(alpha_k):
        tot = 0
        sub = alpha_k
        while True:
            covered = 0
            for i, s in enumerate(rk):
                if sub >> i & 1:
                    for j, t in enumerate(rk1):
                        if s & t == s: covered |= 1 << j
            tot += 2 ** (len(rk1) - bin(covered).count("1"))
            if sub == 0: break
            sub = (sub - 1) & alpha_k
        return tot
    # B(beta) = #{g in [t_k, t_{k-2}] (free on ranks k-2, k-1) with g >= beta}; beta is 0 below rank k-1
    rm2, rm1 = ranks.get(k - 2, []), ranks[k - 1]
    def B(beta_km1):
        # g's rank-(k-1) part must contain beta's; g's rank-(k-2) part Y must have up(Y) within g's k-1 part
        tot = 0
        n1 = len(rm1)
        free = [j for j in range(n1) if not beta_km1 >> j & 1]
        for b in range(1 << len(free)):
            g1 = beta_km1
            for t, j in enumerate(free):
                if b >> t & 1: g1 |= 1 << j
            # number of Y subset of rank k-2 with all supersets in rank k-1 inside g1
            ok = 0
            allowed = [i for i, s in enumerate(rm2) if all(g1 >> j & 1 for j, t in enumerate(rm1) if s & t == s)]
            tot += 2 ** len(allowed)
        return tot
    elems = [(a, h) for a, h in I]
    pos = {}
    nodes = [(0, i) for i in range(len(lo))] + [(1, j) for j in range(len(hi))]
    def comps(da, dh):
        vs = [(0, i) for i in range(len(lo)) if da >> i & 1] + [(1, j) for j in range(len(hi)) if dh >> j & 1]
        parent = {v: v for v in vs}
        def f(x):
            while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for (r1, i) in vs:
            if r1 == 0:
                for (r2, j) in vs:
                    if r2 == 1 and lo[i] & hi[j] == lo[i]:
                        parent[f((0, i))] = f((1, j))
        return len({f(v) for v in vs})
    Acache, Bcache = {}, {}
    total = 0
    for (a1, h1) in elems:          # alpha
        for (a2, h2) in elems:      # beta
            if a1 & a2 == a1 and h1 & h2 == h1:
                if h1 not in Acache: Acache[h1] = A(h1)
                if a2 not in Bcache: Bcache[a2] = B(a2)
                total += Acache[h1] * 2 ** comps(a2 & ~a1, h2 & ~h1) * Bcache[a2]
    return total, len(I)

if __name__ == "__main__":
    for m, k in [(1, 1), (3, 2), (4, 2), (4, 3), (5, 3)]:
        print(f"n={m+2} band ({k},{k+1}): band-PCoeff = {run(m, k)}", flush=True)
