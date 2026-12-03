"""Untwisted involution with pi_A = (01)(23) on A = {0,1,2,3} and an involution pi_B on B (n = m + 4),
in the monotone (up-set) view.  Fibres: a = {0,1}, b = {2,3}, x = {}, y = A are tau-fixed and must be
pi_B-invariant; {0,2} <-> {1,3} and {0,3} <-> {1,2} pair up (v1 = pi_B u1, v2 = pi_B u2); singletons and
triples pair up.  Then
  Fix = sum_{x,y inv} w_x w_y sum_{a,b inv} sum_{u1,u2}
        L_x(a & u1 & u2) L_x(b & u1 & pi u2) U_y(b | u1 | u2) U_y(a | u1 | pi u2)
(hi masks are ANDed in L, lo masks ORed in U).  Validated here against direct quotient counts at n = 7."""
from itertools import combinations

def setup(n, piB):
    r = n // 2; m = n - 4
    sub = lambda k: [sum(1 << i for i in c) for c in combinations(range(m), k)] if 0 <= k <= m else []
    R = {k: sub(k) for k in range(-1, m + 2)}
    def ups(lo_sets, hi_rank):  # up-shadow of a family onto rank hi_rank
        return {h for h in R[hi_rank] for l in lo_sets if l & h == l}
    # middle fibre: up-set on ranks (r-2, r-1): lo subset R[r-2], hi subset R[r-1] containing up(lo)
    Lo, Hi = R[r - 2], R[r - 1]
    J = []
    for lm in range(1 << len(Lo)):
        lo = {Lo[i] for i in range(len(Lo)) if lm >> i & 1}
        need = ups(lo, r - 1)
        free = [h for h in Hi if h not in need]
        for fm in range(1 << len(free)):
            hi = need | {free[j] for j in range(len(free)) if fm >> j & 1}
            J.append((frozenset(lo), frozenset(hi)))
    img = lambda s: sum(1 << piB[i] for i in range(m) if s >> i & 1)
    pJ = {s: (frozenset(img(v) for v in s[0]), frozenset(img(v) for v in s[1])) for s in J}
    # singleton {i}: up-set on ranks (r-1, r); L_x(alpha) = #{(lo1 subset alpha, hi1 superset up(lo1) | x)}
    def L(x, alpha):
        tot = 0
        al = sorted(alpha)
        for k in range(1 << len(al)):
            lo = {al[j] for j in range(len(al)) if k >> j & 1}
            forced = ups(lo, r) | set(x)
            tot += 2 ** (len(R[r]) - len(forced))
        return tot
    # triple: up-set on ranks (r-3, r-2); hi part must contain beta (OR of middles' lo); lo part
    # must lie in y' = true (r-3)-sets of fibre A.  U_y(beta) = #{(lo3 subset ytrue, hi3 superset up(lo3) | beta)}
    def U(ytrue, beta):
        tot = 0
        yl = sorted(ytrue)
        for k in range(1 << len(yl)):
            lo = {yl[j] for j in range(len(yl)) if k >> j & 1}
            forced = ups(lo, r - 2) | set(beta)
            tot += 2 ** (len(R[r - 2]) - len(forced))
        return tot
    # x = fibre {}: up-set on ranks (r, r+1); its rank-r part x must be below singleton hi -> enters L via "forced"
    #  weight w_x = #choices of rank r+1 part containing up(x)
    xs = []
    for k in range(1 << len(R[r])):
        x = frozenset(R[r][j] for j in range(len(R[r])) if k >> j & 1)
        xs.append((x, 2 ** (len(R[r + 1]) - len(ups(x, r + 1)))))
    # y = fibre A: up-set on ranks (r-4, r-3): lo part (rank r-4) forces its up-shadow; ytrue = true (r-3)-sets
    ys = []
    for k in range(1 << len(R[r - 3])):
        yt = frozenset(R[r - 3][j] for j in range(len(R[r - 3])) if k >> j & 1)
        # rank r-4 part: any family whose up-shadow lies inside yt
        cnt = 0
        for k2 in range(1 << len(R[r - 4])):
            lo = {R[r - 4][j] for j in range(len(R[r - 4])) if k2 >> j & 1}
            if ups(lo, r - 3) <= set(yt): cnt += 1
        ys.append((yt, cnt))
    return J, pJ, L, U, xs, ys, img

def fix_untw(n, piB):
    J, pJ, L, U, xs, ys, img = setup(n, piB)
    inv = [s for s in J if pJ[s] == s]
    tot = 0
    for x, wx in xs:
        if frozenset(img(v) for v in x) != x: continue
        for yt, wy in ys:
            if frozenset(img(v) for v in yt) != yt: continue
            cL, cU = {}, {}
            def Lc(a):
                if a not in cL: cL[a] = L(x, a)
                return cL[a]
            def Uc(b):
                if b not in cU: cU[b] = U(yt, b)
                return cU[b]
            for a in inv:
                for b in inv:
                    for u1 in J:
                        for u2 in J:
                            pu2 = pJ[u2]
                            tot += wx * wy * (Lc(a[1] & u1[1] & u2[1]) * Lc(b[1] & u1[1] & pu2[1])
                                              * Uc(b[0] | u1[0] | u2[0]) * Uc(a[0] | u1[0] | pu2[0]))
    return tot

if __name__ == "__main__":
    import sys; sys.path.insert(0, ".")
    from fix import fix_bip
    for piB, name in [([0, 1, 2], "(01)(23)"), ([1, 0, 2], "(01)(23)(45)")]:
        perm = [1, 0, 3, 2] + [4 + p for p in piB]
        print(name, fix_untw(7, piB), fix_bip(7, 3, [(perm, 0)]), flush=True)
