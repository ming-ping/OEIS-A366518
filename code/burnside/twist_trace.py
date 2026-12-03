"""Twisted trace: Fix(c o pi) for a complement-twisted involution, via the B4 x B_m split (n = m + 4).

pi = pi_A x pi_B with pi_A an involution of A = {0,1,2,3}, pi_B an involution of B (m points).
t(T, U) = (A - pi_A T, B - pi_B U).  t-invariant band antichains are determined by the fibres on
representatives of tau-orbits, tau(T) = A - pi_A(T); triples are images of singletons, fibre A is the
image of fibre {} (= x).  Constraints of image fibres duplicate those of their partners, so

  Fix(t) = sum_x w_x sum_{middle representatives} prod_{i in A} L_x( AND_{T contains i} allowed(F_T) )

where allowed(F_T) = complement of the (r-1)-rank part Q_T of the middle fibre, and a self-paired
middle fibre (tau T = T) must satisfy F_T = sigma(F_T).
"""
import sys
from itertools import combinations, product

def setup(n, piA, piB):
    r = n // 2; m = n - 4
    sub = lambda k: [sum(1 << i for i in c) for c in combinations(range(m), k)] if 0 <= k <= m else []
    fullB = (1 << m) - 1
    def sig(u):  # B - pi_B(u)
        return fullB ^ sum(1 << piB[i] for i in range(m) if u >> i & 1)
    # middle fibre states: (P = rank r-2 subsets, Q = rank r-1 subsets) antichain in B_m
    Pm, Qm = sub(r - 2), sub(r - 1)
    J = []
    for pm in range(1 << len(Pm)):
        Ps = [Pm[i] for i in range(len(Pm)) if pm >> i & 1]
        for qm in range(1 << len(Qm)):
            Qs = [Qm[j] for j in range(len(Qm)) if qm >> j & 1]
            if all(p & q != p for p in Ps for q in Qs):
                J.append((frozenset(Ps), frozenset(Qs)))
    idx = {s: k for k, s in enumerate(J)}
    # sigma on states: (P, Q) -> (sigma Q, sigma P)  (P rank r-2 <-> sigma: rank m-(r-1) = r-2 when m = 2r-3 ... check)
    sJ = [idx[(frozenset(sig(q) for q in Q), frozenset(sig(p) for p in P))] for P, Q in J]
    Qidx = {q: j for j, q in enumerate(Qm)}
    allowed = [sum(1 << Qidx[q] for q in Qm if q not in Q) for P, Q in J]
    # singleton fibre {i}: (Ps = rank r-1 subsets, Qs = rank r subsets) antichain; L_x(alpha)
    Rr = sub(r); Rr1 = sub(r + 1)
    Ridx = {q: j for j, q in enumerate(Rr)}
    def L(xP, alpha):
        tot = 0
        for pm in range(1 << len(Qm)):
            if pm & ~alpha: continue
            Ps = [Qm[j] for j in range(len(Qm)) if pm >> j & 1]
            free = [q for q in Rr if q not in xP and not any(p & q == p for p in Ps)]
            tot += 2 ** len(free)
        return tot
    # fibre {} = x: P_x subset of rank-r subsets, Q_x subset rank r+1 not above P_x
    xs = []
    for xm in range(1 << len(Rr)):
        xP = frozenset(Rr[j] for j in range(len(Rr)) if xm >> j & 1)
        w = 2 ** len([z for z in Rr1 if not any(p & z == p for p in xP)])
        xs.append((xP, w))
    return J, sJ, allowed, L, xs, len(Qm)

def fix_twisted(n, piA, piB):
    J, sJ, allowed, L, xs, nq = setup(n, piA, piB)
    A = range(4)
    mids = [frozenset(c) for c in combinations(A, 2)]
    tau = lambda T: frozenset(A) - frozenset(piA[i] for i in T)
    reps, seen = [], set()
    for T in mids:
        if T in seen: continue
        seen |= {T, tau(T)}; reps.append(T)
    full = (1 << nq) - 1
    total = 0
    for xP, w in xs:
        cache = {}
        def Lx(a):
            if a not in cache: cache[a] = L(xP, a)
            return cache[a]
        for choice in product(range(len(J)), repeat=len(reps)):
            F = {}
            ok = True
            for T, s in zip(reps, choice):
                if tau(T) == T and sJ[s] != s: ok = False; break
                F[T] = s; F[tau(T)] = sJ[s]
            if not ok: continue
            prod = w
            for i in A:
                a = full
                for T in mids:
                    if i in T: a &= allowed[F[T]]
                prod *= Lx(a)
                if not prod: break
            total += prod
    return total

if __name__ == "__main__":
    ident = list(range(4))
    for n, piA, piB in [(7, ident, [0, 1, 2]), (7, ident, [1, 0, 2]), (7, [1, 0, 2, 3], [0, 1, 2]),
                        (7, [1, 0, 2, 3], [1, 0, 2]), (7, [1, 0, 3, 2], [0, 1, 2]), (7, [1, 0, 3, 2], [1, 0, 2])]:
        print(n, piA, piB, fix_twisted(n, piA, piB), flush=True)
