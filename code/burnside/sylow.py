"""C_full(9;4,5) modulo prime powers from fixed-point counts of p-subgroups.

For a p-group P acting on X:  |X| = sum over points; a point whose stabiliser has order
p^h lies in an orbit of size |P|/p^h.  Hence for e <= v = log_p |P|:
    |X| == #{x : |Stab_P(x)| > |P| / p^e}   (mod p^e),
and #{x : Stab(x) = H} = g(H) with Fix(H) = sum_{K >= H} g(K)  (downward recursion).
Only Fix(H) for |H| > |P|/p^e are needed.
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
from fix import fix, fix_bip, fix_cc

N = 9
CACHEF = None
ID = (tuple(range(N)), 0)

def comp(a, b):  # a after b
    return (tuple(a[0][b[0][i]] for i in range(N)), a[1] ^ b[1])

def closure(gens):
    els = {ID}; frontier = [ID]
    while frontier:
        nf = []
        for x in frontier:
            for g in gens:
                y = comp(g, x)
                if y not in els:
                    els.add(y); nf.append(y)
        frontier = nf
    return frozenset(els)

def transp(*pairs):
    p = list(range(N))
    for a, b in pairs:
        p[a], p[b] = b, a
    return (tuple(p), 0)

def cyc(*c):
    p = list(range(N))
    for i in range(len(c)): p[c[i]] = c[(i + 1) % len(c)]
    return (tuple(p), 0)

TW = (tuple(range(N)), 1)

def all_subgroups(P):
    """All subgroups of a small group P (frozenset of elements), by closure of generator sets."""
    els = sorted(P)
    subs = {closure([ID])}
    frontier = list(subs)
    while frontier:
        nf = []
        for H in frontier:
            for g in els:
                if g in H: continue
                K = closure(list(H) + [g]) if len(H) < 16 else closure(gens_of(H) + [g])
                if K not in subs:
                    subs.add(K); nf.append(K)
        frontier = nf
    return subs

_gens = {}
def gens_of(H):
    if H in _gens: return _gens[H]
    g, cur = [], closure([ID])
    for x in sorted(H):
        if x not in cur:
            g.append(x); cur = closure(g)
    _gens[H] = g
    return g

def fixH(H):
    g = gens_of(H)
    if not g: raise ValueError("identity")
    if any(t for _, t in g):
        return fix_cc(9, 4, g)
    return fix_bip(9, 4, g)

def residue(P, p, e, cache):
    v = len(P).bit_length() - 1 if p == 2 else round(__import__('math').log(len(P), p))
    thresh = len(P) // p ** e  # need |H| > thresh
    subs = [H for H in all_subgroups(P) if len(H) > thresh]
    subs.sort(key=len, reverse=True)
    print(f"p={p} |P|={len(P)} subgroups needed={len(subs)}", flush=True)
    F = {}
    for i, H in enumerate(subs):
        key = str(sorted(gens_of(H)))
        if key not in cache:
            t = time.time(); cache[key] = str(fixH(H))
            if CACHEF: json.dump(cache, open(CACHEF, "w"))
            if time.time() - t > 2: print(f"  |H|={len(H)} {time.time()-t:.1f}s", flush=True)
        F[H] = int(cache[key])
    g = {}
    for H in subs:  # largest first
        g[H] = F[H] - sum(g[K] for K in g if len(K) > len(H) and H < K)
    return sum(g.values()) % p ** e, len(subs)

if __name__ == "__main__":
    which = sys.argv[1]
    cachef = os.path.join(HERE, f"sylow_cache_{which}.json"); globals()["CACHEF"] = cachef
    try: cache = json.load(open(cachef))
    except FileNotFoundError: cache = {}
    if which == "3":
        P = closure([cyc(0, 1, 2), cyc(3, 4, 5), cyc(6, 7, 8), cyc(0, 3, 6)])  # C3 wr C3, wait: needs (0 3 6)(1 4 7)(2 5 8)
        P = closure([cyc(0, 1, 2), cyc(3, 4, 5), cyc(6, 7, 8), comp(comp(cyc(0, 3, 6), cyc(1, 4, 7)), cyc(2, 5, 8))])
        e = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        r, k = residue(P, 3, e, cache)
    elif which == "2":
        W = [transp((0, 1)), transp((2, 3)), transp((4, 5)), transp((6, 7)),
             transp((0, 2), (1, 3)), transp((4, 6), (5, 7)), transp((0, 4), (1, 5), (2, 6), (3, 7)), TW]
        P = closure(W)
        e = int(sys.argv[2]) if len(sys.argv) > 2 else 7
        r, k = residue(P, 2, e, cache)
    else:
        p = int(which); c = cyc(*range(p)); P = closure([c]); e = 1
        r, k = residue(P, p, 1, cache)
    json.dump(cache, open(cachef, "w"))
    print(f"C_full(9;4,5) mod {int(which)**e} = {r}   (subgroups used: {k})")
