"""Fix(H): number of H-invariant antichains of B_n supported on ranks {r, r+1}
(= independent sets of the middle-layers graph M fixed by every element of H).

H is given by generators; each generator is (perm, twist) with perm a list of length n
and twist in {0,1} (twist=1 composes with complementation S -> [n] \\ S, which is an
automorphism of M only when n = 2r+1).

The H-invariant independent sets are unions of H-orbits of vertices; an orbit is usable
only if it is itself independent. Fix(H) = #independent sets of the quotient graph.
"""
import os, subprocess, random, functools
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))
ISC = os.path.join(HERE, "isc")


def vertices(n, r):
    lo = [sum(1 << i for i in c) for c in combinations(range(n), r)]
    hi = [sum(1 << i for i in c) for c in combinations(range(n), r + 1)]
    return lo + hi


def act(n, g, s):
    perm, tw = g
    t = 0
    for i in range(n):
        if s >> i & 1:
            t |= 1 << perm[i]
    return ((1 << n) - 1) ^ t if tw else t


def comparable(a, b):
    return a != b and ((a & b) == a or (a & b) == b)


def quotient(n, r, gens):
    V = vertices(n, r)
    Vset = set(V)
    seen, orbits = set(), []
    for v in V:
        if v in seen:
            continue
        orb, stack = {v}, [v]
        while stack:
            w = stack.pop()
            for g in gens:
                u = act(n, g, w)
                assert u in Vset
                if u not in orb:
                    orb.add(u); stack.append(u)
        seen |= orb
        if not any(comparable(a, b) for a in orb for b in orb):
            orbits.append(sorted(orb))
    idx = {v: k for k, o in enumerate(orbits) for v in o}
    edges = set()
    for k, o in enumerate(orbits):
        for v in o:
            # neighbours of v in M: remove or add one element
            for i in range(n):
                w = v ^ (1 << i)
                if w in idx and idx[w] != k:
                    a, b = sorted((k, idx[w]))
                    edges.add((a, b))
    return orbits, sorted(edges)


def order(nv, edges, tries=24, seed=1):
    adj = [set() for _ in range(nv)]
    for a, b in edges:
        adj[a].add(b); adj[b].add(a)
    rnd = random.Random(seed)
    best, bestw = None, None
    starts = list(range(nv))
    rnd.shuffle(starts)
    for st in starts[:tries]:
        done, ordl = {st}, [st]
        remaining_nb = [len(adj[v]) for v in range(nv)]
        for u in adj[st]:
            remaining_nb[u] -= 1
        front = {st} if remaining_nb[st] > 0 else set()
        w = len(front)
        while len(ordl) < nv:
            # pick vertex that minimises the frontier after insertion
            cand = set()
            for f in front:
                cand |= adj[f] - done
            if not cand:
                cand = set(range(nv)) - done
            def cost(v):
                closes = sum(1 for u in adj[v] if u in front and remaining_nb[u] == 1)
                opens = 1 if len(adj[v] - done) > 0 else 0
                return (opens - closes, -len(adj[v] & done), rnd.random())
            v = min(cand, key=cost)
            done.add(v); ordl.append(v)
            for u in adj[v]:
                remaining_nb[u] -= 1
            front = {u for u in front | {v} if remaining_nb[u] > 0}
            w = max(w, len(front))
        if bestw is None or w < bestw:
            best, bestw = ordl, w
    return best, bestw


@functools.lru_cache(maxsize=None)
def _count(nv, edges, tries):
    if nv == 0:
        return 1, 'empty'
    ordl, w = order(nv, list(edges), tries)
    inp = f"{nv} {len(edges)}\n" + "\n".join(f"{a} {b}" for a, b in edges) + "\n" + " ".join(map(str, ordl)) + "\n"
    out = subprocess.run([ISC], input=inp, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr)
    return int(out.stdout.strip()), out.stderr.strip()


def fix(n, r, gens, tries=24, verbose=False):
    orbits, edges = quotient(n, r, gens)
    val, info = _count(len(orbits), tuple(edges), tries)
    if verbose:
        print(f"  orbits={len(orbits)} edges={len(edges)} {info}", flush=True)
    return val


ISCB = os.path.join(HERE, "iscb")


def order_bip(nL, nR, edges, tries=24, seed=1):
    """Greedy order of left vertices keeping the set of active right vertices small."""
    adjL = [set() for _ in range(nL)]
    degR = [0] * nR
    for a, b in edges:
        adjL[a].add(b); degR[b] += 1
    rnd = random.Random(seed)
    best, bestw = None, None
    starts = list(range(nL)); rnd.shuffle(starts)
    for st in starts[:tries]:
        rem = degR[:]
        active, done, ordl, w = set(), set(), [], 0
        v = st
        while True:
            done.add(v); ordl.append(v)
            for b in adjL[v]:
                rem[b] -= 1
                active.add(b)
            active = {b for b in active if rem[b] > 0}
            w = max(w, len(active))
            if len(ordl) == nL: break
            cand = [u for u in range(nL) if u not in done and adjL[u] & active] or [u for u in range(nL) if u not in done]
            def cost(u):
                opens = sum(1 for b in adjL[u] if b not in active and rem[b] > 1)
                closes = sum(1 for b in adjL[u] if b in active and rem[b] == 1)
                return (opens - closes, -len(adjL[u] & active), rnd.random())
            v = min(cand, key=cost)
        if bestw is None or w < bestw:
            best, bestw = ordl, w
    return best, bestw


def fix_bip(n, r, gens, tries=24, verbose=False):
    assert not any(tw for _, tw in gens)
    orbits, edges = quotient(n, r, gens)
    lo = [k for k, o in enumerate(orbits) if bin(o[0]).count("1") == r]
    hi = [k for k, o in enumerate(orbits) if bin(o[0]).count("1") == r + 1]
    li = {k: i for i, k in enumerate(lo)}; hi_i = {k: i for i, k in enumerate(hi)}
    E = []
    for a, b in edges:
        if a in li: E.append((li[a], hi_i[b]))
        else: E.append((li[b], hi_i[a]))
    ordl, w = order_bip(len(lo), len(hi), E, tries)
    inp = f"{len(lo)} {len(hi)} {len(E)}\n" + "\n".join(f"{a} {b}" for a, b in E) + "\n" + " ".join(map(str, ordl)) + "\n"
    out = subprocess.run([ISCB], input=inp, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr)
    if verbose:
        print(f"  L={len(lo)} R={len(hi)} predicted_width={w} {out.stderr.strip()}", flush=True)
    return int(out.stdout.strip())


ISCC = os.path.join(HERE, "iscc")


def fix_cc(n, r, gens, verbose=False):
    """Branch + components + cache counter (best for twisted, non-bipartite quotients)."""
    orbits, edges = quotient(n, r, gens)
    if not orbits:
        return 1
    inp = f"{len(orbits)} {len(edges)}\n" + "\n".join(f"{a} {b}" for a, b in edges) + "\n"
    out = subprocess.run([ISCC], input=inp, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr)
    if verbose:
        print(f"  {out.stderr.strip()}", flush=True)
    return int(out.stdout.strip())
