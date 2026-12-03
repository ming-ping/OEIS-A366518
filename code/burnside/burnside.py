"""Full Burnside over Aut = S_n x Z2 (n = 2r+1) for antichains on the middle two ranks.
R(n) = (1/|G|) sum_g Fix(g).  Prints per-class Fix and the orbit count."""
import sys, time
from math import factorial
from collections import Counter
from fix import fix, quotient

def partitions(n, maxp=None):
    if maxp is None: maxp = n
    if n == 0: yield (); return
    for p in range(min(n, maxp), 0, -1):
        for rest in partitions(n - p, p): yield (p,) + rest

def perm_of(n, part):
    p, i = list(range(n)), 0
    for c in part:
        for j in range(c): p[i + j] = i + (j + 1) % c
        i += c
    return p

def class_size(n, part):
    d = 1
    for c, m in Counter(part).items(): d *= c ** m * factorial(m)
    return factorial(n) // d

def run(n, skip_identity_value=None, maxorbits=10**9, only=None):
    r = n // 2
    G = 2 * factorial(n)
    total, rows = 0, []
    for part in partitions(n):
        for tw in (0, 1):
            name = ("c*" if tw else "") + "".join(map(str, part))
            if only and name not in only: continue
            g = (perm_of(n, part), tw)
            orbits, edges = quotient(n, r, [g])
            if part == (1,) * n and not tw and skip_identity_value is not None:
                val = skip_identity_value
            elif len(orbits) > maxorbits:
                rows.append((name, class_size(n, part), None, len(orbits))); continue
            else:
                t = time.time(); val = fix(n, r, [g]); dt = time.time() - t
            cs = class_size(n, part)
            rows.append((name, cs, val, len(orbits)))
            print(f"{name:>14} |class|={cs:7d} orbits={len(orbits):3d} Fix={val}", flush=True)
    return G, rows

if __name__ == "__main__":
    n = int(sys.argv[1])
    G, rows = run(n)
    S = sum(cs * v for _, cs, v, _ in rows)
    print(f"|G|={G} sum={S} R={S // G} remainder={S % G}")
