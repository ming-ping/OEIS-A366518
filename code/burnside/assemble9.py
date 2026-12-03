"""Assemble the Burnside sum for C_full(9;4,5) from fix9.json and the claimed value.
Prints sum mod |G| (must be 0) and the orbit counts
  R_full   = orbits of all band antichains (independent sets of M4, empty included),
  R_single = orbits of the empty set and single-rank families (fixed points 2^o4 + 2^o5 - 1, or 1 if twisted),
  R_strict = R_full - R_single = orbits of the D(9;4,5) antichains (both ranks present)."""
import json, os, sys
from itertools import combinations
HERE = os.path.dirname(os.path.abspath(__file__))
from math import factorial
from burnside import partitions, perm_of, class_size
CLAIM = 186390830632381935006864239000595725903984
G = 2 * factorial(9)
d = json.load(open(os.path.join(HERE, "fix9.json")))
def orbits_on(k, p):
    seen, c = set(), 0
    for s in combinations(range(9), k):
        s = frozenset(s)
        if s in seen: continue
        c += 1; t = s
        while t not in seen: seen.add(t); t = frozenset(p[i] for i in t)
    return c
tot, tot1, missing = 0, 0, []
for part in partitions(9):
    p = perm_of(9, part); cs = class_size(9, part)
    for tw in (0, 1):
        name = ("c*" if tw else "") + "".join(map(str, part))
        tot1 += cs * (1 if tw else 2 ** orbits_on(4, p) + 2 ** orbits_on(5, p) - 1)
        if name == "111111111": fx = CLAIM
        elif name in d: fx = int(d[name]["fix"])
        else: missing.append(name); continue
        tot += cs * fx
print("missing:", missing)
assert tot1 % G == 0
print(f"|G| = {G}")
print(f"sum |class| Fix = {tot}")
print(f"sum mod |G| = {tot % G}   ({'INTEGRAL' if tot % G == 0 else 'NOT integral'})")
if not missing and tot % G == 0:
    R = tot // G; R1 = tot1 // G
    print(f"R_full(9;4,5)   = {R}")
    print(f"R_single(9)     = {R1}")
    print(f"R_strict(9;4,5) = {R - R1}")
