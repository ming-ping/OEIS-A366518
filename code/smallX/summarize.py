"""Recompute the small-support strata S_1..S_8 from the recorded shadow histogram
(hist.json) and evaluate the overlap-corrected lower bound of the paper.

hist.json maps "r,s" -> number of r-subsets X of the 126 four-sets with
|upper shadow(X)| = s.  S_r = sum_X (2^(126-s) - 1).
"""
import json, os
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__))
hist = json.load(open(os.path.join(HERE, "hist.json")))
S = {}
count = {}
for key, n in hist.items():
    r, s = map(int, key.split(","))
    S[r] = S.get(r, 0) + n * (2 ** (126 - s) - 1)
    count[r] = count.get(r, 0) + n
print(" r   subsets      C(126,r)   S_r")
for r in range(1, 9):
    ok = count[r] == comb(126, r)
    print(f"{r:2d}  {count[r]:12d}  {comb(126,r):12d}  {S[r]}   {'ok' if ok else 'MISMATCH'}")
total = sum(S.values())
overlap = sum(comb(126, r) for r in range(1, 9)) ** 2
bound = 2 * total - overlap
print("sum S_1..S_8 =", total)
print("2*sum - overlap^2 =", bound, "= %.4e" % bound)
