"""Bookkeeping check of the archive's symmetry weights, for all 82 levels:
  (i)  for every b-orbit of a level with Tier 3, the sum of slice weights
       w equals (sum_x w_x)(sum_y w_y) = 33 * 33 = 1089;
  (ii) sum_b mult_b = |V_pos| (states in levels >= pos);
  (iii) mult_a = |B_pos| (size of the level's orbit).
Requires numpy and zstandard.
"""
import sys, os, io, struct, json
import numpy as np
import zstandard
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from archive_data import levels, members, has_slices

man = {}
for pos in levels():
    mem = members(pos)
    j = json.loads(mem["manifest"])
    T2 = mem["borbits"]
    _, nb, rep_a, mult_a = struct.unpack_from("<IIII", T2, 8)
    mult_b = [struct.unpack_from("<HHI", T2, 32 + 256 * i)[2] for i in range(nb)]
    w_ok = None
    if has_slices(pos):
        raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(mem["slices"])).read()
        N = struct.unpack_from("<IIQQ", raw, 8)[2]
        bi = np.frombuffer(raw, "<u4", N, 32)
        w = np.frombuffer(raw, "<u8", N, 32 + 8 * N)
        per_b = np.bincount(bi, weights=w.astype(np.float64), minlength=nb)
        w_ok = bool(np.all(per_b == 1089))
    man[pos] = dict(orb=j["orb_sz"], mult_a=mult_a, sum_mult_b=sum(mult_b), w_ok=w_ok, nb=nb)

V = 0
bad = []
for pos in range(81, -1, -1):
    if pos not in man:
        continue
    m = man[pos]
    V += m["orb"]
    ok = (m["w_ok"] in (None, True)) and m["sum_mult_b"] == V
    if not ok:
        bad.append((pos, m, V))
    m["V"] = V
with_t3 = [m for m in man.values() if m["w_ok"] is not None]
print("levels:", len(man), " with Tier 3:", len(with_t3))
print(" (i) sum w = 1089 for every b-orbit (levels with Tier 3):", all(m["w_ok"] for m in with_t3))
print(" (ii) sum mult_b = |V_pos| for every level:", all(m["sum_mult_b"] == m["V"] for m in man.values()))
from collections import Counter
print(" (iii) mult_a vs orbit size:", Counter((m["orb"], m["mult_a"]) for m in man.values()).most_common())
print(" failures:", bad[:5])
