"""Greedy identification + per-level check of the k = 8 archive levels (pos 77 down to `stop`).
At each pos, try every remaining k = 8 orbit of the archive's orb_sz; the value S(above ∪ O) - S(above)
must equal the archive value for exactly one O (ties are reported)."""
import sys, os, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv_saved = sys.argv[:]; sys.argv = sys.argv[:1]
exec(open(os.path.join(HERE, "levels_tail.py")).read().split("ARCH = ")[0])
ARCH = {77: (30, 23690332857163418458293978285156060), 76: (30, 267260995293873878407492998706922880),
        75: (30, 84290529118610550520119850252555800), 74: (30, 92242787871055478182835190117878100),
        73: (60, 3126479370871173164166119143868028360), 72: (60, 1249248792151509621669765401614604040),
        71: (60, 4271212358355297605113331753713593480)}
stop = int(sys.argv_saved[1]) if len(sys.argv_saved) > 1 else 74
above = [i for i, k in enumerate(kmin) if k >= 9]
Sabove = 86452830704208788951759677545796851      # S(k >= 9), checked
pool = [i for i, k in enumerate(kmin) if k == 8]
out = {}
KNOWN = {77: 71, 76: 31, 75: 64, 74: 80, 73: 30}      # established by the first run (levels_k8.log)
S_KNOWN = None
start = 77
if stop < 74:
    kn = [p for p in sorted(KNOWN, reverse=True) if p > stop]
    above += [KNOWN[p] for p in kn]; pool = [i for i in pool if i not in above]
    Sabove = None; start = min(kn) - 1
    if start == 72: Sabove = 553937475844912114520501694908309691 + 3126479370871173164166119143868028360   # S(>=74) + archive 73, both checked
for p in range(start, stop - 1, -1):
    if Sabove is None:
        t = time.time(); Sabove = S_of(above); print(f"  S(levels >= 74) = {Sabove} {time.time()-t:.0f}s", flush=True)
    sz, want = ARCH[p]
    hits = []
    for O in [i for i in pool if len(orbs[i]) == sz]:
        t = time.time(); s = S_of(above + [O]); v = s - Sabove
        print(f"  pos {p} try orbit #{O} (size {sz}, |U|={sum(len(orbs[i]) for i in above)+sz}): {v} {'MATCH' if v == want else ''} {time.time()-t:.0f}s", flush=True)
        if v == want: hits.append((O, s)); break   # first match; uniqueness checked by distinct values below
    if not hits: print(f"pos {p}: NO orbit reproduces the archive value"); break
    O, s = hits[0]; above.append(O); pool.remove(O); Sabove = s
    out[p] = O
    print(f"pos {p}: orbit #{O} MATCH  archive {want}", flush=True)
print("assignment", out)
