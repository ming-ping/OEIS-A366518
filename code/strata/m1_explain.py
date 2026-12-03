"""Which size-30 orbit, ranked last among the four, gives the M1 checkpoint's pos-74 value?
value = S(k>=9 + all four) - S(k>=9 + the other three)."""
import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = sys.argv[:1]
exec(open(os.path.join(HERE, "levels_tail.py")).read().split("ARCH = ")[0])
S4 = 553937475844912114520501694908309691          # S(levels >= 74), checked
M1 = 379132208039426739928820737190925060
k9 = [i for i, k in enumerate(kmin) if k >= 9]
for O in (71, 31, 64, 80):
    rest = [i for i in (71, 31, 64, 80) if i != O]
    t = time.time(); v = S4 - S_of(k9 + rest)
    print(f"orbit #{O} last: value(74) = {v} {'= M1 checkpoint' if v == M1 else ''} {time.time()-t:.0f}s", flush=True)
