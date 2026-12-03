"""Run reader.check on every level in data/ and report the aggregated result.

Checks per level: Tier 2 -> Tier 1, the Tier 1 moment identity, pair_acc, and
Tier 3 -> Tier 2 where Tier 3 is present.  Prints one JSON line per level, then
the totals (which should be 86,060,528 slices and 92,164 b-orbits).
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reader import check
from archive_data import levels

if __name__ == "__main__":
    out = []
    for pos in levels():
        r = check(pos)
        out.append(r)
        print(json.dumps(r), flush=True)
    ok = lambda r: r["T2->T1"] and r["T1 identity"] and r["pair_acc"] and r["T3->T2"] in (True, None)
    with_t3 = [r for r in out if r["T3->T2"] is not None]
    print("levels", len(out), "all checks pass:", all(ok(r) for r in out))
    print("levels with Tier 3:", len(with_t3),
          " T3->T2 all pass:", all(r["T3->T2"] for r in with_t3))
    print("slices", sum(r["slices"] for r in out), "b-orbits", sum(r["borbits"] for r in out))
