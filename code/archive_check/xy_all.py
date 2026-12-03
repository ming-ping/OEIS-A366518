"""Run the (x,y)-orbit bookkeeping check on every level that has Tier 3.

Usage: python3 xy_all.py
"""
import sys, os
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from archive_data import levels_with_slices


def job(pos):
    import xy_check
    return pos, xy_check.check(pos, "swap")


if __name__ == "__main__":
    order = levels_with_slices()
    res = {}
    with ProcessPoolExecutor(8) as ex:
        for pos, ok in ex.map(job, order):
            res[pos] = ok
            print(pos, ok, flush=True)
    print("(x,y)-orbit bookkeeping OK for", len(res), "levels with Tier 3:",
          all(res.values()))
