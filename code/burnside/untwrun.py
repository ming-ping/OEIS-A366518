"""Driver for untw.c (n = 9, pi = (01)(23) x pi_B).  Splits the invariant (x, ytrue) pairs over processes."""
import sys, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
def img(p, s): return sum(1 << p[i] for i in range(5) if s >> i & 1)
def run(piB, procs=10):
    # x: subset of the five 4-subsets; 4-subset j = complement of point (4 - j) in combinations order
    from itertools import combinations
    S4 = [sum(1 << i for i in c) for c in combinations(range(5), 4)]
    S1 = [1 << i for i in range(5)]
    def inv(mask, S): return sum(1 << S.index(img(piB, S[i])) for i in range(5) if mask >> i & 1) == mask
    xs = [x for x in range(32) if inv(x, S4)]; ys = [y for y in range(32) if inv(y, S1)]
    jobs = [(x, y) for x in xs for y in ys]
    ch = [jobs[i::procs] for i in range(procs)]
    arg = "".join(map(str, piB))
    def work(c):
        inp = f"{len(c)}\n" + "\n".join(f"{x} {y}" for x, y in c) + "\n"
        o = subprocess.run([os.path.join(HERE, "untw"), arg], input=inp, capture_output=True, text=True)
        if o.returncode: raise RuntimeError(o.stderr)
        return int(o.stdout)
    with ThreadPoolExecutor(procs) as ex:
        return sum(ex.map(work, ch)), len(jobs)
if __name__ == "__main__":
    name = sys.argv[1]
    piB = {"2211111": [0, 1, 2, 3, 4], "222111": [1, 0, 2, 3, 4], "22221": [1, 0, 3, 2, 4]}[name]
    t = time.time(); v, nj = run(piB, int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    print(name, v, f"jobs={nj} {time.time()-t:.0f}s", flush=True)
