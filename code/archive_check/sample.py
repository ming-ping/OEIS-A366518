"""Random-sample slice check for every level that has Tier 3 in data/.
For each such level, draw M slices (or value-weighted ones with WEIGHTED=1), recompute
c_0..c_4 and Tr(G0) with slc3 and compare with the archive.  Levels without Tier 3
are skipped.  usage: sample.py M [procs] [seed]; KSEL=0,1,2 restricts to those k strata"""
import sys, os, random, subprocess, time, json
from concurrent.futures import ThreadPoolExecutor
sys_argv = sys.argv[:]; sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "slicecheck.py")).read().split("if __name__")[0].replace("HERE = os.path.dirname(os.path.abspath(__file__))", f"HERE = {HERE!r}"))
M = int(sys_argv[1]); procs = int(sys_argv[2]) if len(sys_argv) > 2 else 6; seed = int(sys_argv[3]) if len(sys_argv) > 3 else 2026
for p in range(81, -1, -1):
    if p not in POS: POS[p] = _rep_orbit(p)
assert sorted(len(orbs[o]) for o in POS.values()) == sorted(len(o) for o in orbs) and len(set(POS.values())) == 82
rng = random.Random(seed)
def load_w(pos):
    mem = members(pos)
    raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(mem["slices"])).read()
    N = struct.unpack_from("<IIQQ", raw, 8)[2]
    w = np.frombuffer(raw, dtype="<u8", count=N, offset=32 + 4 * N + 2 * N + 2 * N)
    return None, None, None, None, None, w
jobs = []
KSEL = set(map(int, os.environ['KSEL'].split(','))) if os.environ.get('KSEL') else None
import json as _j
_K = {p: _j.loads(members(p)["manifest"])["k"] for p in range(82) if "manifest" in members(p)}
for pos in range(82):
    if KSEL is not None and _K[pos] not in KSEL: continue
    if not has_slices(pos): continue
    rep_a, bs, bi, x, y, cs = load(pos)
    W = None
    if os.environ.get('WEIGHTED'):
        _, _, _, _, _, w_ = load_w(pos)
        W = [int(w_[i]) * sum(60 // (mu + 1 + bs[bi[i]][1]) * cs[i][mu] for mu in range(5)) for i in range(len(bi))]
    V = [v for p, o in POS.items() if p >= pos for v in orbs[o]]
    B = set(orbs[POS[pos]]); posV = {v: i for i, v in enumerate(V)}
    head = f"{len(V)}\n" + "\n".join(f"{lohi[v][0]} {lohi[v][1]} {int(v in B)}" for v in V) + "\n"
    picks = rng.choices(range(len(bi)), weights=W, k=M) if W else rng.sample(range(len(bi)), min(M, len(bi)))
    for i in picks:
        jobs.append((len(V), pos, i, head, (posV[their_to_my[rep_a]], posV[their_to_my[bs[bi[i]][0]]], int(x[i]), 31 ^ int(y[i])), cs[i]))
jobs.sort(key=lambda j: -j[0])
print(f"{len(jobs)} sampled slices over 82 levels", flush=True)
def work(j):
    nV, pos, i, head, (a, b, xx, yy), want = j
    t = time.time()
    o = subprocess.run([os.path.join(HERE, os.environ.get("SLC", "slc3"))], input=head + f"1\n{a} {b} {xx} {yy}\n", capture_output=True, text=True, check=True)
    got = [(int(h) << 128) | int(l) for h, l in (t.split(":") for t in o.stdout.split())]
    return pos, i, nV, got == want, time.time() - t
t0 = time.time(); res = []
with ThreadPoolExecutor(procs) as ex:
    for r in ex.map(work, jobs):
        res.append(r); print(json.dumps({"pos": r[0], "slice": r[1], "V": r[2], "match": r[3], "sec": round(r[4], 1)}), flush=True)
print(f"ALL MATCH: {all(r[3] for r in res)}  ({sum(r[3] for r in res)}/{len(res)})  levels covered: {len(set(r[0] for r in res))} (KSEL={os.environ.get('KSEL','all')})  {time.time()-t0:.0f}s")
