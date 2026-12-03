"""Independent reader for the D(9;4,5) archive.  For one level it checks, exactly:
  T3 -> T2 : for every b-orbit, sum over its slices of w * c_mu (mu = 0..4) and
             w * Tr(G0) equal Tier-2 c_sum / tr1_sum;
  T2 -> T1 : mult_a * sum over b-orbits (grouped by add_b) of mult_b * c_sum equals
             Tier-1 lvl_c_tot (same for Tr(G0)); mult_a * sum_b mult_b * pair_acc
             equals grand60;
  T1       : sum_mu 60/(mu+1) M0_mu + 60/(mu+2) M1_mu = grand60 = 10 * exact_val
             = 10 * manifest value.
Levels without Tier 3 skip the T3 -> T2 check (reported as null).
usage: reader.py POS [POS ...]
"""
import sys, os, io, json, struct, time
import numpy as np
import zstandard
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from archive_data import members

MASK16 = np.uint64(0xFFFF)


def u256(b, off):
    return sum(struct.unpack_from("<Q", b, off + 8 * i)[0] << (64 * i) for i in range(4))


def group_sum_192(bi, starts, w, lo, hi, tp):
    """exact sum over contiguous groups of w * (lo + hi<<64 + tp<<128), w < 2^16 asserted."""
    out = [0] * len(starts)
    for wi, word in enumerate((lo, hi, tp)):
        for limb in range(4):
            part = (word >> np.uint64(16 * limb)) & MASK16
            prod = part * w                                   # < 2^32
            s = np.add.reduceat(prod, starts)                 # segment lengths < 2^32
            sh = 64 * wi + 16 * limb
            for g, v in enumerate(s.tolist()):
                out[g] += v << sh
    return out


def slice_check(mem, recs, nb2):
    """Tier 3 -> Tier 2; returns (slice count, ok)."""
    raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(mem["slices"])).read()
    assert raw[:8] == b"D9SLCE01"
    _, nb3, N, flags = struct.unpack_from("<IIQQ", raw, 8)
    off = 32

    def arr(dt):
        nonlocal off
        a = np.frombuffer(raw, dtype=dt, count=N, offset=off)
        off += a.nbytes
        return a

    bi, x, y, w = arr("<u4"), arr("<u2"), arr("<u2"), arr("<u8")
    cols = [(arr("<u8"), arr("<u8"), arr("<u8")) for _ in range(5)]
    tr = (arr("<u8"), arr("<u8"), arr("<u8")) if flags & 1 else None
    assert off == len(raw), (off, len(raw))
    assert int(w.max()) < 1 << 16 and np.all(np.diff(bi.astype(np.int64)) >= 0)
    starts = np.flatnonzero(np.r_[True, bi[1:] != bi[:-1]])
    gids = bi[starts]
    ok32 = len(gids) == nb2 and all(int(g) == i for i, g in enumerate(gids)) and \
        all(int(c) == r["xy"] for c, r in zip(np.diff(np.r_[starts, N]), recs))
    for mu in range(5):
        s = group_sum_192(bi, starts, w, *cols[mu])
        ok32 &= all(s[i] == recs[i]["c"][mu] for i in range(nb2))
    if tr is not None:
        s = group_sum_192(bi, starts, w, *tr)
        ok32 &= all(s[i] == recs[i]["tr1"] for i in range(nb2))
    return int(N), bool(ok32)


def check(pos):
    t0 = time.time()
    mem = members(pos)
    man = json.loads(mem["manifest"])
    assert man["pos"] == pos
    T1 = mem["marginals"]
    assert T1[:8] == b"D9MARG01"
    p1, khi, mult_a, nb1, xyo = struct.unpack_from("<IIIIQ", T1, 8)
    exact, grand60 = u256(T1, 32), u256(T1, 64)
    lvl = [[u256(T1, 96 + 32 * (5 * ab + mu)) for mu in range(5)] for ab in range(2)]
    ltr1 = u256(T1, 416)
    T2 = mem["borbits"]
    assert T2[:8] == b"D9BORB01"
    _, nb2, rep_a, mult_a2 = struct.unpack_from("<IIII", T2, 8)
    recs = []
    for i in range(nb2):
        o = 32 + 256 * i
        b, add_b, mult_b, cs, nQ, ad3, ad2, xyc, _ = struct.unpack_from("<HHIIIIIII", T2, o)
        recs.append(dict(add_b=add_b, mult_b=mult_b, xy=xyc, pair=u256(T2, o + 32),
                         c=[u256(T2, o + 64 + 32 * mu) for mu in range(5)], tr1=u256(T2, o + 224)))
    if "slices" in mem:
        N, t3 = slice_check(mem, recs, nb2)
    else:
        N, t3 = man["xy_orbits"], None
    res = {"pos": pos, "k": man["k"], "slices": int(N), "borbits": nb2,
           "exact": str(exact), "T3->T2": t3}
    M = [[mult_a * sum(r["mult_b"] * r["c"][mu] for r in recs if r["add_b"] == ab)
          for mu in range(5)] for ab in range(2)]
    res["T2->T1"] = M == lvl and mult_a * sum(r["mult_b"] * r["tr1"] for r in recs) == ltr1
    g = sum(60 // (mu + 1) * M[0][mu] + 60 // (mu + 2) * M[1][mu] for mu in range(5))
    res["T1 identity"] = g == grand60 == 10 * exact and exact == int(man["exact_val"])
    res["pair_acc"] = mult_a * sum(r["mult_b"] * r["pair"] for r in recs) == grand60
    res["sec"] = round(time.time() - t0, 1)
    return res


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(check(int(p))), flush=True)
