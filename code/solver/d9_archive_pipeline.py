#!/usr/bin/env python3
"""Resilient, resumable Tier 1/2/3 archival & verification pipeline for D(9;4,5).

Runs d9_band_cuda.cu one orbit level at a time, immediately verifies all 3 archive
tiers bit-exact against reference checkpoints and algebraic trace identities,
compresses Tier 3 slices with zstd (or gzip fallback), writes per-level SHA-256
manifests, and stops gracefully before --max-hours (default 9.5h) so no work is
lost on Colab.

The tier checks prove *internal consistency* of one run (Tier 1 <-> Tier 2 <->
Tier 3, including every per-moment total), not independence from the solver.
Independence comes from the n=8 gate, the OEIS anchor terms, and external
recomputation or the optional sum-check certificates.
"""
import argparse
import gzip
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time

EXPECTED_CFULL_9 = 186390830632381935006864239000595725903984
EXPECTED_D9_4_5  = 186220689448921465775132551696879841798257


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_u256(buf: bytes, off: int) -> int:
    w = struct.unpack_from("<4Q", buf, off)
    return w[0] | (w[1] << 64) | (w[2] << 128) | (w[3] << 192)


def move_verified(src: str, dst: str) -> None:
    """Copy src -> dst, verify size and SHA-256 at the destination, then delete src.

    Cross-filesystem moves (notably to a Google Drive FUSE mount) can truncate or
    corrupt silently; a level is only allowed to be marked complete after this
    check. Retries once, then raises so the pipeline stops before writing a
    manifest for a bad file.
    """
    size = os.path.getsize(src)
    digest = sha256_file(src)
    last = None
    for _attempt in range(2):
        if os.path.exists(dst):
            os.remove(dst)
        shutil.copyfile(src, dst)
        if os.path.getsize(dst) == size and sha256_file(dst) == digest:
            os.remove(src)
            return
        last = (size, os.path.getsize(dst))
        os.remove(dst)
    raise RuntimeError(f"verified copy failed for {dst}: sizes {last}")


def load_reference_table(ref_path: str) -> dict:
    """Load optional 82-level reference table (JSON or checkpoints_d9_band dir)."""
    if not ref_path or not os.path.exists(ref_path):
        return {}
    if os.path.isfile(ref_path):
        return json.load(open(ref_path))
    ref = {}
    for p in range(82):
        fp = os.path.join(ref_path, f"level_{p}.txt")
        if not os.path.exists(fp):
            continue
        kv = {}
        for line in open(fp):
            if "=" in line:
                k, v = line.strip().split("=", 1)
                kv[k] = v
        ref[str(p)] = {
            "value": kv["value"],
            "seconds": float(kv["seconds"]),
            "xy_orbits": int(kv["xy_orbits"]),
        }
    return ref


def ensure_binary(bin_path: str, cuda_src: str) -> None:
    if os.path.exists(bin_path) and os.path.getsize(bin_path) > 0:
        return
    if not os.path.exists(cuda_src):
        sys.exit(f"FATAL: CUDA source not found at {cuda_src}")
    os.makedirs(os.path.dirname(os.path.abspath(bin_path)), exist_ok=True)
    print(f"[build] Compiling {cuda_src} -> {bin_path} ...", flush=True)
    r = subprocess.run(
        [
            "nvcc", "-O3", "-std=c++20", "-arch=native",
            "-lcublas", "-lcublasLt", cuda_src, "-o", bin_path,
        ],
        text=True,
        capture_output=True,
    )
    if r.stdout:
        print(r.stdout, flush=True)
    if r.stderr:
        print(r.stderr, file=sys.stderr, flush=True)
    if r.returncode != 0:
        sys.exit(r.returncode)


def verify_level_archives(pos: int, arch_dir: str, ref_table: dict) -> dict:
    """Verify Tier 1, Tier 2, and Tier 3 binary archives bit-exact for one level."""
    t0 = time.monotonic()
    m_path = os.path.join(arch_dir, f"marginals_level_{pos}.bin")
    b_path = os.path.join(arch_dir, f"borbits_level_{pos}.bin")
    s_path = os.path.join(arch_dir, f"slices_level_{pos}.d9s")

    # Tier 1: marginals_level_<pos>.bin
    mb = open(m_path, "rb").read()
    assert mb[:8] == b"D9MARG01", f"pos={pos}: bad Tier 1 magic {mb[:8]!r}"
    m_pos, k_hi, mult_a, n_borb, xy_tot = struct.unpack_from("<4IQ", mb, 8)
    exact_v = read_u256(mb, 32)
    grand60 = read_u256(mb, 64)
    M_c = [[read_u256(mb, 96 + (ab * 5 + mu) * 32) for mu in range(5)] for ab in range(2)]
    tr1_tot = read_u256(mb, 96 + 10 * 32)
    assert m_pos == pos, f"Tier 1 pos mismatch: {m_pos} != {pos}"
    assert grand60 == exact_v * 10, f"pos={pos}: grand60 != 10 * exact_val"
    recomp_g60 = sum(
        (60 // (mu + 1)) * M_c[0][mu] + (60 // (mu + 2)) * M_c[1][mu]
        for mu in range(5)
    )
    assert recomp_g60 == grand60, f"pos={pos}: Tier 1 moment identity failed"

    ref = ref_table.get(str(pos))
    if ref is not None:
        assert str(exact_v) == ref["value"], f"pos={pos}: exact_val {exact_v} != ref {ref['value']}"
        assert xy_tot == ref["xy_orbits"], f"pos={pos}: xy_orbits {xy_tot} != ref {ref['xy_orbits']}"

    # Tier 2: borbits_level_<pos>.bin
    bb = open(b_path, "rb").read()
    assert bb[:8] == b"D9BORB01", f"pos={pos}: bad Tier 2 magic"
    b_pos, b_cnt, b_repa, b_multa, _ = struct.unpack_from("<4IQ", bb, 8)
    assert b_pos == pos and b_cnt == n_borb and b_multa == mult_a
    assert len(bb) == 32 + b_cnt * 256
    b_g60, b_tr1, b_xy = 0, 0, 0
    b_c = [[0] * 5 for _ in range(2)]
    borb_add_b = []
    borb_ab_mult = []
    for i in range(b_cnt):
        off = 32 + i * 256
        b_id, add_b, mult_b, cs, nQ, ad3, ad2, xyc, _ = struct.unpack_from("<2H7I", bb, off)
        p_acc = read_u256(bb, off + 32)
        p_tr1 = read_u256(bb, off + 32 + 32 + 5 * 32)
        ab_m = b_multa * mult_b
        b_g60 += p_acc * ab_m
        b_tr1 += p_tr1 * ab_m
        b_xy += xyc
        for mu in range(5):
            b_c[add_b][mu] += read_u256(bb, off + 64 + mu * 32) * ab_m
        borb_add_b.append(add_b)
        borb_ab_mult.append(ab_m)
    assert b_g60 == grand60, f"pos={pos}: Tier 2 grand60 mismatch"
    assert b_tr1 == tr1_tot, f"pos={pos}: Tier 2 tr1 mismatch"
    assert b_xy == xy_tot, f"pos={pos}: Tier 2 xy mismatch"
    for ab in range(2):
        for mu in range(5):
            assert b_c[ab][mu] == M_c[ab][mu], (
                f"pos={pos}: Tier 2 c[{mu}] (add_b={ab}) = {b_c[ab][mu]} != Tier 1 {M_c[ab][mu]}")

    # Tier 3: slices_level_<pos>.d9s (chunked vectorized NumPy verification)
    sb = open(s_path, "rb").read()
    assert sb[:8] == b"D9SLCE01", f"pos={pos}: bad Tier 3 magic"
    s_pos, s_nb, s_tot, s_flags = struct.unpack_from("<2I2Q", sb, 8)
    assert s_pos == pos and s_nb == n_borb and s_tot == xy_tot and s_flags == 1
    expected_sz = 32 + s_tot * 160
    assert len(sb) == expected_sz, f"pos={pos}: Tier 3 size {len(sb)} != {expected_sz}"

    s_c = [[0] * 5 for _ in range(2)]
    try:
        import numpy as np

        off = 32
        bi = np.frombuffer(sb, dtype="<u4", count=s_tot, offset=off); off += s_tot * 4
        off += s_tot * 4  # xs, ys
        ws = np.frombuffer(sb, dtype="<u8", count=s_tot, offset=off); off += s_tot * 8
        c_arrs = []
        for _ in range(5):
            lo = np.frombuffer(sb, dtype="<u8", count=s_tot, offset=off); off += s_tot * 8
            hi = np.frombuffer(sb, dtype="<u8", count=s_tot, offset=off); off += s_tot * 8
            tp = np.frombuffer(sb, dtype="<u8", count=s_tot, offset=off); off += s_tot * 8
            c_arrs.append((lo, hi, tp))
        t_lo = np.frombuffer(sb, dtype="<u8", count=s_tot, offset=off); off += s_tot * 8
        t_hi = np.frombuffer(sb, dtype="<u8", count=s_tot, offset=off); off += s_tot * 8
        t_tp = np.frombuffer(sb, dtype="<u8", count=s_tot, offset=off); off += s_tot * 8

        ab_m_lut = np.array(borb_ab_mult, dtype=np.uint64)
        add_b_lut = np.array(borb_add_b, dtype=np.uint8)
        s_g60, s_tr1 = 0, 0
        CH = 262144
        for a0 in range(0, s_tot, CH):
            a1 = min(s_tot, a0 + CH)
            bi_c = bi[a0:a1]
            wc = ws[a0:a1].astype(object) * ab_m_lut[bi_c].astype(object)
            fc = add_b_lut[bi_c]
            m0 = (fc == 0)
            m1 = ~m0
            has0 = bool(np.any(m0))
            has1 = bool(np.any(m1))
            w0 = wc[m0] if has0 else None
            w1 = wc[m1] if has1 else None
            for mu in range(5):
                lo, hi, tp = c_arrs[mu]
                c_lo = lo[a0:a1].astype(object)
                c_hi = hi[a0:a1].astype(object)
                c_tp = tp[a0:a1].astype(object)
                if has0:
                    s0 = (
                        int(np.dot(w0, c_lo[m0]))
                        + (int(np.dot(w0, c_hi[m0])) << 64)
                        + (int(np.dot(w0, c_tp[m0])) << 128)
                    )
                    s_g60 += s0 * (60 // (mu + 1))
                    s_c[0][mu] += s0
                if has1:
                    s1 = (
                        int(np.dot(w1, c_lo[m1]))
                        + (int(np.dot(w1, c_hi[m1])) << 64)
                        + (int(np.dot(w1, c_tp[m1])) << 128)
                    )
                    s_g60 += s1 * (60 // (mu + 2))
                    s_c[1][mu] += s1
            s_tr1 += (
                int(np.dot(wc, t_lo[a0:a1].astype(object)))
                + (int(np.dot(wc, t_hi[a0:a1].astype(object))) << 64)
                + (int(np.dot(wc, t_tp[a0:a1].astype(object))) << 128)
            )
    except ImportError:
        off = 32
        bi = struct.unpack_from(f"<{s_tot}I", sb, off); off += s_tot * 4
        off += s_tot * 4
        ws = struct.unpack_from(f"<{s_tot}Q", sb, off); off += s_tot * 8
        c_cols = []
        for _ in range(5):
            lo = struct.unpack_from(f"<{s_tot}Q", sb, off); off += s_tot * 8
            hi = struct.unpack_from(f"<{s_tot}Q", sb, off); off += s_tot * 8
            tp = struct.unpack_from(f"<{s_tot}Q", sb, off); off += s_tot * 8
            c_cols.append((lo, hi, tp))
        t_lo = struct.unpack_from(f"<{s_tot}Q", sb, off); off += s_tot * 8
        t_hi = struct.unpack_from(f"<{s_tot}Q", sb, off); off += s_tot * 8
        t_tp = struct.unpack_from(f"<{s_tot}Q", sb, off); off += s_tot * 8
        s_g60, s_tr1 = 0, 0
        for idx in range(s_tot):
            bidx = bi[idx]
            w = ws[idx] * borb_ab_mult[bidx]
            add_b = borb_add_b[bidx]
            w60 = 0
            for mu in range(5):
                v = c_cols[mu][0][idx] | (c_cols[mu][1][idx] << 64) | (c_cols[mu][2][idx] << 128)
                w60 += v * (60 // (mu + 1 + add_b))
                s_c[add_b][mu] += v * w
            s_g60 += w60 * w
            tv = t_lo[idx] | (t_hi[idx] << 64) | (t_tp[idx] << 128)
            s_tr1 += tv * w

    for ab in range(2):
        for mu in range(5):
            assert s_c[ab][mu] == M_c[ab][mu], (
                f"pos={pos}: Tier 3 c[{mu}] (add_b={ab}) = {s_c[ab][mu]} != Tier 1 {M_c[ab][mu]}")
    assert s_g60 == grand60, f"pos={pos}: Tier 3 grand60 mismatch!"
    assert s_tr1 == tr1_tot, f"pos={pos}: Tier 3 tr1 mismatch!"
    return {
        "pos": pos,
        "k": k_hi,
        "orb_sz": mult_a,
        "n_borbits": n_borb,
        "xy_orbits": xy_tot,
        "exact_val": str(exact_v),
        "tr1_tot": str(tr1_tot),
        "raw_slices_bytes": len(sb),
        "verify_seconds": round(time.monotonic() - t0, 3),
    }


def compress_slices(s_path: str, zstd_level: int, keep_raw: bool) -> tuple:
    """Compress Tier 3 .d9s file with zstd (or gzip fallback) and verify integrity."""
    if shutil.which("zstd"):
        out_path = s_path + ".zst"
        tmp_path = out_path + ".tmp"
        subprocess.run(["zstd", "-q", f"-{zstd_level}", "-f", s_path, "-o", tmp_path], check=True)
        subprocess.run(["zstd", "-q", "-t", tmp_path], check=True)
        os.replace(tmp_path, out_path)
        if not keep_raw:
            os.remove(s_path)
        return out_path, "zstd"
    out_path = s_path + ".gz"
    tmp_path = out_path + ".tmp"
    with open(s_path, "rb") as fin, gzip.open(tmp_path, "wb", compresslevel=6) as fout:
        shutil.copyfileobj(fin, fout, length=1 << 20)
    os.replace(tmp_path, out_path)
    if not keep_raw:
        os.remove(s_path)
    return out_path, "gzip"


def verify_all_archive(out_dir: str) -> None:
    """Verify all 82 level manifests, SHA-256 hashes, and global D(9;4,5) sum."""
    manifests_dir = os.path.join(out_dir, "manifests")
    missing = []
    tot_cfull = 0
    tot_xy = 0
    tot_borb = 0
    sha_lines = []
    for pos in range(82):
        mp = os.path.join(manifests_dir, f"manifest_level_{pos}.json")
        if not os.path.exists(mp):
            missing.append(pos)
            continue
        m = json.load(open(mp))
        for info in m["files"].values():
            fp = os.path.join(out_dir, info["relpath"])
            assert os.path.exists(fp), f"Missing {fp}"
            actual = sha256_file(fp)
            assert actual == info["sha256"], f"SHA-256 mismatch on {fp}"
            sha_lines.append(f"{actual}  {info['relpath']}")
        tot_cfull += int(m["exact_val"])
        tot_xy += int(m["xy_orbits"])
        tot_borb += int(m["n_borbits"])

    if missing:
        tail = "..." if len(missing) > 15 else ""
        print(f"Incomplete archive: {82 - len(missing)}/82 verified; missing {len(missing)}: {missing[:15]}{tail}")
        sys.exit(1)

    assert tot_cfull == EXPECTED_CFULL_9, f"C_full mismatch: {tot_cfull} != {EXPECTED_CFULL_9}"
    d9_val = tot_cfull - (1 << 127) + 1
    assert d9_val == EXPECTED_D9_4_5, f"D(9;4,5) mismatch: {d9_val} != {EXPECTED_D9_4_5}"
    assert tot_cfull % 2520 == 704 and d9_val % 2520 == 577
    with open(os.path.join(out_dir, "SHA256SUMS.txt"), "w") as f:
        f.write("\n".join(sha_lines) + "\n")
    print(">>> ALL 82 LEVELS ARCHIVE VERIFIED BIT-EXACT! <<<")
    print(f"  C_full(9;4,5) = {tot_cfull} (mod 2520 = {tot_cfull % 2520})")
    print(f"  D(9;4,5)      = {d9_val} (mod 2520 = {d9_val % 2520})")
    print(f"  Total b-orbits = {tot_borb:,} | Total (x,y)-orbits = {tot_xy:,}")


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Resilient Tier 1/2/3 D(9;4,5) archival pipeline")
    ap.add_argument("--levels", nargs=2, type=int, default=[0, 82], metavar=("P0", "P1"))
    ap.add_argument("--cuda-src", default=os.path.join(here, "d9_band_cuda.cu"))
    ap.add_argument("--ref", default=os.path.join(here, "..", "checkpoints_d9_band"),
                    help="Reference checkpoints dir or JSON for bit-exact cross-check & ETA")
    ap.add_argument("--output-dir", default="/content/d9_archive")
    ap.add_argument("--work-dir", default="/content/d9_work")
    ap.add_argument("--rns7", action="store_true", help="Enable 7-modulus CRT-RNS INT8 Tensor Core mode")
    ap.add_argument("--rns7-min-cs", type=int, default=0, help="Min cs for RNS7 (0 on L4, 900 on A100)")
    ap.add_argument("--rns7-all", action="store_true", help="Also use RNS7 on k<=4 levels (T4/L4; implies --rns7)")
    ap.add_argument("--max-hours", type=float, default=9.5, help="Graceful wall-clock stop cap in hours")
    ap.add_argument("--zstd-level", type=int, default=3)
    ap.add_argument("--keep-raw-slices", action="store_true")
    ap.add_argument("--verify-n8", action="store_true", help="(default) Run the pre-flight n=8 gate once per session")
    ap.add_argument("--skip-verify-n8", action="store_true", help="Skip the pre-flight n=8 gate")
    ap.add_argument("--force", action="store_true", help="Recompute even if manifest exists")
    ap.add_argument("--verify-all", action="store_true", help="Verify all 82 levels in --output-dir")
    args = ap.parse_args()

    if args.verify_all:
        verify_all_archive(args.output_dir)
        return

    t_start = time.monotonic()
    max_sec = args.max_hours * 3600.0
    p0, p1 = args.levels
    ref_table = load_reference_table(args.ref)

    os.makedirs(args.output_dir, exist_ok=True)
    for sub in ("checkpoints", "tier1_marginals", "tier2_borbits", "tier3_slices", "manifests"):
        os.makedirs(os.path.join(args.output_dir, sub), exist_ok=True)
    os.makedirs(args.work_dir, exist_ok=True)

    bin_path = os.path.join(args.work_dir, "d9_band_cuda")
    ensure_binary(bin_path, args.cuda_src)

    def rns_flags():
        if args.rns7_all:
            return ["--rns7-all"]
        if args.rns7:
            return ["--rns7", "--rns7-min-cs", str(args.rns7_min_cs)]
        return []

    if not args.skip_verify_n8:
        cmd = [bin_path, "--verify-n8"] + rns_flags()
        print(f"[gate] Running {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

    obs_scale_samples = []
    default_scale = 2.45 if (args.rns7 or args.rns7_all) and args.rns7_min_cs == 0 else 1.05
    completed_now = []

    for pos in range(p0, p1):
        man_path = os.path.join(args.output_dir, "manifests", f"manifest_level_{pos}.json")
        if not args.force and os.path.exists(man_path):
            print(f"[skip] pos={pos:2d} already verified ({man_path})", flush=True)
            continue

        elapsed = time.monotonic() - t_start
        cur_scale = (sum(obs_scale_samples) / len(obs_scale_samples)) if obs_scale_samples else default_scale
        orig_sec = ref_table.get(str(pos), {}).get("seconds", 60.0)
        est_next = orig_sec * cur_scale
        if elapsed >= max_sec or (completed_now and elapsed + est_next > max_sec):
            print(
                f"\n[budget] Stopping cleanly before pos={pos} "
                f"(elapsed={elapsed/3600:.2f}h, est_next={est_next/60:.1f}m, cap={args.max_hours:.2f}h).",
                flush=True,
            )
            print(f"[resume] Next command: --levels {pos} {p1} --output-dir {args.output_dir}", flush=True)
            break

        tmp_arch = os.path.join(args.work_dir, f"tmp_arch_{pos}")
        if os.path.exists(tmp_arch):
            shutil.rmtree(tmp_arch)
        os.makedirs(tmp_arch, exist_ok=True)

        ckpt_dir = os.path.join(args.output_dir, "checkpoints")
        cmd = [
            bin_path, "--levels", str(pos), str(pos + 1),
            "--checkpoint-dir", ckpt_dir,
            "--archive-dir", tmp_arch,
            "--force",
            "--skip-verify-n8",  # the session-level gate already ran once above
        ]
        cmd += rns_flags()

        print(f"\n[run] pos={pos:2d} (est {est_next/60:.1f}m, elapsed {elapsed/3600:.2f}h/{args.max_hours:.2f}h)", flush=True)
        t_lv = time.monotonic()
        subprocess.run(cmd, check=True)
        gpu_sec = time.monotonic() - t_lv
        if orig_sec >= 10.0:
            obs_scale_samples.append(gpu_sec / orig_sec)

        info = verify_level_archives(pos, tmp_arch, ref_table)
        s_raw = os.path.join(tmp_arch, f"slices_level_{pos}.d9s")
        s_comp, codec = compress_slices(s_raw, args.zstd_level, args.keep_raw_slices)

        dst_m = os.path.join(args.output_dir, "tier1_marginals", f"marginals_level_{pos}.bin")
        dst_b = os.path.join(args.output_dir, "tier2_borbits", f"borbits_level_{pos}.bin")
        dst_s = os.path.join(args.output_dir, "tier3_slices", os.path.basename(s_comp))
        move_verified(os.path.join(tmp_arch, f"marginals_level_{pos}.bin"), dst_m)
        move_verified(os.path.join(tmp_arch, f"borbits_level_{pos}.bin"), dst_b)
        move_verified(s_comp, dst_s)
        shutil.rmtree(tmp_arch, ignore_errors=True)

        ckpt_file = os.path.join(ckpt_dir, f"level_{pos}.txt")
        manifest = {
            **info,
            "gpu_seconds": round(gpu_sec, 3),
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "slice_codec": codec,
            "compressed_slices_bytes": os.path.getsize(dst_s),
            "files": {
                "checkpoint": {
                    "relpath": f"checkpoints/level_{pos}.txt",
                    "bytes": os.path.getsize(ckpt_file),
                    "sha256": sha256_file(ckpt_file),
                },
                "tier1_marginals": {
                    "relpath": f"tier1_marginals/marginals_level_{pos}.bin",
                    "bytes": os.path.getsize(dst_m),
                    "sha256": sha256_file(dst_m),
                },
                "tier2_borbits": {
                    "relpath": f"tier2_borbits/borbits_level_{pos}.bin",
                    "bytes": os.path.getsize(dst_b),
                    "sha256": sha256_file(dst_b),
                },
                "tier3_slices": {
                    "relpath": f"tier3_slices/{os.path.basename(dst_s)}",
                    "bytes": os.path.getsize(dst_s),
                    "sha256": sha256_file(dst_s),
                },
            },
        }
        tmp_man = man_path + ".tmp"
        with open(tmp_man, "w") as f:
            json.dump(manifest, f, indent=2)
        os.replace(tmp_man, man_path)
        status_path = os.path.join(args.output_dir, "session_status.json")
        try:
            status = json.load(open(status_path)) if os.path.exists(status_path) else {"levels": {}}
        except (OSError, ValueError):
            status = {"levels": {}}
        status.setdefault("levels", {})[str(pos)] = {
            "completed_at": manifest["completed_at"],
            "gpu_seconds": manifest["gpu_seconds"],
            "compressed_slices_bytes": manifest["compressed_slices_bytes"],
        }
        tmp_status = status_path + ".tmp"
        with open(tmp_status, "w") as f:
            json.dump(status, f, indent=2, sort_keys=True)
        os.replace(tmp_status, status_path)
        completed_now.append(pos)
        ratio = info["raw_slices_bytes"] / max(1, manifest["compressed_slices_bytes"])
        print(
            f"[PASS] pos={pos:2d} | gpu={gpu_sec:.2f}s | verify={info['verify_seconds']:.2f}s | "
            f"slices={manifest['compressed_slices_bytes']/1e6:.2f}MB ({codec} {ratio:.2f}x) | manifest saved",
            flush=True,
        )

    tot_elapsed = time.monotonic() - t_start
    print(f"\n=== Session finished: {len(completed_now)} levels archived & verified in {tot_elapsed/60:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
