"""Merge the per-level archive bundles into a data/ tree.

The repository ships Tier 1 and Tier 2 for all 82 levels, and Tier 3 for the 17
levels checked exhaustively in the paper.  The complete archive (82 bundles,
5.41 GB) is hosted on Google Drive:

    https://drive.google.com/drive/folders/1gUiRfdP4japm2iHHCblKqoSbrdZCzEJh

Download it with `gdown --folder <link>`, which creates bundles/ in the current
directory, and run

    python3 code/merge_archive.py --src bundles
    python3 code/merge_archive.py --src bundles --missing-only
    python3 code/merge_archive.py --src bundles --levels 0,66,67
    python3 code/merge_archive.py --src bundles --verify-only

If --src points at the parent of bundles/, the script descends into it.

Each bundle is extracted to data/level_XX/ as manifest.json, marginals.bin,
borbits.bin, checkpoint.txt and slices.d9s.zst.  Every file is hashed while it
is written and compared with the SHA-256 recorded in the level's manifest; a
mismatch aborts.  With --update-sums the data/SHA256SUMS.txt is regenerated.
"""
import argparse, glob, hashlib, json, os, sys, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NAMES = {
    "manifest": "manifest.json",
    "tier1_marginals": "marginals.bin",
    "tier2_borbits": "borbits.bin",
    "tier3_slices": "slices.d9s.zst",
    "checkpoint": "checkpoint.txt",
}


def has_bundles(d):
    return bool(glob.glob(os.path.join(d, "level_*.tgz")))


def resolve_src(src):
    """Accept the folder with the bundles, or its parent (gdown layout)."""
    if has_bundles(src):
        return src
    sub = os.path.join(src, "bundles")
    if has_bundles(sub):
        return sub
    return src


def member_name(base):
    if base.startswith("manifest_level_"):
        return "manifest"
    if base.startswith("marginals_level_"):
        return "tier1_marginals"
    if base.startswith("borbits_level_"):
        return "tier2_borbits"
    if base.endswith(".d9s.zst"):
        return "tier3_slices"
    if base.startswith("level_") and base.endswith(".txt"):
        return "checkpoint"
    return None


def extract(tf, pos, dst, verify_only):
    members = {}
    for m in tf.getmembers():
        if not m.isfile():
            continue
        key = member_name(os.path.basename(m.name))
        if key:
            members[key] = m
    if "manifest" not in members:
        raise SystemExit("level %d: no manifest in bundle" % pos)
    man = json.load(tf.extractfile(members["manifest"]))
    if man["pos"] != pos:
        raise SystemExit("level %d: manifest says pos=%s" % (pos, man["pos"]))
    out = os.path.join(dst, "level_%02d" % pos)
    if not verify_only:
        os.makedirs(out, exist_ok=True)
    for key, member in sorted(members.items()):
        if key == "manifest":
            data = tf.extractfile(member).read()
            if not verify_only:
                open(os.path.join(out, NAMES[key]), "wb").write(data)
            continue
        entry = man["files"].get(key)
        if entry is None:
            raise SystemExit("level %d: manifest has no entry for %s" % (pos, key))
        tmp = None
        h = hashlib.sha256()
        inp = tf.extractfile(member)
        fh = None
        if not verify_only:
            tmp = os.path.join(out, NAMES[key] + ".tmp")
            fh = open(tmp, "wb")
        while True:
            chunk = inp.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            if fh is not None:
                fh.write(chunk)
        if fh is not None:
            fh.close()
        if h.hexdigest() != entry["sha256"]:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
            raise SystemExit("level %d: %s hash mismatch" % (pos, key))
        if tmp:
            os.replace(tmp, os.path.join(out, NAMES[key]))
    return man


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.path.join(ROOT, "bundles"),
                    help="folder holding level_XX.tgz (default: ./bundles)")
    ap.add_argument("--dst", default=os.path.join(ROOT, "data"))
    ap.add_argument("--levels", default="", help="comma-separated level numbers (default: all)")
    ap.add_argument("--missing-only", action="store_true", help="skip levels whose Tier 3 is already present")
    ap.add_argument("--verify-only", action="store_true", help="check bundles without writing")
    ap.add_argument("--update-sums", action="store_true", help="regenerate data/SHA256SUMS.txt afterwards")
    args = ap.parse_args()

    levels = [int(x) for x in args.levels.split(",")] if args.levels else list(range(82))
    if args.missing_only:
        levels = [p for p in levels if not os.path.exists(os.path.join(args.dst, "level_%02d" % p, "slices.d9s.zst"))]
    args.src = resolve_src(args.src)
    if not os.path.isdir(args.src) or not has_bundles(args.src):
        raise SystemExit("no level_XX.tgz bundles in %s (download them from %s)" %
                         (args.src, "https://drive.google.com/drive/folders/1gUiRfdP4japm2iHHCblKqoSbrdZCzEJh"))
    written = 0
    total = 0
    for pos in levels:
        path = os.path.join(args.src, "level_%02d.tgz" % pos)
        if not os.path.exists(path):
            print("level %02d: bundle missing, skipped" % pos)
            continue
        with tarfile.open(path) as tf:
            man = extract(tf, pos, args.dst, args.verify_only)
        written += 1
        total += os.path.getsize(path)
        print("level %02d: ok (k=%d, %d slices, %s)" % (pos, man["k"], man["xy_orbits"], "verified" if args.verify_only else "merged"), flush=True)
    print("%d levels, %.2f GB %s" % (written, total / 1e9, "verified" if args.verify_only else "merged into " + args.dst))
    if args.update_sums and not args.verify_only:
        sums = []
        for pos in range(82):
            d = os.path.join(args.dst, "level_%02d" % pos)
            if not os.path.isdir(d):
                continue
            for name in sorted(os.listdir(d)):
                p = os.path.join(d, name)
                h = hashlib.sha256(open(p, "rb").read()).hexdigest()
                sums.append((h, os.path.relpath(p, ROOT)))
        sums.sort(key=lambda t: t[1])
        with open(os.path.join(args.dst, "SHA256SUMS.txt"), "w") as fh:
            for h, p in sums:
                fh.write("%s  %s\n" % (h, p))
        print("rewrote", os.path.join(args.dst, "SHA256SUMS.txt"))


if __name__ == "__main__":
    main()
