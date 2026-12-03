"""Verify the data files against data/SHA256SUMS.txt and against the SHA-256
hashes recorded in each level's manifest.

Usage: python3 code/verify_data.py [ROOT]
Exit status 0 if every present file matches.
"""
import sys, os, json, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.normpath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    bad = 0
    n = 0
    sums = os.path.join(DATA, "SHA256SUMS.txt")
    for line in open(sums):
        digest, rel = line.strip().split("  ", 1)
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            print("missing", rel); bad += 1; continue
        if sha(path) != digest:
            print("hash mismatch", rel); bad += 1
        n += 1
    # manifest hashes for the files that are present
    for pos in range(82):
        d = os.path.join(DATA, "level_%02d" % pos)
        mp = os.path.join(d, "manifest.json")
        if not os.path.exists(mp):
            print("missing level", pos); bad += 1; continue
        man = json.load(open(mp))
        for key, entry in man["files"].items():
            rel = os.path.basename(entry["relpath"])
            name = {"marginals": "marginals.bin", "borbits": "borbits.bin",
                    "slices": "slices.d9s.zst", "checkpoint": "checkpoint.txt",
                    "manifest": "manifest.json"}.get(key)
            if key == "tier1_marginals": name = "marginals.bin"
            if key == "tier2_borbits": name = "borbits.bin"
            if key == "tier3_slices": name = "slices.d9s.zst"
            p = os.path.join(d, name)
            if not os.path.exists(p):
                continue
            if sha(p) != entry["sha256"]:
                print("manifest mismatch", pos, name); bad += 1
    print("files checked:", n, "problems:", bad)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
