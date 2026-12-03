"""Access to one archived level in the public data layout.

Each level is a directory data/level_XX/ holding the files the solver wrote:
  manifest.json        per-level manifest (pos, k, orb_sz, exact value, hashes)
  marginals.bin        Tier 1 (448 B)
  borbits.bin          Tier 2 (32 + 256 * n_borbits bytes)
  checkpoint.txt       the solver checkpoint line for the level
  slices.d9s.zst       Tier 3 (zstd), present only for levels checked slice by slice

members(pos) returns the same byte strings the bundled (.tgz) archive carried, so
the readers below are unchanged apart from where they get their input.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("D9_DATA") or os.path.normpath(os.path.join(HERE, "..", "..", "data"))
FILES = {
    "manifest": "manifest.json",
    "marginals": "marginals.bin",
    "borbits": "borbits.bin",
    "checkpoint": "checkpoint.txt",
    "slices": "slices.d9s.zst",
}


def level_dir(pos):
    return os.path.join(DATA, "level_%02d" % pos)


def members(pos):
    out = {}
    for key, name in FILES.items():
        path = os.path.join(level_dir(pos), name)
        if os.path.exists(path):
            with open(path, "rb") as fh:
                out[key] = fh.read()
    return out


def has_slices(pos):
    return os.path.exists(os.path.join(level_dir(pos), FILES["slices"]))


def levels():
    return [pos for pos in range(82) if os.path.isdir(level_dir(pos))]


def levels_with_slices():
    return [pos for pos in levels() if has_slices(pos)]
