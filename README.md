# The fourth term of OEIS A366518

**a(4) = 186,390,830,632,381,935,006,864,239,000,595,725,903,984**

This is the number of antichains of the 9-dimensional Boolean lattice supported on
ranks 4 and 5, equivalently the number of independent sets of the middle-layers
graph $B_9(4,5)$. The strict band, which requires both ranks, is

**D(9;4,5) = 186,220,689,448,921,465,775,132,551,696,879,841,798,257**,

or 65.024% of the ninth Dedekind number.

The repository contains the paper, the solver that produced the term, the
verification programs, and the archived per-level data. Everything here is meant
to let a reader check the paper's claims without a GPU.

## Layout

```
paper/   main.tex, main.pdf      the manuscript
data/    level_00 … level_81/    per-level archive (see data/README.md)
code/    solver/                 CUDA solver and archival pipeline
         burnside/               Burnside sum over S9 x Z2, Sylow residues
         strata/                 independent recomputation of level values
         archive_check/          independent archive reader and slice checker
         smallX/                 shadow enumeration and the lower bound
         interval/               band P-coefficient identity
         demo/                   one-command demo of the checks
         lean/                   BandDecomp.lean and its audit
         verify_data.py          hash check of the data files
         merge_archive.py        merge the externally hosted full archive
docs/    ARCHIVE_FORMAT.md, VERIFICATION.md
Makefile
```

## Quick start

Dependencies: `python3` (3.10 or later) with `numpy` and `zstandard`, and a C
compiler. A GPU is needed only to reproduce the original computation.

```sh
make tools                       # build the C helpers
python3 code/verify_data.py      # every data file against SHA-256  (~5 s)
python3 code/burnside/assemble9.py   # Burnside sum mod 725,760 and orbit counts  (~1 s)
python3 code/archive_check/run_all.py  # 82 levels, all tiers present  (~1 min)
python3 code/demo/demo.py        # anchors, residues, slices 81-79  (~10 s)
```

Expected output of `run_all.py` ends with

```
levels 82 all checks pass: True
levels with Tier 3: 17  T3->T2 all pass: True
slices 86060528 b-orbits 92164
```

and `assemble9.py` prints `sum mod |G| = 0   (INTEGRAL)` together with
`R_full`, `R_single` and `R_strict`. The demo reproduces the three A366518
anchors, the residues modulo 5, 7 and 81, the two-rank band triangle, and a
slice-by-slice check of levels 81, 80 and 79.

## Data

| component | levels | files | size |
|---|---|---|---|
| Tier 1 marginals (`marginals.bin`) | 82 | 82 | 37 KB |
| Tier 2 b-orbit tables (`borbits.bin`) | 82 | 82 | 23.6 MB |
| manifests and checkpoints | 82 | 164 | 105 KB |
| Tier 3 slices (`slices.d9s.zst`) | 63–65, 68–81 | 17 | 102 MB |
| **total** | | **345** | **126 MB** |

The 17 levels with Tier 3 are exactly the levels the paper checks exhaustively:
**1,630,658 slices**. The remaining 65 levels (0–62, 66, 67) are represented by
Tier 1 and Tier 2 only; their slices (≈5.3 GB of the full 5.41 GB archive) are
not stored here because of GitHub's file-size limits. The paper's claims that
need those slices — the 7,498-slice cross-level sample and the all-level
symmetry audit — are reproducible from the complete archive, which is hosted on
Google Drive as the shared folder `bundles`:

> **Full archive:** <https://drive.google.com/drive/folders/1gUiRfdP4japm2iHHCblKqoSbrdZCzEJh>\
> Folder ID `1gUiRfdP4japm2iHHCblKqoSbrdZCzEJh` · 82 files `level_00.tgz` … `level_81.tgz` · 5.41 GB

```sh
gdown --folder https://drive.google.com/drive/folders/1gUiRfdP4japm2iHHCblKqoSbrdZCzEJh
python3 code/merge_archive.py --src bundles --missing-only
```

`gdown` (or the browser, where files above 100 MB show a virus-scan warning and
need *Download anyway*) fetches the folder as `bundles/`. The merge extracts it
into `data/` and verifies every file against the SHA-256 in its manifest; each
bundle is one level exactly as the archival pipeline wrote it (manifest, Tier 1,
Tier 2 and Tier 3).

The archive format and the four conventions needed to re-aggregate it are
documented in [docs/ARCHIVE_FORMAT.md](docs/ARCHIVE_FORMAT.md). Every level's
`manifest.json` records the SHA-256 of each file the solver wrote;
`code/verify_data.py` checks every file that is present.

## What can be verified here

[docs/VERIFICATION.md](docs/VERIFICATION.md) maps each claim of the paper to a
command, the expected output, and the runtime. In summary:

- the three counts, the residues 704/703/577 mod 2520, the shares of D(9);
- the full Burnside sum mod 725,760 and the orbit counts R_full, R_strict;
- the p-subgroup residues 56/112/4/4 mod 81/128/5/7 (the last takes ~25 minutes);
- the independent re-aggregation of all 82 levels (Tier 2 → Tier 1) and the
  Tier 3 → Tier 2 check for the 17 levels included;
- the slice-by-slice recomputation of 1,630,658 slices;
- the independent recomputation of levels 72–81 by restricted counts;
- the lower bound 3.4605 × 10^40 from the shadow enumerations;
- the band P-coefficient identity at n = 5, 6, 7;
- the u64 fallback bound 2.885 × 10^16 < 2^64/639.

## Reproducing the computation

`code/solver/d9_band_cuda.cu` is the CUDA solver and
`code/solver/d9_archive_pipeline.py` is the archival pipeline that produced
`data/`. The published run took 9.52 GPU-hours on one NVIDIA L4 (and 38.25
Colab compute units for the original production run). Reproduction requires a
CUDA GPU; see the header comments of the two files.

## Status and limitations

The result is computational, not formally verified. The reduction, the
minimum-level partition, the five moment coefficients and the solver are not
formalized; the Lean file checks the combinatorial bookkeeping and modular
arithmetic only. The moment arithmetic of the unsampled slices in levels 0–62,
66 and 67 is checked by sampling, not recomputed, and no independent algorithm
has produced the full value (see the paper, Section 6).

## License and citation

Code is released under the MIT license; the data and the paper are released
under CC BY 4.0. See [LICENSE.md](LICENSE.md) and [CITATION.cff](CITATION.cff).
