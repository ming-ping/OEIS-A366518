# Verification guide

All commands run from the repository root and assume `make tools` has been run
and that `python3` has `numpy` and `zstandard`.

## Claims, commands, expected results

| Paper claim | Command | Expected | Time |
|---|---|---|---|
| data files match the solver's hashes | `python3 code/verify_data.py` | `files checked: 345 problems: 0` | 5 s |
| Burnside sum ≡ 0 (mod 725,760); orbit counts | `python3 code/burnside/assemble9.py` | `sum mod |G| = 0   (INTEGRAL)`, `R_full = 256821581406617174341070177624487030`, `R_strict = 256587149661083125418339062069071350` | 1 s |
| archive re-aggregation (Tier 2 → Tier 1, all 82 levels; Tier 3 → Tier 2 for 17 levels) | `python3 code/archive_check/run_all.py` | `levels 82 all checks pass: True`; `levels with Tier 3: 17  T3->T2 all pass: True`; `slices 86060528 b-orbits 92164` | 1 min |
| three A366518 anchors, residues 5/7/81, band triangle, slices 81–79 | `python3 code/demo/demo.py` | `a(1)=18`, `a(2)=6212`, `a(3)=1814624809158`; three `MATCH`; `mismatches=0` | 10 s |
| residues 704/703/577 mod 2520 | `python3 -c "n=186390830632381935006864239000595725903984; print(n%2520,(n-1)%2520,(n-2**127+1)%2520)"` | `704 703 577` | — |
| slice-by-slice recomputation, levels 78–81 | `make slices` | four `mismatches=0` lines | 5 s |
| independent level values 78–81 | `cd code/strata && python3 levels_tail.py` | four `MATCH` lines | 10 s |
| lower bound 3.4605 × 10^40 | `python3 code/smallX/summarize.py` | `sum S_1..S_8 = 17302614379549456123472539205360157145068`, bound `3.4605e+40` | 1 s |
| band P-coefficient identity | `python3 code/interval/band_pcoeff.py` | tuples containing `18`, `6212`, `3702013`, `1814624809158` | 10 s |
| u64 fallback bound 2.885 × 10^16 | `code/strata/run_u64bound.sh` | `28850448302080000 …` | 4 min, 10 cores |
| symmetry weights (all levels) | `python3 code/archive_check/weights.py` | `(i) … True`, `(ii) … True`, no failures | 2 s |
| b-orbit representatives (all 82 levels) | `python3 code/archive_check/borbits_check.py` | `all 82 levels: … True` | 2–5 min |
| (x,y)-orbit bookkeeping, levels with Tier 3 | `python3 code/archive_check/xy_all.py` | every line `True` | 5–15 min |
| Sylow residue mod 81 | `python3 code/burnside/sylow.py 3 4` | `C_full(9;4,5) mod 81 = 56` | 3 s |
| Sylow residue mod 128 | `python3 code/burnside/sylow.py 2 7` | `mod 128 = 112` | 25 min |
| u64 fallback is exact (paper Prop. 3.3) | see `code/strata/u64bound.c` header | bound below `2^64/639` | — |

The Lean file `code/lean/BandDecomp.lean` is self-contained (no Mathlib); check
it with a Lean 4 toolchain, e.g. `lean code/lean/BandDecomp.lean`. It covers the
occupancy partition, the zeta-factorization identities, the orbit-size
congruences, the eleven-stratum sum and the modulo-2520 gate — not the trace
reduction or the FP64 guard.

## What needs the complete archive

The public data ships Tier 1 and Tier 2 for all 82 levels, and Tier 3 for the
17 levels the paper checks exhaustively (63–65, 68–81). Three statements in the
paper therefore cannot be re-run to the full extent from this repository alone:

1. the Tier 3 → Tier 2 part of the re-aggregation for levels 0–62, 66, 67;
2. the 7,498-slice sample across all 82 levels
   (`code/archive_check/sample.py` runs on the levels that have Tier 3);
3. the all-slice symmetry audit (`code/archive_check/xy_all.py` likewise).

They need the complete Tier 3 archive, hosted on Google Drive as the shared
folder `bundles`:
<https://drive.google.com/drive/folders/1gUiRfdP4japm2iHHCblKqoSbrdZCzEJh>
(82 per-level bundles, 5.41 GB). Download the folder and run
`python3 code/merge_archive.py --src bundles --missing-only`; everything else in
the table is complete.

## What is not reproducible here at all

The GPU computation itself. `code/solver/d9_band_cuda.cu` is the solver that
produced the archive; re-running it needs a CUDA GPU and about 9.5 GPU-hours on
an L4. The paper's timings (Tables 3–4) were measured on NVIDIA L4 and A100
hardware.
