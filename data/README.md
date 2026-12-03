# Archived data

One directory per orbit level, `level_00/` … `level_81/`, holding the files the
solver wrote during the archival re-run (NVIDIA L4, 30 November 2026, 9.52
GPU-hours in total).

| file | tier | content |
|---|---|---|
| `manifest.json` | — | `pos`, `k`, `orb_sz`, `n_borbits`, `xy_orbits`, `exact_val`, `tr1_tot`, sizes, and the SHA-256 of every file the solver wrote |
| `marginals.bin` | 1 | 448-byte level marginals: exact value, `grand60`, the ten weighted moment totals, the `Tr(G0)` checksum |
| `borbits.bin` | 2 | `32 + 256 · n_borbits` bytes: one record per b-orbit (representative, weights, `pair_acc`, five moment subtotals, `Tr(G0)` subtotal) |
| `slices.d9s.zst` | 3 | zstd stream of the columnar per-slice records (masks, weight, `c_0..c_4`, `Tr(G0)`) |
| `checkpoint.txt` | — | the solver checkpoint line for the level |

Tier 3 is present for levels **63, 64, 65, 68, 69, 70, 71, 72, 73, 74, 75, 76,
77, 78, 79, 80, 81** — the 17 levels checked exhaustively in the paper
(1,630,658 slices). For the other 65 levels only Tiers 1 and 2 are shipped; the
`tier3_slices` entry in those manifests refers to a file that is not part of
this repository.

## Integrity

`SHA256SUMS.txt` lists the SHA-256 of every file in this directory tree.
`code/verify_data.py` checks the files against it and against the hashes in each
manifest. The manifest hashes are the ones the solver wrote at archival time;
the files here are byte-identical extractions from the published bundles.

## Size

| component | bytes |
|---|---|
| Tier 1 | 36,736 |
| Tier 2 | 23,596,608 |
| manifests | 94,052 |
| checkpoints | 11,053 |
| Tier 3 (17 levels) | 102,380,483 |
| **total** | **126,118,932** (≈126 MB) |

The full Tier 3 archive is 5.41 GB (82 per-level bundles); the difference
(≈5.3 GB) is the slice data for levels 0–62, 66 and 67, hosted on Google Drive
as the shared folder `bundles`:
<https://drive.google.com/drive/folders/1gUiRfdP4japm2iHHCblKqoSbrdZCzEJh>.
`code/merge_archive.py` merges the bundles into this tree and verifies every
file against its manifest.

## Format

[docs/ARCHIVE_FORMAT.md](../docs/ARCHIVE_FORMAT.md) gives the byte layout of all
three tiers and the four conventions (`mult_a` weighting, `pair_acc`, the stored
`y` mask, the duality action) needed to re-aggregate them.
