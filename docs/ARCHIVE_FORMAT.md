# Archive format

All integers are little-endian unsigned. `u256` is four `u64` limbs, least
significant first. Files are named as in [data/README.md](../data/README.md).

## Tier 1 — `marginals.bin` (448 bytes, fixed)

| bytes | field |
|---|---|
| 0–7 | ASCII magic `D9MARG01` |
| 8–31 | `u32 pos`, `u32 k_hi`, `u32 mult_a`, `u32 n_borbits`, `u64 xy_orbits` |
| 32–95 | `u256 exact_val`, `u256 grand60` |
| 96–415 | `u256 lvl_c_tot[2][5]`, indexed by `add_b ∈ {0,1}` and `μ ∈ 0..4` |
| 416–447 | `u256 lvl_tr1_tot`, the weighted `Tr(G0)` checksum |

The moment totals are fully weighted: they equal
`mult_a · Σ_b mult_b · c_sum_μ` and `mult_a · Σ_b mult_b · tr1_sum`.

## Tier 2 — `borbits.bin` (32 + 256 · n_borbits bytes)

Header (32 B): magic `D9BORB01`, `u32 pos`, `u32 n_borbits`, `u32 rep_a`,
`u32 mult_a`, `u64 reserved`.

Records (256 B each): `u16 b`, `u16 add_b`, `u32 mult_b`, `u32 c_s`, `u32 n_Q`,
`u32 ad3`, `u32 ad2`, `u32 xy_count`, `u32 reserved`, `u256 pair_acc`,
`u256 c_sum[5]`, `u256 tr1_sum`.

`pair_acc` is the b-orbit's contribution to `grand60`, not to the level value:
`mult_a · Σ_b mult_b · pair_acc = grand60`.

## Tier 3 — `slices.d9s.zst` (zstd of the raw SoA stream)

Header (32 B): magic `D9SLCE01`, `u32 pos`, `u32 n_borbits`, `u64 total_xy`,
`u64 flags` (`flags & 1` means the `Tr(G0)` columns are present).

Payload, all arrays of length `N = total_xy`: `u32 bi[]`, `u16 x[]`, `u16 y[]`,
`u64 w[]`; for `μ = 0..4`, three `u64` limbs `c_lo[]`, `c_hi[]`, `c_tp[]`
(the 192-bit moment); then, if `flags & 1`, `u64 tr1_lo[]`, `tr1_hi[]`,
`tr1_tp[]`.

Slices are grouped by b-orbit in increasing `bi`; `w` is the orbit weight
including the boundary multiplicities.

## Manifest — `manifest.json`

`pos`, `k`, `orb_sz`, `n_borbits`, `xy_orbits`, `exact_val` (decimal string),
`tr1_tot`, `raw_slices_bytes`, `compressed_slices_bytes`, `slice_codec`,
timestamps, and `files`: for each written file its `relpath`, `bytes` and
`sha256`.

## Conventions needed to re-aggregate

1. **`mult_a`** is the size of the level's orbit and multiplies every level
   total; the Tier 1 totals already include it.
2. **`pair_acc`** contributes to `grand60`, not to `exact_val` (see above).
3. **`y`** is stored as the set of *false* 1-sets of the bottom fibre, i.e. the
   complement of the true 1-set mask. A reader that uses it unchanged will
   mismatch on every slice; complementing it is the convention under which the
   independent recomputation succeeds.
4. **The duality** acts on the boundary pair by `(x, y) ↦ (c(y), c(x))`, where
   `c` maps a 1-set of the five-point factor to its complementary 4-set.

`code/archive_check/reader.py` implements exactly these checks: Tier 3 → Tier 2
(per b-orbit weighted moment sums), Tier 2 → Tier 1 (`mult_a` factor), the Tier 1
identity `grand60 = 10 · exact_val`, and the `pair_acc` identity.
