# Lean 4 Proof & Verification Audit for $D(9;4,5)$

**Date:** 2026-11-28  
**Audited Files:** `research/lean/BandDecomp.lean`, `research/src/d9_band_cuda.cu`, `research/src/verify_all_82.py`

## Bottom Line

`BandDecomp.lean` **does not** formally prove that our 42-digit $D(9;4,5)$ value (`186,220,689,448,921,465,775,132,551,696,879,841,798,257`) is equal to the cardinality of strict $\{4,5\}$-rank antichains in $B_9$. Lean 4's kernel also cannot execute the $8.15 \times 10^{15}$-operation computation directly. Closing the trust gap requires both (1) strengthening `BandDecomp.lean` to prove the actual reduction theorems rather than placeholders, and (2) independent computational verification outside Lean.

---

## 1. Audit of `BandDecomp.lean`

### Genuinely Proved (Zero `sorry`, Standard Axioms Only)
- **Band occupancy & strict/full relation:** `occupancy_partition`, `single_rank_always_valid`, `full_eq_strict_add_single_rank`.
- **9-part split & disjoint pairs:** `exactly_nine_strict_parts`, `exactly_one_four_occupied_part`, `disjoint_pairs_count`, `C4_formula_nat`.
- **Bitwise Zeta-SOS factorization:** `submask_and_iff`, `zeta_factorization_term`.
- **Abstract orbit-size modular congruences:** `c4_orbit_mod4`, `c3xc3_orbit_mod9`, `c2_cube_orbit_mod8`, `c4xc2_orbit_mod8`, `c3_cube_mod9_collapse`.
- **Antichain, complementation, product-poset, and rigidity lemmas:** `literal_incl_excl`, `n9_literal_symm`, `compl_involutive`, `compl_reverses_sub`, `compl_preserves_antichain`, `product_minimal_iff`, `disjoint_iff_submask_compl`, `two_set_containment_iff`, `singleton_avoids_element`, `singleton_cosingleton_rigid`.

### Weak, Incomplete, or Missing Proofs
1. **`n9_exact_band_verified` is only a hardcoded arithmetic check:** It verifies by `decide` that 11 hardcoded stratum totals sum to `C_full`, satisfy `C_full - 2^127 + 1 = D_val`, and pass Mod 2520 / Mod 630. Any error that preserves Mod 2520 would still pass if hardcoded.
2. **Section 4 header vs. proof mismatch (`m12_exact_weight_60`):** The file header claims an *"Orbit-Level m6 / m12 Symmetry Partition Theorem"*, but `m12_exact_weight_60` only proves `∀ k : Fin 6, (k.val + 1) * (60 / (k.val + 1)) = 60` — not the actual orbit-level symmetry partition theorem over $V^6$.
3. **Trivial placeholder (`double_hoist_factor`):** Only proves `c1 * l * u * c2 = u * (c1 * l * c2)`, not the full `Wx -> Qx -> Z` matrix-hoisting identity.
4. **Unproved core reduction of `d9_band_cuda.cu`:**
   - The $B_4 \times B_5$ bipartite compatibility trace formula itself.
   - The exact `c[0..4]` tie-break polynomial trace expansion for `G0, H1, H2`.
   - The FP64 bit-exactness bound ($A_{ab} \cdot \operatorname{row\_max}(\text{In}) < 2^{52} \implies$ exact IEEE-754 binary64 integer arithmetic).
   - The fixed-point counts underlying the Mod-2520 residues (`704 / 703 / 577`), which come from C++ scripts `trial5_moduli.cpp` and `trial8_mod8_and_s5.cpp`.

---

## 2. Audit of `d9_band_cuda.cu`

- **FP64 exactness guard (`k_check_fp64_safe`):** Sound for both Kronecker and Direct GEMM (`use_direct_gemm`). Since all entries of `L_sub`, `U_sub`, and `In_f` are non-negative integers and `T_max` / `Out_max` are verified $< 2^{52} < 2^{53}$, every partial sum in any FMA/reduction order is an exact integer in IEEE-754 binary64 with zero rounding.
- **No `u64` overflow in `k_build_Z_all`:** $|V| \le 6{,}212$ and $L_x, U_y \le 1{,}450$, so every entry of `Z0, Z1, Z2` is bounded by $6{,}212^2 \cdot 1{,}450^2 \approx 8.1 \times 10^{13} \ll 2^{64}$.
- **Exact 192-bit trace accumulation:** Every term in `k_trace_c0`, `k_trace_g0h12`, and `k_trace_qpairs` stays well below $2^{135} \ll 2^{192}$, and `grand60 % 10 == 0` passed on all 82 levels.
- **Remaining computational trust gap:**
  - All 82 levels were computed by one algorithmic family (`m12` + $B_4 \times B_5$), with only 3 of 82 levels (`pos = 0, 71, 77`) cross-checked between M1 and A100.
  - Mod 2520 rules out $2519/2520$ ($99.96\%$) of random errors, but not a bug preserving Mod 2520 or affecting an un-cross-checked level.

---

## 3. Recommended Roadmap to Close the Gap

1. **Lean 4 upgrades (`BandDecomp.lean`):**
   - Formalize the actual `m12` orbit-level symmetry partition theorem (`6/k` weighting over $V^6$).
   - Formalize the `c[0..4]` trace-moment polynomial identity for `G0, H1, H2`.
   - Formalize the $B_4 \times B_5$ bipartite compatibility trace reduction.
   - Formalize the non-negative integer matrix-multiply `< 2^52` exactness lemma.
   - Kernel-check locally via `~/.elan/bin/lean +leanprover/lean4:v4.37.0-rc1 research/lean/BandDecomp.lean`.
2. **Independent computational certification (outside Lean):**
   - **Stronger modular checksums:** Use Sylow-2 / Sylow-3 subgroups of $S_9$ ($|S_9| = 2^7 \cdot 3^4 \cdot 5 \cdot 7$) to compute independent Mod-16 and/or Mod-27 congruences, lifting Mod 2,520 to Mod 5,040 / 15,120 / 30,240.
   - **Independent spot-checks:** Recompute selected heavy `k = 4, 5, 6` levels on CPU using a different ordering (e.g., `m6` without duality folding) and verify bit-exact match with the GPU checkpoints.
