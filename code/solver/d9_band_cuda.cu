// d9_band_cuda.cu — High-Throughput Bit-Exact CUDA Solver for Two-Rank Dedekind Bands
// Target: Exact 42-digit D(9;4,5) and C(9;4,5) on NVIDIA H100 / A100 / L4 / T4 GPUs.
//
// Architecture:
//   - Zero external data files: builds J_{m, k} orbits, PairGeom, and (x,y) stabilizers on CPU
//     using multi-threaded producer threads overlapped with GPU execution.
//   - GPU-resident Z0, Z1, Z2 construction via double-hoisted Wx -> Qx (computed once per x,
//     contracted across all active y's in parallel with zero atomics and exact u64 arithmetic).
//   - Tight, mathematically rigorous O(1)-vector FP64 bit-exactness guard (A_ab * row_max_in < 2^52)
//     with automatic exact u64 GPU fallback if ever exceeded.
//   - Adaptive Hybrid Kronecker Apply (G0, H1, H2 concatenated into [cs x (cs + 2*nQ)]):
//       * Shared-memory bit-shift Zeta-SOS CUDA kernels (exact u64) when use_sos_L / use_sos_U
//       * Stacked FP64 Tensor Core cublasDgemm (Step 1) + cublasDgemmStridedBatched (Step 2)
//       * Fused small-r CUDA kernel for Step 1 when rows_of_be[ib].size() <= 4
//   - Exact 192-bit GPU trace accumulation for all 5 tie-break polynomial moments c[0..4],
//     combined into exact 256-bit u256 per orbit level.
//   - Per-level atomic checkpointing (--checkpoint-dir), a pre-flight n=8 gate that runs
//     automatically for --levels runs (opt out with --skip-verify-n8), and --levels p0 p1.

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using u8   = uint8_t;
using i8   = int8_t;
using u16  = uint16_t;
using i32  = int32_t;
using u32  = uint32_t;
using u64  = uint64_t;
using u128 = unsigned __int128;

#define CUDA_CK(call) do {                                                                 \
    cudaError_t _e = (call);                                                               \
    if (_e != cudaSuccess) {                                                               \
        fprintf(stderr, "CUDA error %s (%d) at %s:%d\n",                                   \
                cudaGetErrorString(_e), (int)_e, __FILE__, __LINE__);                      \
        exit(2);                                                                           \
    }                                                                                      \
} while (0)

#define CUBLAS_CK(call) do {                                                               \
    cublasStatus_t _s = (call);                                                            \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                                     \
        fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)_s, __FILE__, __LINE__);        \
        exit(3);                                                                           \
    }                                                                                      \
} while (0)

// ============================================================================
// Exact 256-bit unsigned integer (host)
// ============================================================================
struct u256 {
    u64 w[4] = {0, 0, 0, 0};
    u256(u64 v = 0) { w[0] = v; }
    static u256 from_u192(u64 lo, u64 hi, u64 tp) {
        u256 r; r.w[0] = lo; r.w[1] = hi; r.w[2] = tp; r.w[3] = 0; return r;
    }
    u256 operator+(const u256& o) const {
        u256 r; u128 c = 0;
        for (int i = 0; i < 4; ++i) {
            u128 s = (u128)w[i] + o.w[i] + c;
            r.w[i] = (u64)s;
            c = s >> 64;
        }
        return r;
    }
    u256& operator+=(const u256& o) { *this = *this + o; return *this; }
    u256 operator*(u64 m) const {
        u256 r; u128 c = 0;
        for (int i = 0; i < 4; ++i) {
            u128 p = (u128)w[i] * m + c;
            r.w[i] = (u64)p;
            c = p >> 64;
        }
        return r;
    }
    u64 divmod(u64 d) {
        u128 rem = 0;
        for (int i = 3; i >= 0; --i) {
            u128 v = (rem << 64) | w[i];
            w[i] = (u64)(v / d);
            rem = v % d;
        }
        return (u64)rem;
    }
    std::string str() const {
        u256 cur = *this;
        if ((cur.w[0] | cur.w[1] | cur.w[2] | cur.w[3]) == 0) return "0";
        std::string s;
        while (cur.w[0] | cur.w[1] | cur.w[2] | cur.w[3]) s.push_back('0' + (int)cur.divmod(10));
        std::reverse(s.begin(), s.end());
        return s;
    }
};

static double now_sec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static std::vector<u32> layer_sets(int m, int k) {
    std::vector<u32> res;
    if (k < 0 || k > m) return res;
    for (u32 mask = 0; mask < (1u << m); ++mask)
        if (std::popcount(mask) == k) res.push_back(mask);
    return res;
}

// ============================================================================
// Device 192-bit exact arithmetic helpers
// ============================================================================
__device__ __forceinline__ void add192(u64& lo, u64& hi, u64& tp, u64 l, u64 h, u64 t) {
    u64 nlo = lo + l;
    u64 c0  = (nlo < lo) ? 1ULL : 0ULL;
    u64 h1  = hi + h;
    u64 c1  = (h1 < hi) ? 1ULL : 0ULL;
    u64 h2  = h1 + c0;
    u64 c2  = (h2 < h1) ? 1ULL : 0ULL;
    lo = nlo;
    hi = h2;
    tp += t + c1 + c2;
}

__device__ __forceinline__ void addmul192(u64& lo, u64& hi, u64& tp, u64 a, u64 b) {
    add192(lo, hi, tp, a * b, __umul64hi(a, b), 0ULL);
}

__device__ __forceinline__ void atomicAdd192(u64* dst, u64 lo, u64 hi, u64 tp) {
    unsigned long long old_lo = atomicAdd((unsigned long long*)&dst[0], (unsigned long long)lo);
    u64 c0 = ((u64)old_lo + lo < (u64)old_lo) ? 1ULL : 0ULL;
    u64 h_add = hi + c0;
    u64 c_ov = (h_add < hi) ? 1ULL : 0ULL;
    unsigned long long old_hi = atomicAdd((unsigned long long*)&dst[1], (unsigned long long)h_add);
    u64 c1 = ((u64)old_hi + h_add < (u64)old_hi) ? 1ULL : 0ULL;
    u64 t_add = tp + c_ov + c1;
    if (t_add) atomicAdd((unsigned long long*)&dst[2], (unsigned long long)t_add);
}

// ============================================================================
// CUDA Kernels
// ============================================================================

// Build Lt_sub (ad3_t x ad3_t) and L_sub (ad3 x ad3) + L_sub_f (double) for a given x
__global__ void k_build_L_subs(const u32* __restrict__ Lx,
                               const u16* __restrict__ t_al_vals, int ad3_t,
                               const u16* __restrict__ al_vals, int ad3,
                               u32* __restrict__ Lt_sub,
                               u32* __restrict__ L_sub,
                               double* __restrict__ L_sub_f) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nt = ad3_t * ad3_t;
    if (tid < nt) {
        int i = tid / ad3_t, j = tid % ad3_t;
        Lt_sub[tid] = Lx[t_al_vals[i] & t_al_vals[j]];
    }
    int ns = ad3 * ad3;
    if (tid < ns) {
        int i = tid / ad3, j = tid % ad3;
        u32 v = Lx[al_vals[i] & al_vals[j]];
        L_sub[tid] = v;
        L_sub_f[tid] = (double)v;
    }
}

// Build U_sub (ny_chunk x ad2 x ad2) + U_sub_f (double) for active y chunk
__global__ void k_build_U_subs(const u32* __restrict__ U_tab, int NL,
                               const int* __restrict__ ys, int ny_chunk,
                               const u16* __restrict__ be_vals, int ad2,
                               u32* __restrict__ U_sub,
                               double* __restrict__ U_sub_f) {
    int iy = blockIdx.y;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int n2 = ad2 * ad2;
    if (iy >= ny_chunk || tid >= n2) return;
    int i = tid / ad2, j = tid % ad2;
    const u32* Uy = U_tab + (size_t)ys[iy] * NL;
    u32 v = Uy[be_vals[i] | be_vals[j]];
    size_t idx = (size_t)iy * n2 + tid;
    U_sub[idx] = v;
    U_sub_f[idx] = (double)v;
}

// Build Wx[ia1, k] = sum_{(ia2, cnt) in csr[k]} Lt_sub[ia1, ia2] * cnt
__global__ void k_build_Wx(const u32* __restrict__ Lt_sub, int ad3_t,
                           const int* __restrict__ csr_off,
                           const u16* __restrict__ csr_ia,
                           const u32* __restrict__ csr_cnt,
                           int K, u64* __restrict__ Wx) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int ia1 = blockIdx.y;
    if (k >= K || ia1 >= ad3_t) return;
    const u32* lrow = Lt_sub + (size_t)ia1 * ad3_t;
    u64 s = 0;
    int e0 = csr_off[k], e1 = csr_off[k + 1];
    for (int e = e0; e < e1; ++e) {
        s += (u64)lrow[csr_ia[e]] * (u64)csr_cnt[e];
    }
    Wx[(size_t)ia1 * K + k] = s;
}

// Build Qx[k1, k2] = sum_{(ia1, cnt) in csr1[k1]} cnt * Wx2[ia1, k2]
__global__ void k_build_Qx(const int* __restrict__ csr1_off,
                           const u16* __restrict__ csr1_ia,
                           const u32* __restrict__ csr1_cnt,
                           const u64* __restrict__ Wx2,
                           int K1, int K2, u64* __restrict__ Qx) {
    int k2 = blockIdx.x * blockDim.x + threadIdx.x;
    int k1 = blockIdx.y;
    if (k1 >= K1 || k2 >= K2) return;
    u64 s = 0;
    int e0 = csr1_off[k1], e1 = csr1_off[k1 + 1];
    for (int e = e0; e < e1; ++e) {
        s += (u64)csr1_cnt[e] * Wx2[(size_t)csr1_ia[e] * K2 + k2];
    }
    Qx[(size_t)k1 * K2 + k2] = s;
}

constexpr int RNS_S = 7;
constexpr u64 RNS_M = 57019730936213760ULL; // > 2^55.66 > 2^52, 7*M < 2^64

// Compile-time constant 32-bit magic-multiply modulo (ZERO 64-bit software division!)
template <u32 M>
__device__ __forceinline__ i8 to_sym_i8_ct(u64 v) {
    int r;
    if constexpr (M == 256u) {
        r = (int)(v & 255ULL);
    } else {
        u32 lo = (u32)v;
        u32 hi = (u32)(v >> 32);
        constexpr u32 R32 = (u32)((1ULL << 32) % M);
        r = (int)(((hi % M) * R32 + (lo % M)) % M);
    }
    return (r >= 128) ? (i8)(r - (int)M) : (i8)r;
}

// Build concatenated In = [Z0 | Z1 | Z2] (ny_chunk x cs x ncols), ncols = cs + 2*nQ.
// 4-way iy-hoisted (Y_TILE = 4): loads Q0x/Q1x/Q2x ONCE per 4 y-slices (4x less L2/DRAM traffic,
// huge win on 4 MB L2 GPUs like Tesla T4!). When B_rns_T != nullptr, exploits Z0[p1, j] == Z0[j, p1]
// symmetry to write the 7 int8 RNS planes of Z0 directly to B_rns_T[s, iy, p1, j] (100% coalesced).
__global__ void k_build_Z_all(const u32* __restrict__ U_tab, int NL,
                              const int* __restrict__ ys, int ny_chunk,
                              int cs, int nQ, int ncols,
                              const u16* __restrict__ t_be_vals,
                              const u16* __restrict__ bp0_ib,
                              const u16* __restrict__ bq1_ib,
                              const int* __restrict__ p0_off, const int* __restrict__ p0_k,
                              const int* __restrict__ q1_off, const int* __restrict__ q1_k,
                              const int* __restrict__ q_of_p,
                              int K0, int K1,
                              const u64* __restrict__ Q0x,
                              const u64* __restrict__ Q1x,
                              const u64* __restrict__ Q2x,
                              u64* __restrict__ In_u64,
                              double* __restrict__ In_f,
                              int write_f64,
                              int K_p, int N_p,
                              i8* __restrict__ B_rns_T,
                              u64* __restrict__ row_max_in) {
    int iy0 = blockIdx.z * 4;
    int p1  = blockIdx.y;
    if (iy0 >= ny_chunk || p1 >= cs) return;
    int ny_tile = min(4, ny_chunk - iy0);
    const u32* Uy0 = U_tab + (size_t)ys[iy0] * NL;
    const u32* Uy1 = (ny_tile > 1) ? (U_tab + (size_t)ys[iy0 + 1] * NL) : Uy0;
    const u32* Uy2 = (ny_tile > 2) ? (U_tab + (size_t)ys[iy0 + 2] * NL) : Uy0;
    const u32* Uy3 = (ny_tile > 3) ? (U_tab + (size_t)ys[iy0 + 3] * NL) : Uy0;
    int i1_0 = p0_off[p1], i1_1 = p0_off[p1 + 1];
    int qi1 = q_of_p[p1];

    u64 lmax0 = 0, lmax1 = 0, lmax2 = 0, lmax3 = 0;
    size_t in_plane = (size_t)cs * ncols;
    size_t row_off  = (size_t)p1 * ncols;
    size_t b_plane  = (size_t)N_p * K_p;
    size_t b_s_step = (size_t)ny_chunk * b_plane;
    size_t b_row0   = (size_t)iy0 * b_plane + (size_t)p1 * K_p;

    auto store_rns = [&](int t, int j, u64 acc) {
        size_t b0 = b_row0 + (size_t)t * b_plane + j;
        B_rns_T[b0 + 0 * b_s_step] = to_sym_i8_ct<256u>(acc);
        B_rns_T[b0 + 1 * b_s_step] = to_sym_i8_ct<255u>(acc);
        B_rns_T[b0 + 2 * b_s_step] = to_sym_i8_ct<253u>(acc);
        B_rns_T[b0 + 3 * b_s_step] = to_sym_i8_ct<251u>(acc);
        B_rns_T[b0 + 4 * b_s_step] = to_sym_i8_ct<247u>(acc);
        B_rns_T[b0 + 5 * b_s_step] = to_sym_i8_ct<239u>(acc);
        B_rns_T[b0 + 6 * b_s_step] = to_sym_i8_ct<233u>(acc);
    };
    auto store_u64 = [&](int t, int j, u64 acc) {
        size_t idx = (size_t)(iy0 + t) * in_plane + row_off + j;
        In_u64[idx] = acc;
        if (write_f64) In_f[idx] = (double)acc;
    };

    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < ncols; j += gridDim.x * blockDim.x) {
        u64 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        if (j < cs) {
            int i2_0 = p0_off[j], i2_1 = p0_off[j + 1];
            for (int i1 = i1_0; i1 < i1_1; ++i1) {
                int k1 = p0_k[i1];
                u16 be1 = t_be_vals[bp0_ib[k1]];
                const u64* qrow = Q0x + (size_t)k1 * K0;
                for (int i2 = i2_0; i2 < i2_1; ++i2) {
                    int k2 = p0_k[i2];
                    u16 idx = be1 | t_be_vals[bp0_ib[k2]];
                    u64 qv = qrow[k2];
                    a0 += (u64)Uy0[idx] * qv;
                    if (ny_tile > 1) a1 += (u64)Uy1[idx] * qv;
                    if (ny_tile > 2) a2 += (u64)Uy2[idx] * qv;
                    if (ny_tile > 3) a3 += (u64)Uy3[idx] * qv;
                }
            }
            if (B_rns_T) {
                store_rns(0, j, a0);
                if (ny_tile > 1) store_rns(1, j, a1);
                if (ny_tile > 2) store_rns(2, j, a2);
                if (ny_tile > 3) store_rns(3, j, a3);
            } else {
                store_u64(0, j, a0);
                if (ny_tile > 1) store_u64(1, j, a1);
                if (ny_tile > 2) store_u64(2, j, a2);
                if (ny_tile > 3) store_u64(3, j, a3);
            }
        } else {
            if (j < cs + nQ) {
                int qj = j - cs;
                int i2_0 = q1_off[qj], i2_1 = q1_off[qj + 1];
                for (int i1 = i1_0; i1 < i1_1; ++i1) {
                    int k1 = p0_k[i1];
                    u16 be1 = t_be_vals[bp0_ib[k1]];
                    const u64* qrow = Q1x + (size_t)k1 * K1;
                    for (int i2 = i2_0; i2 < i2_1; ++i2) {
                        int k2 = q1_k[i2];
                        u16 idx = be1 | t_be_vals[bq1_ib[k2]];
                        u64 qv = qrow[k2];
                        a0 += (u64)Uy0[idx] * qv;
                        if (ny_tile > 1) a1 += (u64)Uy1[idx] * qv;
                        if (ny_tile > 2) a2 += (u64)Uy2[idx] * qv;
                        if (ny_tile > 3) a3 += (u64)Uy3[idx] * qv;
                    }
                }
            } else if (qi1 >= 0) {
                int qj = j - cs - nQ;
                int s1_0 = q1_off[qi1], s1_1 = q1_off[qi1 + 1];
                int i2_0 = q1_off[qj], i2_1 = q1_off[qj + 1];
                for (int i1 = s1_0; i1 < s1_1; ++i1) {
                    int k1 = q1_k[i1];
                    u16 be1 = t_be_vals[bq1_ib[k1]];
                    const u64* qrow = Q2x + (size_t)k1 * K1;
                    for (int i2 = i2_0; i2 < i2_1; ++i2) {
                        int k2 = q1_k[i2];
                        u16 idx = be1 | t_be_vals[bq1_ib[k2]];
                        u64 qv = qrow[k2];
                        a0 += (u64)Uy0[idx] * qv;
                        if (ny_tile > 1) a1 += (u64)Uy1[idx] * qv;
                        if (ny_tile > 2) a2 += (u64)Uy2[idx] * qv;
                        if (ny_tile > 3) a3 += (u64)Uy3[idx] * qv;
                    }
                }
            }
            store_u64(0, j, a0);
            if (ny_tile > 1) store_u64(1, j, a1);
            if (ny_tile > 2) store_u64(2, j, a2);
            if (ny_tile > 3) store_u64(3, j, a3);
        }
        if (a0 > lmax0) lmax0 = a0;
        if (a1 > lmax1) lmax1 = a1;
        if (a2 > lmax2) lmax2 = a2;
        if (a3 > lmax3) lmax3 = a3;
    }
    if (B_rns_T) {
        for (int q = cs + blockIdx.x * blockDim.x + threadIdx.x; q < K_p; q += gridDim.x * blockDim.x) {
            for (int t = 0; t < ny_tile; ++t) {
                size_t b0 = b_row0 + (size_t)t * b_plane + q;
                #pragma unroll
                for (int s = 0; s < RNS_S; ++s) B_rns_T[b0 + s * b_s_step] = 0;
            }
        }
    }

    auto reduce_max = [&](u64 lm, int t) {
        for (int off = 16; off > 0; off >>= 1) {
            u64 other = __shfl_down_sync(0xffffffffu, lm, off);
            if (other > lm) lm = other;
        }
        if ((threadIdx.x & 31) == 0 && lm > 0) {
            atomicMax((unsigned long long*)&row_max_in[(size_t)(iy0 + t) * cs + p1], (unsigned long long)lm);
        }
    };
    reduce_max(lmax0, 0);
    if (ny_tile > 1) reduce_max(lmax1, 1);
    if (ny_tile > 2) reduce_max(lmax2, 2);
    if (ny_tile > 3) reduce_max(lmax3, 3);
}

// Tight provable FP64 bit-exactness guard: checks if (A_ab * row_max_in) < 2^52 and T_max < 2^52
// One block per iy (256 threads).
__global__ void k_check_fp64_safe(int ny_chunk, int cs, int ad3, int ad2,
                                  const u32* __restrict__ L_sub,
                                  const u32* __restrict__ U_sub,
                                  const u16* __restrict__ ia_of_p,
                                  const u16* __restrict__ ib_of_p,
                                  const int* __restrict__ be_row_off,
                                  const u16* __restrict__ be_row_p,
                                  const u64* __restrict__ row_max_in,
                                  u64* __restrict__ T_max_scratch, // ny_chunk * ad3 * ad2
                                  u8* __restrict__ safe_fp64,
                                  u32* __restrict__ d_any_unsafe) {
    constexpr u64 LIM = (1ULL << 52);
    int iy = blockIdx.x;
    if (iy >= ny_chunk) return;
    __shared__ int s_bad;
    if (threadIdx.x == 0) s_bad = 0;
    __syncthreads();

    const u64* rmax = row_max_in + (size_t)iy * cs;
    u64* Tmax = T_max_scratch + (size_t)iy * ad3 * ad2;

    // Check input < LIM
    for (int p = threadIdx.x; p < cs; p += blockDim.x) {
        if (rmax[p] >= LIM) atomicExch(&s_bad, 1);
    }

    // Step 1 upper bound: Tmax[ia, ib] = sum_{p' in rows_of_be[ib]} L_sub[ia, ia[p']] * rmax[p']
    int n_ab = ad3 * ad2;
    for (int idx = threadIdx.x; idx < n_ab; idx += blockDim.x) {
        int ia = idx / ad2, ib = idx % ad2;
        const u32* lrow = L_sub + (size_t)ia * ad3;
        u64 s = 0;
        bool ov = false;
        for (int e = be_row_off[ib]; e < be_row_off[ib + 1]; ++e) {
            u16 p = be_row_p[e];
            u64 w = (u64)lrow[ia_of_p[p]];
            u64 v = rmax[p];
            if (w > 0 && v > 0) {
                if (__umul64hi(w, v) != 0) { ov = true; break; }
                u64 prod = w * v;
                if (prod >= LIM || s + prod >= LIM) { ov = true; break; }
                s += prod;
            }
        }
        if (ov) { atomicExch(&s_bad, 1); s = LIM; }
        Tmax[idx] = s;
    }
    __syncthreads();

    if (!s_bad) {
        const u32* Uy = U_sub + (size_t)iy * ad2 * ad2;
        for (int p = threadIdx.x; p < cs; p += blockDim.x) {
            int ia = ia_of_p[p], ib_p = ib_of_p[p];
            const u32* urow = Uy + (size_t)ib_p * ad2;
            const u64* tvec = Tmax + (size_t)ia * ad2;
            u64 s = 0;
            bool ov = false;
            for (int ib = 0; ib < ad2; ++ib) {
                u64 w = (u64)urow[ib];
                u64 v = tvec[ib];
                if (w > 0 && v > 0) {
                    if (__umul64hi(w, v) != 0) { ov = true; break; }
                    u64 prod = w * v;
                    if (prod >= LIM || s + prod >= LIM) { ov = true; break; }
                    s += prod;
                }
            }
            if (ov) { atomicExch(&s_bad, 1); break; }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        safe_fp64[iy] = (s_bad == 0) ? 1 : 0;
        if (s_bad && d_any_unsafe) atomicOr(d_any_unsafe, 1u);
    }
}

// Direct A_ab_f[iy, p, p'] = L_sub_f[ia[p], ia[p']] * U_sub_f[iy, ib[p], ib[p']] (1 launch for all ny_chunk!)
__global__ void k_build_A_ab_f(int ny_chunk, int cs, int ad3, int ad2,
                               const u16* __restrict__ ia_of_p,
                               const u16* __restrict__ ib_of_p,
                               const double* __restrict__ L_sub_f,
                               const double* __restrict__ U_sub_f,
                               double* __restrict__ A_ab_f) {
    int iy = blockIdx.z;
    int p  = blockIdx.y;
    int q  = blockIdx.x * blockDim.x + threadIdx.x;
    if (iy >= ny_chunk || p >= cs || q >= cs) return;
    double lv = L_sub_f[(size_t)ia_of_p[p] * ad3 + ia_of_p[q]];
    double uv = U_sub_f[((size_t)iy * ad2 + ib_of_p[p]) * ad2 + ib_of_p[q]];
    A_ab_f[((size_t)iy * cs + p) * cs + q] = lv * uv;
}

__global__ void k_round_Out_f(size_t n_elems, const double* __restrict__ Out_f, u64* __restrict__ Out_u64) {
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n_elems; idx += (size_t)gridDim.x * blockDim.x) {
        Out_u64[idx] = (u64)__double2ull_rn(Out_f[idx]);
    }
}

// ============================================================================
// 7-Modulus CRT-RNS INT8 Tensor Core Path (Ozaki Scheme II adapted for Out < 2^52)
// ============================================================================
static inline int pad16(int x) { return (x + 15) & ~15; }

template <u32 M, u32 UI, u64 MI>
__device__ __forceinline__ u64 crt_term_ct(i32 raw) {
    if constexpr (M == 256u) {
        u32 y = (u32)(raw & 255);
        return (u64)((y * UI) & 255u) * MI;
    } else {
        i32 rem = raw % (i32)M;
        u32 y = (rem < 0) ? (u32)(rem + (i32)M) : (u32)rem;
        u32 t = (y * UI) % M;
        return (u64)t * MI;
    }
}

template <u32 M>
__device__ __forceinline__ i8 mul_sym_i8_u32(u32 lv_m, u32 uv) {
    u32 r;
    if constexpr (M == 256u) r = (lv_m * (uv & 255u)) & 255u;
    else                     r = (lv_m * (uv % M)) % M;
    return (r >= 128u) ? (i8)((int)r - (int)M) : (i8)r;
}

// 4-way iy-hoisted 3D coalesced build of A_ab -> 7 int8 planes:
// Pre-reduces lv = L_sub[ia[p], ia[q]] mod M ONCE for 4 y-slices, pure 32-bit modulo!
__global__ void k_build_A_ab_rns7(int ny_chunk, int cs, int M_p, int K_p, int ad3, int ad2,
                                  const u16* __restrict__ ia_of_p,
                                  const u16* __restrict__ ib_of_p,
                                  const u32* __restrict__ L_sub,
                                  const u32* __restrict__ U_sub,
                                  i8* __restrict__ A_rns) {
    int iy0 = blockIdx.z * 4;
    int p   = blockIdx.y;
    int q   = blockIdx.x * blockDim.x + threadIdx.x;
    if (iy0 >= ny_chunk || p >= M_p || q >= K_p) return;
    int ny_tile = min(4, ny_chunk - iy0);
    size_t plane  = (size_t)M_p * K_p;
    size_t s_step = (size_t)ny_chunk * plane;
    size_t b_base = (size_t)iy0 * plane + (size_t)p * K_p + q;

    if (p >= cs || q >= cs) {
        for (int t = 0; t < ny_tile; ++t) {
            size_t b0 = b_base + (size_t)t * plane;
            #pragma unroll
            for (int s = 0; s < RNS_S; ++s) A_rns[b0 + s * s_step] = 0;
        }
        return;
    }
    u32 lv  = L_sub[(size_t)ia_of_p[p] * ad3 + ia_of_p[q]];
    u32 lm0 = lv & 255u;
    u32 lm1 = lv % 255u;
    u32 lm2 = lv % 253u;
    u32 lm3 = lv % 251u;
    u32 lm4 = lv % 247u;
    u32 lm5 = lv % 239u;
    u32 lm6 = lv % 233u;
    size_t u_off = (size_t)ib_of_p[p] * ad2 + ib_of_p[q];
    size_t u_step = (size_t)ad2 * ad2;
    for (int t = 0; t < ny_tile; ++t) {
        u32 uv = U_sub[(size_t)(iy0 + t) * u_step + u_off];
        size_t b0 = b_base + (size_t)t * plane;
        A_rns[b0 + 0 * s_step] = mul_sym_i8_u32<256u>(lm0, uv);
        A_rns[b0 + 1 * s_step] = mul_sym_i8_u32<255u>(lm1, uv);
        A_rns[b0 + 2 * s_step] = mul_sym_i8_u32<253u>(lm2, uv);
        A_rns[b0 + 3 * s_step] = mul_sym_i8_u32<251u>(lm3, uv);
        A_rns[b0 + 4 * s_step] = mul_sym_i8_u32<247u>(lm4, uv);
        A_rns[b0 + 5 * s_step] = mul_sym_i8_u32<239u>(lm5, uv);
        A_rns[b0 + 6 * s_step] = mul_sym_i8_u32<233u>(lm6, uv);
    }
}

// Pack ONLY the narrow Z1|Z2 strip (j_out in [cs, N_p)) into B_rns_T[s, iy, j_out, q_out]
// (Z0 for j_out < cs was already written directly & coalesced by k_build_Z_all!)
__global__ void k_pack_In_H_rns7_T(int ny_chunk, int cs, int ncols, int K_p, int N_p,
                                   const u64* __restrict__ In_u64,
                                   i8* __restrict__ B_rns_T) {
    int iy = blockIdx.z;
    int j_out = cs + blockIdx.y;
    int q_out = blockIdx.x * blockDim.x + threadIdx.x;
    if (iy >= ny_chunk || j_out >= N_p || q_out >= K_p) return;
    u64 val = (q_out < cs && j_out < ncols) ? In_u64[((size_t)iy * cs + q_out) * ncols + j_out] : 0ULL;
    size_t plane = (size_t)N_p * K_p;
    size_t s_step = (size_t)ny_chunk * plane;
    size_t b0 = (size_t)iy * plane + (size_t)j_out * K_p + q_out;
    B_rns_T[b0 + 0 * s_step] = to_sym_i8_ct<256u>(val);
    B_rns_T[b0 + 1 * s_step] = to_sym_i8_ct<255u>(val);
    B_rns_T[b0 + 2 * s_step] = to_sym_i8_ct<253u>(val);
    B_rns_T[b0 + 3 * s_step] = to_sym_i8_ct<251u>(val);
    B_rns_T[b0 + 4 * s_step] = to_sym_i8_ct<247u>(val);
    B_rns_T[b0 + 5 * s_step] = to_sym_i8_ct<239u>(val);
    B_rns_T[b0 + 6 * s_step] = to_sym_i8_ct<233u>(val);
}

__device__ __forceinline__ u64 crt7_at(const i32* __restrict__ C_rns, size_t base, size_t s_step) {
    u64 S = crt_term_ct<256u, 209u, 222733323969585ULL>(C_rns[base + 0 * s_step])
          + crt_term_ct<255u, 113u, 223606787985152ULL>(C_rns[base + 1 * s_step])
          + crt_term_ct<253u, 117u, 225374430577920ULL>(C_rns[base + 2 * s_step])
          + crt_term_ct<251u, 177u, 227170242773760ULL>(C_rns[base + 3 * s_step])
          + crt_term_ct<247u,  86u, 230849113102080ULL>(C_rns[base + 4 * s_step])
          + crt_term_ct<239u,  66u, 238576280067840ULL>(C_rns[base + 5 * s_step])
          + crt_term_ct<233u, 221u, 244719875262720ULL>(C_rns[base + 6 * s_step]);
    if (S >= 4ULL * RNS_M) S -= 4ULL * RNS_M;
    if (S >= 2ULL * RNS_M) S -= 2ULL * RNS_M;
    if (S >= RNS_M)        S -= RNS_M;
    return S;
}

// Fused 7-modulus CRT reconstruction + exact 192-bit c[0] & Tr(G0) trace!
// Eliminates 98.6% of Out_u64 DRAM writes and 100% of k_trace_c0 DRAM reads (zero 64-bit divisions!).
// Writes Out_u64[iy, p, j] ONLY for the nQ rows where q_of_p[p] >= 0 (needed by k_trace_g0h12).
__global__ void k_crt7_trace_c0(int ny_chunk, int cs, int ncols, int M_p, int N_p,
                                const int* __restrict__ q_of_p,
                                const i32* __restrict__ C_rns,
                                u64* __restrict__ Out_u64,
                                u64* __restrict__ c_out,
                                u64* __restrict__ tr1_out) {
    __shared__ u64 Ys[32][33];
    __shared__ u64 sL[256], sH[256], sT[256];
    int iy = blockIdx.y;
    if (iy >= ny_chunk) return;
    int nt = (cs + 31) / 32;
    int b = blockIdx.x, tp = 0;
    while (b >= nt - tp) { b -= (nt - tp); tp++; }
    int tq = tp + b;
    int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;

    size_t pad_plane = (size_t)M_p * N_p;
    size_t s_step = (size_t)ny_chunk * pad_plane;
    size_t c_iy_base = (size_t)iy * pad_plane;
    u64* G0_out = Out_u64 + (size_t)iy * cs * ncols;

    // Reconstruct tile (tq, tp) into Ys[r][tx] (coalesced along col = tp*32 + tx)
    for (int r = ty; r < 32; r += 8) {
        int row = tq * 32 + r;
        int col = tp * 32 + tx;
        u64 v = 0ULL;
        if (row < cs && col < cs) {
            v = crt7_at(C_rns, c_iy_base + (size_t)row * N_p + col, s_step);
            if (q_of_p[row] >= 0) G0_out[(size_t)row * ncols + col] = v;
        }
        Ys[r][tx] = v;
    }
    __syncthreads();

    u64 lo = 0, hi = 0, tp_acc = 0;
    u64 d_lo = 0, d_hi = 0, d_tp = 0;
    if (tp == tq) {
        for (int r = ty; r < 32; r += 8) {
            int i = tp * 32 + r;
            int j = tq * 32 + tx;
            if (i < cs && j < cs) {
                u64 g_ij = Ys[r][tx];
                u64 g_ji = Ys[tx][r];
                addmul192(lo, hi, tp_acc, g_ij, g_ji);
                if (i == j) add192(d_lo, d_hi, d_tp, g_ij, 0ULL, 0ULL);
            }
        }
    } else {
        for (int r = ty; r < 32; r += 8) {
            int i = tp * 32 + r;
            int j = tq * 32 + tx;
            if (i < cs && j < cs) {
                u64 g_ij = crt7_at(C_rns, c_iy_base + (size_t)i * N_p + j, s_step);
                if (q_of_p[i] >= 0) G0_out[(size_t)i * ncols + j] = g_ij;
                u64 g_ji = Ys[tx][r];
                addmul192(lo, hi, tp_acc, g_ij, g_ji);
            }
        }
    }
    int tid = threadIdx.x;
    sL[tid] = lo; sH[tid] = hi; sT[tid] = tp_acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            u64 l = sL[tid], h = sH[tid], t = sT[tid];
            add192(l, h, t, sL[tid + s], sH[tid + s], sT[tid + s]);
            sL[tid] = l; sH[tid] = h; sT[tid] = t;
        }
        __syncthreads();
    }
    if (tid == 0) {
        u64 l = sL[0], h = sH[0], t = sT[0];
        if (tp != tq) {
            t = (t << 1) | (h >> 63);
            h = (h << 1) | (l >> 63);
            l <<= 1;
        }
        if (l | h | t) atomicAdd192(c_out + ((size_t)iy * 5 + 0) * 3, l, h, t);
    }
    if (tp == tq && tr1_out) {
        __syncthreads();
        sL[tid] = d_lo; sH[tid] = d_hi; sT[tid] = d_tp;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) add192(sL[tid], sH[tid], sT[tid], sL[tid + s], sH[tid + s], sT[tid + s]);
            __syncthreads();
        }
        if (tid == 0 && (sL[0] | sH[0] | sT[0])) {
            atomicAdd192(tr1_out + (size_t)iy * 3, sL[0], sH[0], sT[0]);
        }
    }
}

// Reconstruct only the narrow H1|H2 strip (cs x 2*nQ) into Out_u64
__global__ void k_crt7_reconstruct_H(int ny_chunk, int cs, int nQ, int ncols, int M_p, int N_p,
                                     const i32* __restrict__ C_rns,
                                     u64* __restrict__ Out_u64) {
    int iy = blockIdx.z;
    int p  = blockIdx.y * blockDim.y + threadIdx.y;
    int dj = blockIdx.x * blockDim.x + threadIdx.x;
    int nH = 2 * nQ;
    if (iy >= ny_chunk || p >= cs || dj >= nH) return;
    int j = cs + dj;
    size_t pad_plane = (size_t)M_p * N_p;
    size_t s_step = (size_t)ny_chunk * pad_plane;
    size_t base = (size_t)iy * pad_plane + (size_t)p * N_p + j;
    Out_u64[((size_t)iy * cs + p) * ncols + j] = crt7_at(C_rns, base, s_step);
}

struct Rns7LtRunner {
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t descB = nullptr, descA = nullptr, descC = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t heur{};
    void* d_ws = nullptr;
    size_t ws_bytes = 32ULL * 1024 * 1024;
    int c_Mp = 0, c_Kp = 0, c_Np = 0, c_tb = 0;

    explicit Rns7LtRunner(cublasLtHandle_t h) : lt(h) {
        if (!lt) return;
        CUBLAS_CK(cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32I, CUDA_R_32I));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        CUBLAS_CK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        CUBLAS_CK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        CUBLAS_CK(cublasLtMatmulPreferenceCreate(&pref));
        CUDA_CK(cudaMalloc(&d_ws, ws_bytes));
        CUBLAS_CK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
    }
    void clear_layouts() {
        if (descB) { cublasLtMatrixLayoutDestroy(descB); descB = nullptr; }
        if (descA) { cublasLtMatrixLayoutDestroy(descA); descA = nullptr; }
        if (descC) { cublasLtMatrixLayoutDestroy(descC); descC = nullptr; }
    }
    void run(int M_p, int K_p, int N_p, int total_batch, const i8* d_B_T, const i8* d_A, i32* d_C) {
        if (M_p != c_Mp || K_p != c_Kp || N_p != c_Np || total_batch != c_tb) {
            clear_layouts();
            CUBLAS_CK(cublasLtMatrixLayoutCreate(&descB, CUDA_R_8I, K_p, N_p, K_p));
            int64_t strideB = (int64_t)N_p * K_p;
            CUBLAS_CK(cublasLtMatrixLayoutSetAttribute(descB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &total_batch, sizeof(total_batch)));
            CUBLAS_CK(cublasLtMatrixLayoutSetAttribute(descB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideB, sizeof(strideB)));
            CUBLAS_CK(cublasLtMatrixLayoutCreate(&descA, CUDA_R_8I, K_p, M_p, K_p));
            int64_t strideA = (int64_t)M_p * K_p;
            CUBLAS_CK(cublasLtMatrixLayoutSetAttribute(descA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &total_batch, sizeof(total_batch)));
            CUBLAS_CK(cublasLtMatrixLayoutSetAttribute(descA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideA, sizeof(strideA)));
            CUBLAS_CK(cublasLtMatrixLayoutCreate(&descC, CUDA_R_32I, N_p, M_p, N_p));
            int64_t strideC = (int64_t)M_p * N_p;
            CUBLAS_CK(cublasLtMatrixLayoutSetAttribute(descC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &total_batch, sizeof(total_batch)));
            CUBLAS_CK(cublasLtMatrixLayoutSetAttribute(descC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideC, sizeof(strideC)));
            int returned = 0;
            CUBLAS_CK(cublasLtMatmulAlgoGetHeuristic(lt, opDesc, descB, descA, descC, descC, pref, 1, &heur, &returned));
            if (returned == 0) { fprintf(stderr, "FATAL: No cublasLt INT8 heuristic for %dx%dx%d b=%d\n", M_p, K_p, N_p, total_batch); exit(6); }
            c_Mp = M_p; c_Kp = K_p; c_Np = N_p; c_tb = total_batch;
        }
        i32 alpha_i = 1, beta_i = 0;
        CUBLAS_CK(cublasLtMatmul(lt, opDesc, &alpha_i, d_B_T, descB, d_A, descA, &beta_i, d_C, descC, d_C, descC, &heur.algo, d_ws, ws_bytes, 0));
    }
    ~Rns7LtRunner() {
        clear_layouts();
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (opDesc) cublasLtMatmulDescDestroy(opDesc);
        if (d_ws) cudaFree(d_ws);
    }
};

// Step 1 Fused Small-r Kernel (handles all ib with !use_sos_L[ib] and 1 <= r <= SMALL_R_MAX)
// Writes directly to T_f[iy, ia, ib, j] (double)
__global__ void k_step1_small_r(int ny_chunk, int cs, int ad3, int ad2, int ncols,
                                const int* __restrict__ small_ibs, int n_small_ib,
                                const int* __restrict__ be_row_off,
                                const u16* __restrict__ be_row_p,
                                const u16* __restrict__ ia_of_p,
                                const double* __restrict__ L_sub_f,
                                const double* __restrict__ In_f,
                                double* __restrict__ T_f) {
    int j_all = blockIdx.x * blockDim.x + threadIdx.x; // 0 .. ny_chunk * ncols - 1
    int si = blockIdx.y;
    int ia = blockIdx.z;
    int N_tot = ny_chunk * ncols;
    if (j_all >= N_tot || si >= n_small_ib || ia >= ad3) return;
    int ib = small_ibs[si];
    int iy = j_all / ncols;
    int j  = j_all % ncols;
    const double* lrow = L_sub_f + (size_t)ia * ad3;
    int e0 = be_row_off[ib], e1 = be_row_off[ib + 1];
    double s = 0.0;
    for (int e = e0; e < e1; ++e) {
        u16 p = be_row_p[e];
        s += lrow[ia_of_p[p]] * In_f[((size_t)iy * cs + p) * ncols + j];
    }
    T_f[(((size_t)iy * ad3 + ia) * ad2 + ib) * ncols + j] = s;
}

// Step 1 Gather subA (ad3 x r) and subB (r x (ny_chunk * ncols)) for one ib
__global__ void k_step1_pack_AB(int ad3, int r, int cs, int ny_chunk, int ncols,
                                const u16* __restrict__ rows_p,
                                const u16* __restrict__ ia_of_p,
                                const double* __restrict__ L_sub_f,
                                const double* __restrict__ In_f,
                                double* __restrict__ subA,
                                double* __restrict__ subB) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nA = ad3 * r;
    if (tid < nA) {
        int ia = tid / r, jr = tid % r;
        subA[tid] = L_sub_f[(size_t)ia * ad3 + ia_of_p[rows_p[jr]]];
    }
    int N_tot = ny_chunk * ncols;
    int total_B = r * N_tot;
    for (int idx = tid; idx < total_B; idx += gridDim.x * blockDim.x) {
        int jr = idx / N_tot;
        int j_all = idx % N_tot;
        int iy = j_all / ncols;
        int j  = j_all % ncols;
        subB[idx] = In_f[((size_t)iy * cs + rows_p[jr]) * ncols + j];
    }
}

// Step 1 Scatter subC (ad3 x (ny_chunk * ncols)) -> T_f[iy, ia, ib, j]
__global__ void k_step1_scatter_C(int ad3, int ad2, int ib, int ny_chunk, int ncols,
                                  const double* __restrict__ subC,
                                  double* __restrict__ T_f) {
    int N_tot = ny_chunk * ncols;
    int j_all = blockIdx.x * blockDim.x + threadIdx.x;
    int ia = blockIdx.y;
    if (j_all >= N_tot || ia >= ad3) return;
    int iy = j_all / ncols;
    int j  = j_all % ncols;
    T_f[(((size_t)iy * ad3 + ia) * ad2 + ib) * ncols + j] = subC[(size_t)ia * N_tot + j_all];
}

// Step 1 Shared-Memory Exact u64 Zeta-SOS Kernel (for all ib with use_sos_L[ib] == 1)
// Writes (double)val to T_f when out_is_double == 1, or u64 to T_u64 when out_is_double == 0.
__global__ void k_step1_sos_L(int ny_chunk, int cs, int ad3, int ad2, int ncols,
                              int ka, int d3f,
                              const int* __restrict__ sos_ibs, int n_sos_ib,
                              const int* __restrict__ be_row_off,
                              const u16* __restrict__ be_row_p,
                              const u16* __restrict__ ia_of_p,
                              const u16* __restrict__ ca_of_al,
                              const u8* __restrict__ sh_a,
                              const u64* __restrict__ In_u64,
                              double* __restrict__ T_f,
                              u64* __restrict__ T_u64,
                              int out_is_double) {
    __shared__ u64 buf[1024];
    int j_all = blockIdx.x; // 0 .. ny_chunk * ncols - 1
    int si = blockIdx.y;
    if (si >= n_sos_ib) return;
    int ib = sos_ibs[si];
    int iy = j_all / ncols;
    int j  = j_all % ncols;
    int tid = threadIdx.x;

    for (int ma = tid; ma < d3f; ma += blockDim.x) buf[ma] = 0ULL;
    __syncthreads();

    int e0 = be_row_off[ib], e1 = be_row_off[ib + 1];
    for (int e = e0 + tid; e < e1; e += blockDim.x) {
        u16 p = be_row_p[e];
        buf[ca_of_al[ia_of_p[p]]] = In_u64[((size_t)iy * cs + p) * ncols + j];
    }
    __syncthreads();

    int half = d3f >> 1;
    for (int r = 0; r < ka; ++r) {
        int step = 1 << r;
        int mask_lo = step - 1;
        for (int idx = tid; idx < half; idx += blockDim.x) {
            int ma = ((idx & ~mask_lo) << 1) | (idx & mask_lo);
            buf[ma] += buf[ma | step];
        }
        __syncthreads();
    }
    for (int ma = tid; ma < d3f; ma += blockDim.x) {
        u8 sh = sh_a[ma];
        if (sh) buf[ma] <<= sh;
    }
    __syncthreads();
    for (int r = 0; r < ka; ++r) {
        int step = 1 << r;
        int mask_lo = step - 1;
        for (int idx = tid; idx < half; idx += blockDim.x) {
            int ma = ((idx & ~mask_lo) << 1) | (idx & mask_lo);
            buf[ma | step] += buf[ma];
        }
        __syncthreads();
    }

    for (int ia = tid; ia < ad3; ia += blockDim.x) {
        u64 val = buf[ca_of_al[ia]];
        size_t o = (((size_t)iy * ad3 + ia) * ad2 + ib) * ncols + j;
        if (out_is_double) T_f[o] = (double)val;
        else               T_u64[o] = val;
    }
}

// Step 2 Fused Small-c Kernel (handles all p whose ia has !use_sos_U[ia] and c_ia <= SMALL_C_MAX)
// Writes directly to Out_u64[iy, p, j] = llround(sum_{ib} U_sub_f[iy, ib[p], ib] * T_f[iy, ia[p], ib, j])
__global__ void k_step2_small_c(int ny_chunk, int cs, int ad3, int ad2, int ncols,
                                const u16* __restrict__ small_c_ps, int n_small_p,
                                const u16* __restrict__ ia_of_p,
                                const u16* __restrict__ ib_of_p,
                                const double* __restrict__ U_sub_f,
                                const double* __restrict__ T_f,
                                u64* __restrict__ Out_u64) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int sp = blockIdx.y;
    int iy = blockIdx.z;
    if (j >= ncols || sp >= n_small_p || iy >= ny_chunk) return;
    u16 p = small_c_ps[sp];
    int ia = ia_of_p[p];
    int ib_p = ib_of_p[p];
    const double* urow = U_sub_f + ((size_t)iy * ad2 + ib_p) * ad2;
    const double* tbase = T_f + ((size_t)iy * ad3 + ia) * ad2 * ncols + j;
    double s = 0.0;
    for (int ib = 0; ib < ad2; ++ib) {
        s += urow[ib] * tbase[(size_t)ib * ncols];
    }
    Out_u64[((size_t)iy * cs + p) * ncols + j] = (u64)__double2ull_rn(s);
}

// Step 2 Pack subA_batch (ny_chunk x c_ia x ad2) from U_sub_f[iy, ib[rows_p[i]], :]
__global__ void k_step2_pack_A(int ny_chunk, int c_ia, int ad2,
                               const u16* __restrict__ rows_p,
                               const u16* __restrict__ ib_of_p,
                               const double* __restrict__ U_sub_f,
                               double* __restrict__ subA_batch) {
    int iy = blockIdx.z;
    int i  = blockIdx.y;
    int ib = blockIdx.x * blockDim.x + threadIdx.x;
    if (iy >= ny_chunk || i >= c_ia || ib >= ad2) return;
    int ib_p = ib_of_p[rows_p[i]];
    subA_batch[((size_t)iy * c_ia + i) * ad2 + ib] = U_sub_f[((size_t)iy * ad2 + ib_p) * ad2 + ib];
}

// Step 2 Scatter & Round subC_batch (ny_chunk x c_ia x ncols) -> Out_u64[iy, rows_p[i], j]
__global__ void k_step2_scatter_C(int ny_chunk, int c_ia, int cs, int ncols,
                                  const u16* __restrict__ rows_p,
                                  const double* __restrict__ subC_batch,
                                  u64* __restrict__ Out_u64) {
    int iy = blockIdx.z;
    int i  = blockIdx.y;
    int j  = blockIdx.x * blockDim.x + threadIdx.x;
    if (iy >= ny_chunk || i >= c_ia || j >= ncols) return;
    u16 p = rows_p[i];
    double v = subC_batch[((size_t)iy * c_ia + i) * ncols + j];
    Out_u64[((size_t)iy * cs + p) * ncols + j] = (u64)__double2ull_rn(v);
}

// Step 2 Shared-Memory Exact u64 Zeta-SOS Kernel (for all ia with use_sos_U[ia] == 1)
__global__ void k_step2_sos_U(int ny_chunk, int cs, int ad3, int ad2, int ncols,
                              int lb, int d2f,
                              const int* __restrict__ sos_ias, int n_sos_ia,
                              const int* __restrict__ al_row_off,
                              const u16* __restrict__ al_row_p,
                              const u16* __restrict__ ib_of_p,
                              const u16* __restrict__ cb_of_be,
                              const u8* __restrict__ dy_sh, int NL,
                              const int* __restrict__ ys,
                              const u16* __restrict__ orig_b,
                              const double* __restrict__ T_f,
                              const u64* __restrict__ T_u64,
                              int in_is_double,
                              u64* __restrict__ Out_u64) {
    __shared__ u64 buf[1024];
    int j_all = blockIdx.x; // 0 .. ny_chunk * ncols - 1
    int si = blockIdx.y;
    if (si >= n_sos_ia) return;
    int ia = sos_ias[si];
    int iy = j_all / ncols;
    int j  = j_all % ncols;
    int tid = threadIdx.x;

    for (int mb = tid; mb < d2f; mb += blockDim.x) buf[mb] = 0ULL;
    __syncthreads();

    size_t t_base = ((size_t)iy * ad3 + ia) * ad2;
    for (int ib = tid; ib < ad2; ib += blockDim.x) {
        size_t o = (t_base + ib) * ncols + j;
        u64 v = in_is_double ? (u64)__double2ull_rn(T_f[o]) : T_u64[o];
        buf[cb_of_be[ib]] = v;
    }
    __syncthreads();

    int half = d2f >> 1;
    for (int r = 0; r < lb; ++r) {
        int step = 1 << r;
        int mask_lo = step - 1;
        for (int idx = tid; idx < half; idx += blockDim.x) {
            int mb = ((idx & ~mask_lo) << 1) | (idx & mask_lo);
            buf[mb] += buf[mb | step];
        }
        __syncthreads();
    }
    const u8* dy = dy_sh + (size_t)ys[iy] * NL;
    for (int mb = tid; mb < d2f; mb += blockDim.x) {
        u8 sh = dy[orig_b[mb]];
        if (sh) buf[mb] <<= sh;
    }
    __syncthreads();
    for (int r = 0; r < lb; ++r) {
        int step = 1 << r;
        int mask_lo = step - 1;
        for (int idx = tid; idx < half; idx += blockDim.x) {
            int mb = ((idx & ~mask_lo) << 1) | (idx & mask_lo);
            buf[mb | step] += buf[mb];
        }
        __syncthreads();
    }

    int e0 = al_row_off[ia], e1 = al_row_off[ia + 1];
    for (int e = e0 + tid; e < e1; e += blockDim.x) {
        u16 p = al_row_p[e];
        Out_u64[((size_t)iy * cs + p) * ncols + j] = buf[cb_of_be[ib_of_p[p]]];
    }
}

// Exact u64 Fallback Kernels (used only if safe_fp64[iy] == 0)
__global__ void k_step1_u64_fallback(int iy, int cs, int ad3, int ad2, int ncols,
                                     const int* __restrict__ be_row_off,
                                     const u16* __restrict__ be_row_p,
                                     const u16* __restrict__ ia_of_p,
                                     const u32* __restrict__ L_sub,
                                     const u64* __restrict__ In_u64,
                                     u64* __restrict__ T_u64) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int ib = blockIdx.y;
    int ia = blockIdx.z;
    if (j >= ncols || ib >= ad2 || ia >= ad3) return;
    const u32* lrow = L_sub + (size_t)ia * ad3;
    u64 s = 0;
    for (int e = be_row_off[ib]; e < be_row_off[ib + 1]; ++e) {
        u16 p = be_row_p[e];
        s += (u64)lrow[ia_of_p[p]] * In_u64[((size_t)iy * cs + p) * ncols + j];
    }
    T_u64[(((size_t)iy * ad3 + ia) * ad2 + ib) * ncols + j] = s;
}

__global__ void k_step2_u64_fallback(int iy, int cs, int ad3, int ad2, int ncols,
                                     const u16* __restrict__ ia_of_p,
                                     const u16* __restrict__ ib_of_p,
                                     const u32* __restrict__ U_sub,
                                     const u64* __restrict__ T_u64,
                                     u64* __restrict__ Out_u64) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int p = blockIdx.y;
    if (j >= ncols || p >= cs) return;
    int ia = ia_of_p[p], ib_p = ib_of_p[p];
    const u32* urow = U_sub + ((size_t)iy * ad2 + ib_p) * ad2;
    size_t t_base = ((size_t)iy * ad3 + ia) * ad2;
    u64 s = 0;
    for (int ib = 0; ib < ad2; ++ib) {
        s += (u64)urow[ib] * T_u64[(t_base + ib) * ncols + j];
    }
    Out_u64[((size_t)iy * cs + p) * ncols + j] = s;
}

// Exact 192-bit Trace Kernel for c[0] = sum_{i,j} G0[i, j] * G0[j, i]
// Tiled 32x32 upper-triangular tiles (off-diagonal tiles counted twice!)
__global__ void k_trace_c0(int ny_chunk, int cs, int ncols,
                           const u64* __restrict__ Out_u64,
                           u64* __restrict__ c_out,   // ny_chunk * 5 * 3
                           u64* __restrict__ tr1_out) { // ny_chunk * 3 (exact Tr(G0) conservation checksum)
    __shared__ u64 Ys[32][33];
    __shared__ u64 sL[256], sH[256], sT[256];
    int iy = blockIdx.y;
    if (iy >= ny_chunk) return;
    int nt = (cs + 31) / 32;
    int b = blockIdx.x, tp = 0;
    while (b >= nt - tp) { b -= (nt - tp); tp++; }
    int tq = tp + b;
    int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;

    const u64* G0 = Out_u64 + (size_t)iy * cs * ncols;
    for (int r = ty; r < 32; r += 8) {
        int row = tq * 32 + r;
        int col = tp * 32 + tx;
        Ys[r][tx] = (row < cs && col < cs) ? G0[(size_t)row * ncols + col] : 0ULL;
    }
    __syncthreads();

    u64 lo = 0, hi = 0, tp_acc = 0;
    u64 d_lo = 0, d_hi = 0, d_tp = 0;
    for (int r = ty; r < 32; r += 8) {
        int i = tp * 32 + r;
        int j = tq * 32 + tx;
        if (i < cs && j < cs) {
            u64 g_ij = G0[(size_t)i * ncols + j];
            u64 g_ji = Ys[tx][r];
            addmul192(lo, hi, tp_acc, g_ij, g_ji);
            if (i == j) add192(d_lo, d_hi, d_tp, g_ij, 0ULL, 0ULL);
        }
    }
    int tid = threadIdx.x;
    sL[tid] = lo; sH[tid] = hi; sT[tid] = tp_acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            u64 l = sL[tid], h = sH[tid], t = sT[tid];
            add192(l, h, t, sL[tid + s], sH[tid + s], sT[tid + s]);
            sL[tid] = l; sH[tid] = h; sT[tid] = t;
        }
        __syncthreads();
    }
    if (tid == 0) {
        u64 l = sL[0], h = sH[0], t = sT[0];
        if (tp != tq) {
            t = (t << 1) | (h >> 63);
            h = (h << 1) | (l >> 63);
            l <<= 1;
        }
        if (l | h | t) atomicAdd192(c_out + ((size_t)iy * 5 + 0) * 3, l, h, t);
    }
    if (tp == tq && tr1_out) {
        __syncthreads();
        sL[tid] = d_lo; sH[tid] = d_hi; sT[tid] = d_tp;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) add192(sL[tid], sH[tid], sT[tid], sL[tid + s], sH[tid + s], sT[tid + s]);
            __syncthreads();
        }
        if (tid == 0 && (sL[0] | sH[0] | sT[0])) {
            atomicAdd192(tr1_out + (size_t)iy * 3, sL[0], sH[0], sT[0]);
        }
    }
}

// Exact 192-bit Trace Kernel for tr_g0h1, tr_g0h2 (contributes to c[1] and c[2])
__global__ void k_trace_g0h12(int ny_chunk, int cs, int nQ, int ncols,
                              const int* __restrict__ Q,
                              const u64* __restrict__ Out_u64,
                              u64* __restrict__ c_out) {
    __shared__ u64 sL1[256], sH1[256], sT1[256];
    __shared__ u64 sL2[256], sH2[256], sT2[256];
    int iy = blockIdx.y;
    int qi = blockIdx.x;
    if (iy >= ny_chunk || qi >= nQ) return;
    int q = Q[qi];
    const u64* Out = Out_u64 + (size_t)iy * cs * ncols;
    const u64* g0q = Out + (size_t)q * ncols;

    u64 l1 = 0, h1 = 0, t1 = 0;
    u64 l2 = 0, h2 = 0, t2 = 0;
    for (int i = threadIdx.x; i < cs; i += blockDim.x) {
        u64 g = g0q[i];
        u64 h1v = Out[(size_t)i * ncols + cs + qi];
        u64 h2v = Out[(size_t)i * ncols + cs + nQ + qi];
        addmul192(l1, h1, t1, g, h1v);
        addmul192(l2, h2, t2, g, h2v);
    }
    int tid = threadIdx.x;
    sL1[tid] = l1; sH1[tid] = h1; sT1[tid] = t1;
    sL2[tid] = l2; sH2[tid] = h2; sT2[tid] = t2;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            add192(sL1[tid], sH1[tid], sT1[tid], sL1[tid + s], sH1[tid + s], sT1[tid + s]);
            add192(sL2[tid], sH2[tid], sT2[tid], sL2[tid + s], sH2[tid + s], sT2[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        // c[1] += 4 * tr_g0h1
        u64 L1 = sL1[0], H1 = sH1[0], T1 = sT1[0];
        T1 = (T1 << 2) | (H1 >> 62); H1 = (H1 << 2) | (L1 >> 62); L1 <<= 2;
        if (L1 | H1 | T1) atomicAdd192(c_out + ((size_t)iy * 5 + 1) * 3, L1, H1, T1);
        // c[2] += 2 * tr_g0h2
        u64 L2 = sL2[0], H2 = sH2[0], T2 = sT2[0];
        T2 = (T2 << 1) | (H2 >> 63); H2 = (H2 << 1) | (L2 >> 63); L2 <<= 1;
        if (L2 | H2 | T2) atomicAdd192(c_out + ((size_t)iy * 5 + 2) * 3, L2, H2, T2);
    }
}

// Exact 192-bit Tiled Shared-Memory Trace Kernel for (qi, pi) pairs: tr_h1sq, tr_h1ah1, tr_h1h2, tr_h2sq
// 32x32 output tile per block (256 threads: tx=0..31, ty=0..7, each thread handles 4 rows r=0..3).
// 100% coalesced reads of H1 and Z1 + 32x shared-memory reuse + block-level reduction (1 atomic per block)!
__global__ void k_trace_qpairs(int ny_chunk, int cs, int nQ, int ncols,
                               const int* __restrict__ Q,
                               const u16* __restrict__ s_al,
                               const u16* __restrict__ s_be,
                               const u32* __restrict__ Lx,
                               const u32* __restrict__ U_tab, int NL,
                               const int* __restrict__ ys,
                               const u64* __restrict__ In_u64,
                               const u64* __restrict__ Out_u64,
                               u64* __restrict__ c_out) {
    __shared__ u64 sH[32][33];
    __shared__ u64 sZ[32][33];
    __shared__ u64 rL[256], rH[256], rT[256];

    int iy  = blockIdx.z;
    int qi0 = blockIdx.y * 32;
    int pi0 = blockIdx.x * 32;
    if (iy >= ny_chunk) return;

    int tid = threadIdx.x;
    int tx  = tid & 31;
    int ty  = tid >> 5; // 0..7

    const u64* Out = Out_u64 + (size_t)iy * cs * ncols;
    const u64* In  = In_u64  + (size_t)iy * cs * ncols;

    u64 d_lo[4] = {0, 0, 0, 0};
    u64 d_hi[4] = {0, 0, 0, 0};
    u64 d_tp[4] = {0, 0, 0, 0};

    int qi_col = qi0 + tx;
    int pi_col = pi0 + tx;

    for (int j0 = 0; j0 < cs; j0 += 32) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int k = ty + r * 8;
            int j = j0 + k;
            sH[k][tx] = (j < cs && qi_col < nQ) ? Out[(size_t)j * ncols + cs + qi_col] : 0ULL;
            sZ[k][tx] = (j < cs && pi_col < nQ) ? In[(size_t)j * ncols + cs + pi_col]  : 0ULL;
        }
        __syncthreads();

        int klim = min(32, cs - j0);
        for (int k = 0; k < klim; ++k) {
            u64 zv = sZ[k][tx];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                addmul192(d_lo[r], d_hi[r], d_tp[r], sH[k][ty + r * 8], zv);
            }
        }
        __syncthreads();
    }

    const u32* Uy = U_tab + (size_t)ys[iy] * NL;
    u64 c2_l = 0, c2_h = 0, c2_t = 0;
    u64 c3_l = 0, c3_h = 0, c3_t = 0;
    u64 c4_l = 0, c4_h = 0, c4_t = 0;

    int pi = pi0 + tx;
    if (pi < nQ) {
        int p = Q[pi];
        u16 al_p = s_al[p], be_p = s_be[p];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int qi = qi0 + ty + r * 8;
            if (qi < nQ) {
                int q = Q[qi];
                u64 a_qp = (u64)Lx[s_al[q] & al_p] * (u64)Uy[s_be[q] | be_p];
                u64 p0_lo = d_lo[r] * a_qp;
                u64 p0_hi = __umul64hi(d_lo[r], a_qp);
                u64 p1_lo = d_hi[r] * a_qp;
                u64 p1_hi = __umul64hi(d_hi[r], a_qp);
                u64 ah_lo = p0_lo, ah_hi = p0_hi, ah_tp = d_tp[r] * a_qp;
                add192(ah_lo, ah_hi, ah_tp, 0ULL, p1_lo, p1_hi);

                u64 h1_qpi = Out[(size_t)q * ncols + cs + pi];
                u64 h1_pqi = Out[(size_t)p * ncols + cs + qi];
                u64 h2_qpi = Out[(size_t)q * ncols + cs + nQ + pi];
                u64 h2_pqi = Out[(size_t)p * ncols + cs + nQ + qi];

                // c[2] += 2 * (tr_h1sq + tr_h1ah1) -> accumulate (tr_h1sq + tr_h1ah1), shift << 1 at end
                add192(c2_l, c2_h, c2_t, ah_lo, ah_hi, ah_tp);
                addmul192(c2_l, c2_h, c2_t, h1_qpi, h1_pqi);
                // c[3] += 4 * tr_h1h2 -> shift << 2 at end
                addmul192(c3_l, c3_h, c3_t, h1_qpi, h2_pqi);
                // c[4] += tr_h2sq
                addmul192(c4_l, c4_h, c4_t, h2_qpi, h2_pqi);
            }
        }
    }

    // Block reduce c2, c3, c4
    auto block_add = [&](u64 lo, u64 hi, u64 tp, int slot, int shift) {
        rL[tid] = lo; rH[tid] = hi; rT[tid] = tp;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) add192(rL[tid], rH[tid], rT[tid], rL[tid + s], rH[tid + s], rT[tid + s]);
            __syncthreads();
        }
        if (tid == 0) {
            u64 l = rL[0], h = rH[0], t = rT[0];
            if (shift == 1) { t = (t << 1) | (h >> 63); h = (h << 1) | (l >> 63); l <<= 1; }
            else if (shift == 2) { t = (t << 2) | (h >> 62); h = (h << 2) | (l >> 62); l <<= 2; }
            if (l | h | t) atomicAdd192(c_out + ((size_t)iy * 5 + slot) * 3, l, h, t);
        }
        __syncthreads();
    };
    block_add(c2_l, c2_h, c2_t, 2, 1);
    block_add(c3_l, c3_h, c3_t, 3, 2);
    block_add(c4_l, c4_h, c4_t, 4, 0);
}

// ============================================================================
// GPU Reusable Buffer Pool
// ============================================================================
struct GpuBuf {
    void* ptr = nullptr;
    size_t cap = 0;
    void* get(size_t bytes) {
        if (bytes == 0) bytes = 16;
        if (bytes > cap) {
            if (ptr) CUDA_CK(cudaFree(ptr));
            size_t alloc_sz = std::max(bytes, cap + cap / 4);
            CUDA_CK(cudaMalloc(&ptr, alloc_sz));
            cap = alloc_sz;
        }
        return ptr;
    }
    template <class T> T* upload(const std::vector<T>& v) {
        T* d = (T*)get(v.size() * sizeof(T));
        if (!v.empty()) CUDA_CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return d;
    }
    ~GpuBuf() { if (ptr) cudaFree(ptr); }
};

// ============================================================================
// FastBandSolver (host geometry + GPU production executor)
// ============================================================================
struct FastBandSolver {
    int m, k_glob, r_lo, r_hi;
    int n_bot, n_lo, n_hi, n_top;
    bool self_dual;

    int nx, ny, N, nperm, ng;
    std::vector<u32> wx, wy;
    std::vector<u32> L_tab, U_tab;
    std::vector<u8> cx_sh, dy_sh;

    std::vector<u16> u_lo, u_hi;
    std::vector<u8> pop_lo, pop_hi;
    std::vector<std::vector<u16>> act_u, act_x, act_y;

    int L;
    std::vector<std::vector<u16>> orbs;
    std::vector<u16> rep;
    std::vector<int> ord;
    std::vector<std::vector<int>> stab_rep;

    void init(int m_, int k_glob_) {
        m = m_; k_glob = k_glob_;
        r_lo = k_glob - 2; r_hi = k_glob - 1;
        self_dual = (2 * k_glob + 1 == m + 4);

        auto sets_bot  = layer_sets(m, r_lo - 1);
        auto sets_lo   = layer_sets(m, r_lo);
        auto sets_hi   = layer_sets(m, r_hi);
        auto sets_top  = layer_sets(m, r_hi + 1);
        auto sets_top2 = layer_sets(m, r_hi + 2);
        auto sets_bot2 = layer_sets(m, r_lo - 2);
        n_bot = (int)sets_bot.size(); n_lo = (int)sets_lo.size();
        n_hi  = (int)sets_hi.size();  n_top = (int)sets_top.size();
        int n_top2 = (int)sets_top2.size(), n_bot2 = (int)sets_bot2.size();

        std::vector<u32> lo_to_hi(n_lo, 0), hi_to_top(n_hi, 0), lo_to_bot(n_lo, 0);
        std::vector<u32> top_to_top2(n_top, 0), bot_to_bot2(n_bot, 0);
        for (int i = 0; i < n_lo; ++i) {
            for (int j = 0; j < n_hi; ++j) if ((sets_lo[i] & sets_hi[j]) == sets_lo[i]) lo_to_hi[i] |= 1u << j;
            for (int j = 0; j < n_bot; ++j) if ((sets_bot[j] & sets_lo[i]) == sets_bot[j]) lo_to_bot[i] |= 1u << j;
        }
        for (int i = 0; i < n_hi; ++i)
            for (int j = 0; j < n_top; ++j) if ((sets_hi[i] & sets_top[j]) == sets_hi[i]) hi_to_top[i] |= 1u << j;
        for (int i = 0; i < n_top; ++i)
            for (int j = 0; j < n_top2; ++j) if ((sets_top[i] & sets_top2[j]) == sets_top[i]) top_to_top2[i] |= 1u << j;
        for (int i = 0; i < n_bot; ++i)
            for (int j = 0; j < n_bot2; ++j) if ((sets_bot2[j] & sets_bot[i]) == sets_bot2[j]) bot_to_bot2[i] |= 1u << j;

        nx = 1 << n_top; ny = 1 << n_bot;
        wx.assign(nx, 0); wy.assign(ny, 0);
        for (u32 ex = 0; ex < (u32)nx; ++ex) {
            u32 req = 0; for (int i = 0; i < n_top; ++i) if ((ex >> i) & 1) req |= top_to_top2[i];
            wx[ex] = 1u << (n_top2 - std::popcount(req));
        }
        for (u32 ey = 0; ey < (u32)ny; ++ey) {
            u32 req = 0; for (int i = 0; i < n_bot; ++i) if ((ey >> i) & 1) req |= bot_to_bot2[i];
            wy[ey] = 1u << (n_bot2 - std::popcount(req));
        }

        int NH = 1 << n_hi, NL = 1 << n_lo;
        std::vector<u32> sh_hi(NH, 0), sh_lo(NL, 0), sh_l2h(NL, 0);
        for (int s = 1; s < NH; ++s) { int lsb = s & -s; sh_hi[s] = sh_hi[s ^ lsb] | hi_to_top[std::countr_zero((u32)lsb)]; }
        for (int s = 1; s < NL; ++s) {
            int lsb = s & -s, idx = std::countr_zero((u32)lsb);
            sh_lo[s]  = sh_lo[s ^ lsb]  | lo_to_bot[idx];
            sh_l2h[s] = sh_l2h[s ^ lsb] | lo_to_hi[idx];
        }

        L_tab.assign((size_t)nx * NH, 0); cx_sh.assign((size_t)nx * NH, 0);
        for (int x = 0; x < nx; ++x) {
            u32 *Lt = L_tab.data() + (size_t)x * NH;
            u8  *cs = cx_sh.data() + (size_t)x * NH;
            for (int s = 0; s < NH; ++s) { u8 sh = (u8)(n_top - std::popcount((u32)x | sh_hi[s])); cs[s] = sh; Lt[s] = 1u << sh; }
            for (int b = 0; b < n_hi; ++b)
                for (int mask = 0; mask < NH; ++mask)
                    if (mask & (1 << b)) Lt[mask] += Lt[mask ^ (1 << b)];
        }
        U_tab.assign((size_t)ny * NL, 0); dy_sh.assign((size_t)ny * NL, 0);
        u32 full_lo = (u32)(NL - 1);
        for (int y = 0; y < ny; ++y) {
            std::vector<u32> tmp(NL);
            u8 *ds = dy_sh.data() + (size_t)y * NL;
            for (int s = 0; s < NL; ++s) { u8 sh = (u8)(n_bot - std::popcount((u32)y | sh_lo[s])); ds[s] = sh; tmp[s] = 1u << sh; }
            for (int b = 0; b < n_lo; ++b)
                for (int mask = 0; mask < NL; ++mask)
                    if (mask & (1 << b)) tmp[mask] += tmp[mask ^ (1 << b)];
            u32 *Ut = U_tab.data() + (size_t)y * NL;
            for (int s = 0; s < NL; ++s) Ut[s] = tmp[full_lo ^ s];
        }

        u32 full_hi = (u32)(NH - 1);
        u_lo.clear(); u_hi.clear();
        std::map<u32, u16> u_idx;
        for (u32 lo = 0; lo < (u32)NL; ++lo) {
            u32 req = sh_l2h[lo], free_b = full_hi ^ req, sub = free_b;
            while (true) {
                u32 hi = req | sub;
                u16 id = (u16)u_lo.size();
                u_idx[(lo << 16) | hi] = id;
                u_lo.push_back((u16)lo); u_hi.push_back((u16)hi);
                if (sub == 0) break;
                sub = (sub - 1) & free_b;
            }
        }
        N = (int)u_lo.size();
        pop_lo.resize(N); pop_hi.resize(N);
        for (int i = 0; i < N; ++i) { pop_lo[i] = (u8)std::popcount(u_lo[i]); pop_hi[i] = (u8)std::popcount(u_hi[i]); }

        std::vector<int> p(m); std::iota(p.begin(), p.end(), 0);
        std::vector<std::vector<int>> perms;
        do { perms.push_back(p); } while (std::next_permutation(p.begin(), p.end()));
        nperm = (int)perms.size(); ng = self_dual ? 2 * nperm : nperm;
        act_u.assign(ng, std::vector<u16>(N));
        act_x.assign(ng, std::vector<u16>(nx));
        act_y.assign(ng, std::vector<u16>(ny));

        auto map_layer = [&](const std::vector<u32>& src, const std::vector<u32>& dst, const std::vector<int>& pi, bool comp) {
            std::unordered_map<u32, int> dst_idx;
            for (int i = 0; i < (int)dst.size(); ++i) dst_idx[dst[i]] = i;
            u32 all_m = (1u << m) - 1;
            std::vector<int> mp(src.size());
            for (int i = 0; i < (int)src.size(); ++i) {
                u32 s = src[i], s2 = 0;
                for (int v = 0; v < m; ++v) if ((s >> v) & 1) s2 |= 1u << pi[v];
                if (comp) s2 ^= all_m;
                mp[i] = dst_idx.at(s2);
            }
            return mp;
        };
        auto perm_bits = [](u32 mask, const std::vector<int>& mp) -> u32 {
            u32 r = 0;
            for (int i = 0; i < (int)mp.size(); ++i) if ((mask >> i) & 1) r |= 1u << mp[i];
            return r;
        };
        for (int pi = 0; pi < nperm; ++pi) {
            auto mp_lo = map_layer(sets_lo, sets_lo, perms[pi], false);
            auto mp_hi = map_layer(sets_hi, sets_hi, perms[pi], false);
            auto mp_top = map_layer(sets_top, sets_top, perms[pi], false);
            auto mp_bot = map_layer(sets_bot, sets_bot, perms[pi], false);
            int g0 = self_dual ? 2 * pi : pi;
            for (int i = 0; i < N; ++i) act_u[g0][i] = u_idx.at((perm_bits(u_lo[i], mp_lo) << 16) | perm_bits(u_hi[i], mp_hi));
            for (int x = 0; x < nx; ++x) act_x[g0][x] = (u16)perm_bits(x, mp_top);
            for (int y = 0; y < ny; ++y) act_y[g0][y] = (u16)perm_bits(y, mp_bot);

            if (self_dual) {
                auto mp_h2l = map_layer(sets_hi, sets_lo, perms[pi], true);
                auto mp_l2h = map_layer(sets_lo, sets_hi, perms[pi], true);
                auto mp_t2b = map_layer(sets_top, sets_bot, perms[pi], true);
                auto mp_b2t = map_layer(sets_bot, sets_top, perms[pi], true);
                int g1 = 2 * pi + 1;
                for (int i = 0; i < N; ++i)
                    act_u[g1][i] = u_idx.at((perm_bits(full_hi ^ u_hi[i], mp_h2l) << 16) | perm_bits(full_lo ^ u_lo[i], mp_l2h));
                for (int x = 0; x < nx; ++x) act_x[g1][x] = (u16)perm_bits(x, mp_t2b);
                for (int y = 0; y < ny; ++y) act_y[g1][y] = (u16)perm_bits(y, mp_b2t);
            }
        }

        orbs.clear();
        std::vector<int> orb_id(N, -1);
        for (int u = 0; u < N; ++u) {
            if (orb_id[u] >= 0) continue;
            int id = (int)orbs.size();
            std::vector<u16> orb;
            for (int g = 0; g < ng; ++g) { u16 v = act_u[g][u]; if (orb_id[v] < 0) { orb_id[v] = id; orb.push_back(v); } }
            std::sort(orb.begin(), orb.end());
            orbs.push_back(orb);
        }
        L = (int)orbs.size();
        rep.resize(L); stab_rep.resize(L);
        for (int l = 0; l < L; ++l) {
            u16 best = orbs[l][0];
            for (u16 u : orbs[l])
                if (pop_hi[u] < pop_hi[best] || (pop_hi[u] == pop_hi[best] && pop_lo[u] > pop_lo[best])) best = u;
            rep[l] = best;
            for (int g = 0; g < ng; ++g) if (act_u[g][best] == best) stab_rep[l].push_back(g);
        }
        ord.resize(L); std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int i, int j) {
            int ai = rep[i], aj = rep[j];
            if (pop_hi[ai] != pop_hi[aj]) return pop_hi[ai] < pop_hi[aj];
            return orbs[i].size() > orbs[j].size();
        });
    }

    struct PairGeom {
        int cs = 0, ct = 0, nQ = 0;
        int ad3 = 0, ad2 = 0, ka = 0, lb = 0;
        std::vector<u16> s_al, s_be, t_al, t_be;
        std::vector<u16> al_vals, be_vals;
        std::vector<u16> ia, ib;
        std::vector<int> be_row_off, al_row_off;
        std::vector<u16> be_row_p, al_row_p;
        std::vector<u16> ca_of_al, cb_of_be, orig_a, orig_b;
        std::vector<int> Q, q_of_p;
        std::vector<int> sos_ibs, small_ibs, gemm_ibs;
        std::vector<int> sos_ias, gemm_ias;
        std::vector<u16> small_c_ps;

        // t-side Kronecker for GPU Wx -> Qx -> Z0/Z1/Z2
        int ad3_t = 0, ad2_t = 0, K_bp0 = 0, K_bq1 = 0;
        std::vector<u16> t_al_vals, t_be_vals;
        std::vector<u16> bp0_ib, bq1_ib;
        std::vector<int> c0_bp_off, c1_bq_off;
        std::vector<u16> c0_bp_ia, c1_bq_ia;
        std::vector<u32> c0_bp_cnt, c1_bq_cnt;
        std::vector<int> p0_off, p0_k, q1_off, q1_k;
    };

    void build_pair_geom(int a, int b, const std::vector<u16>& V, const std::vector<u8>& inB, PairGeom& G) const {
        int nV = (int)V.size();
        u16 full_lo = (u16)((1 << n_lo) - 1);
        u16 a_hi = u_hi[a], a_lo = u_lo[a], b_hi = u_hi[b], b_lo = u_lo[b];

        struct TmpGeom {
            PairGeom g;
            std::vector<std::vector<u16>> rows_of_be, rows_of_al;
            double cost = 0.0;
        };

        auto build_side = [&](u16 hi_s, u16 lo_s, u16 hi_t, u16 lo_t, TmpGeom& tmp) {
            PairGeom& out = tmp.g;
            std::unordered_map<u32, u16> mp_s, mp_t;
            mp_s.reserve(nV * 2); mp_t.reserve(nV * 2);
            std::vector<u16> cls_s(nV), cls_t(nV);
            out.s_al.clear(); out.s_be.clear(); out.t_al.clear(); out.t_be.clear();
            u16 or_al = 0, and_be = full_lo;
            for (int i = 0; i < nV; ++i) {
                u16 u = V[i];
                u16 al = hi_s & u_hi[u], be = lo_s | u_lo[u];
                or_al |= al; and_be &= be;
                u32 ks = ((u32)al << 16) | be;
                auto it = mp_s.find(ks);
                if (it == mp_s.end()) { u16 id = (u16)out.s_al.size(); mp_s[ks] = id; out.s_al.push_back(al); out.s_be.push_back(be); cls_s[i] = id; }
                else cls_s[i] = it->second;

                u16 al2 = hi_t & u_hi[u], be2 = lo_t | u_lo[u];
                u32 kt = ((u32)al2 << 16) | be2;
                auto it2 = mp_t.find(kt);
                if (it2 == mp_t.end()) { u16 id2 = (u16)out.t_al.size(); mp_t[kt] = id2; out.t_al.push_back(al2); out.t_be.push_back(be2); cls_t[i] = id2; }
                else cls_t[i] = it2->second;
            }
            out.cs = (int)out.s_al.size(); out.ct = (int)out.t_al.size();

            std::unordered_map<u16, u16> al_mp, be_mp;
            out.al_vals.clear(); out.be_vals.clear();
            out.ia.resize(out.cs); out.ib.resize(out.cs);
            for (int p = 0; p < out.cs; ++p) {
                auto ita = al_mp.find(out.s_al[p]);
                if (ita == al_mp.end()) { u16 id = (u16)out.al_vals.size(); al_mp[out.s_al[p]] = id; out.al_vals.push_back(out.s_al[p]); out.ia[p] = id; }
                else out.ia[p] = ita->second;
                auto itb = be_mp.find(out.s_be[p]);
                if (itb == be_mp.end()) { u16 id = (u16)out.be_vals.size(); be_mp[out.s_be[p]] = id; out.be_vals.push_back(out.s_be[p]); out.ib[p] = id; }
                else out.ib[p] = itb->second;
            }
            out.ad3 = (int)out.al_vals.size(); out.ad2 = (int)out.be_vals.size();
            tmp.rows_of_al.assign(out.ad3, {}); tmp.rows_of_be.assign(out.ad2, {});
            for (int p = 0; p < out.cs; ++p) {
                tmp.rows_of_al[out.ia[p]].push_back((u16)p);
                tmp.rows_of_be[out.ib[p]].push_back((u16)p);
            }

            std::vector<int> bits_a, bits_b;
            for (int bit = 0; bit < n_hi; ++bit) if ((or_al >> bit) & 1) bits_a.push_back(bit);
            u16 be_bar_or = full_lo ^ and_be;
            for (int bit = 0; bit < n_lo; ++bit) if ((be_bar_or >> bit) & 1) bits_b.push_back(bit);
            out.ka = (int)bits_a.size(); out.lb = (int)bits_b.size();

            out.ca_of_al.resize(out.ad3);
            for (int ia = 0; ia < out.ad3; ++ia) { u16 ma = 0; for (int r = 0; r < out.ka; ++r) if ((out.al_vals[ia] >> bits_a[r]) & 1) ma |= 1u << r; out.ca_of_al[ia] = ma; }
            out.cb_of_be.resize(out.ad2);
            for (int ib = 0; ib < out.ad2; ++ib) { u16 mb = 0, bar = full_lo ^ out.be_vals[ib]; for (int r = 0; r < out.lb; ++r) if ((bar >> bits_b[r]) & 1) mb |= 1u << r; out.cb_of_be[ib] = mb; }
            int d3f = 1 << out.ka, d2f = 1 << out.lb;
            out.orig_a.resize(d3f);
            for (int ma = 0; ma < d3f; ++ma) { u16 o = 0; for (int r = 0; r < out.ka; ++r) if ((ma >> r) & 1) o |= 1u << bits_a[r]; out.orig_a[ma] = o; }
            out.orig_b.resize(d2f);
            for (int mb = 0; mb < d2f; ++mb) { u16 o = 0; for (int r = 0; r < out.lb; ++r) if ((mb >> r) & 1) o |= 1u << bits_b[r]; out.orig_b[mb] = o; }

            // CSR for rows_of_be and rows_of_al
            out.be_row_off.assign(out.ad2 + 1, 0);
            out.be_row_p.clear(); out.be_row_p.reserve(out.cs);
            for (int ib = 0; ib < out.ad2; ++ib) {
                for (u16 p : tmp.rows_of_be[ib]) out.be_row_p.push_back(p);
                out.be_row_off[ib + 1] = (int)out.be_row_p.size();
            }
            out.al_row_off.assign(out.ad3 + 1, 0);
            out.al_row_p.clear(); out.al_row_p.reserve(out.cs);
            for (int ia = 0; ia < out.ad3; ++ia) {
                for (u16 p : tmp.rows_of_al[ia]) out.al_row_p.push_back(p);
                out.al_row_off[ia + 1] = (int)out.al_row_p.size();
            }

            // Decide Zeta-SOS vs GEMM per ib / ia (on GPU, FP64 Tensor Cores are ~3x faster per op than INT64 SOS,
            // so use SOS only when GEMM MACs > 3 * SOS ops!)
            int sos_L_ops = (2 * out.ka + 1) * d3f;
            int sos_U_ops = (2 * out.lb + 1) * d2f;
            double cL = 0, cU = 0;
            out.sos_ibs.clear(); out.small_ibs.clear(); out.gemm_ibs.clear();
            for (int ib = 0; ib < out.ad2; ++ib) {
                int r = (int)tmp.rows_of_be[ib].size();
                if (r == 0) continue;
                bool use_sos = (out.ka >= 4 && r * out.ad3 > 3 * sos_L_ops);
                if (use_sos) { out.sos_ibs.push_back(ib); cL += 3.0 * sos_L_ops; }
                else if (r <= 4 || out.ad3 <= 4) { out.small_ibs.push_back(ib); cL += (double)r * out.ad3; }
                else { out.gemm_ibs.push_back(ib); cL += (double)r * out.ad3; }
            }
            out.sos_ias.clear(); out.gemm_ias.clear(); out.small_c_ps.clear();
            for (int ia = 0; ia < out.ad3; ++ia) {
                int c = (int)tmp.rows_of_al[ia].size();
                if (c == 0) continue;
                bool use_sos = (out.lb >= 5 && c * out.ad2 > 3 * sos_U_ops);
                if (use_sos) { out.sos_ias.push_back(ia); cU += 3.0 * sos_U_ops; }
                else { out.gemm_ias.push_back(ia); cU += (double)c * out.ad2; }
            }
            tmp.cost = (cL + cU) * out.cs;

            // t-side Kronecker
            std::unordered_map<u16, u16> tal_mp, tbe_mp;
            out.t_al_vals.clear(); out.t_be_vals.clear();
            std::vector<u16> ia_t(out.ct), ib_t(out.ct);
            for (int q = 0; q < out.ct; ++q) {
                auto ita = tal_mp.find(out.t_al[q]);
                if (ita == tal_mp.end()) { u16 id = (u16)out.t_al_vals.size(); tal_mp[out.t_al[q]] = id; out.t_al_vals.push_back(out.t_al[q]); ia_t[q] = id; }
                else ia_t[q] = ita->second;
                auto itb = tbe_mp.find(out.t_be[q]);
                if (itb == tbe_mp.end()) { u16 id = (u16)out.t_be_vals.size(); tbe_mp[out.t_be[q]] = id; out.t_be_vals.push_back(out.t_be[q]); ib_t[q] = id; }
                else ib_t[q] = itb->second;
            }
            out.ad3_t = (int)out.t_al_vals.size(); out.ad2_t = (int)out.t_be_vals.size();

            std::vector<u8> isQ(out.cs, 0);
            std::map<u32, u32> m0, m1;
            for (int i = 0; i < nV; ++i) {
                u32 key = ((u32)cls_t[i] << 16) | cls_s[i];
                if (inB[i]) { m1[key]++; isQ[cls_s[i]] = 1; }
                else        { m0[key]++; }
            }
            out.Q.clear(); out.q_of_p.assign(out.cs, -1);
            for (int p = 0; p < out.cs; ++p) if (isQ[p]) { out.q_of_p[p] = (int)out.Q.size(); out.Q.push_back(p); }
            out.nQ = (int)out.Q.size();

            // Build C0 CSR grouped by (ib_t, p) AND p0_off/p0_k mapping p -> list of k
            std::map<u32, std::vector<std::pair<u16, u32>>> bp0_map;
            for (auto &[k, cnt] : m0) {
                int q = k >> 16, p = k & 0xFFFF;
                bp0_map[((u32)ib_t[q] << 16) | (u32)p].push_back({ia_t[q], cnt});
            }
            out.K_bp0 = (int)bp0_map.size();
            out.bp0_ib.clear(); out.bp0_ib.reserve(out.K_bp0);
            out.c0_bp_off.assign(out.K_bp0 + 1, 0);
            out.c0_bp_ia.clear(); out.c0_bp_cnt.clear();
            std::vector<std::vector<int>> ks_of_p(out.cs);
            int kidx = 0;
            for (auto &[k, vec] : bp0_map) {
                u16 ibt = (u16)(k >> 16), p = (u16)(k & 0xFFFF);
                out.bp0_ib.push_back(ibt);
                ks_of_p[p].push_back(kidx);
                for (auto &[iat, cnt] : vec) { out.c0_bp_ia.push_back(iat); out.c0_bp_cnt.push_back(cnt); }
                out.c0_bp_off[++kidx] = (int)out.c0_bp_ia.size();
            }
            out.p0_off.assign(out.cs + 1, 0);
            out.p0_k.clear(); out.p0_k.reserve(out.K_bp0);
            for (int p = 0; p < out.cs; ++p) {
                for (int kk : ks_of_p[p]) out.p0_k.push_back(kk);
                out.p0_off[p + 1] = (int)out.p0_k.size();
            }

            // Build C1 CSR grouped by (ib_t, qi) AND q1_off/q1_k mapping qi -> list of k
            std::map<u32, std::vector<std::pair<u16, u32>>> bq1_map;
            for (auto &[k, cnt] : m1) {
                int q = k >> 16, p = k & 0xFFFF, qi = out.q_of_p[p];
                bq1_map[((u32)ib_t[q] << 16) | (u32)qi].push_back({ia_t[q], cnt});
            }
            out.K_bq1 = (int)bq1_map.size();
            out.bq1_ib.clear(); out.bq1_ib.reserve(out.K_bq1);
            out.c1_bq_off.assign(out.K_bq1 + 1, 0);
            out.c1_bq_ia.clear(); out.c1_bq_cnt.clear();
            std::vector<std::vector<int>> ks_of_q(out.nQ);
            kidx = 0;
            for (auto &[k, vec] : bq1_map) {
                u16 ibt = (u16)(k >> 16), qi = (u16)(k & 0xFFFF);
                out.bq1_ib.push_back(ibt);
                ks_of_q[qi].push_back(kidx);
                for (auto &[iat, cnt] : vec) { out.c1_bq_ia.push_back(iat); out.c1_bq_cnt.push_back(cnt); }
                out.c1_bq_off[++kidx] = (int)out.c1_bq_ia.size();
            }
            out.q1_off.assign(out.nQ + 1, 0);
            out.q1_k.clear(); out.q1_k.reserve(out.K_bq1);
            for (int qi = 0; qi < out.nQ; ++qi) {
                for (int kk : ks_of_q[qi]) out.q1_k.push_back(kk);
                out.q1_off[qi + 1] = (int)out.q1_k.size();
            }
        };

        TmpGeom Gs, Gt;
        build_side(a_hi, b_lo, b_hi, a_lo, Gs);
        build_side(b_hi, a_lo, a_hi, b_lo, Gt);
        G = (Gs.cost <= Gt.cost) ? std::move(Gs.g) : std::move(Gt.g);
    }

    struct LevelStats {
        u256 exact_val;
        u64 xy_orbits = 0;
        u64 fp64_batches = 0;
        u64 u64_fallbacks = 0;
        double seconds = 0.0;
    };

    // Solve a single orbit level `pos` on GPU
    LevelStats solve_level_gpu(int pos, cublasHandle_t cublas, cublasLtHandle_t cublasLt,
                               bool use_rns7, int rns7_min_cs, bool rns7_all,
                               const u32* d_L_tab, const u32* d_U_tab,
                               const u8* d_dy_sh, int n_cpu_threads,
                               size_t vram_budget_bytes, bool verbose,
                               const std::string& archive_dir = "") const {
        double t0 = now_sec();
        LevelStats st;
        int lv = ord[pos], a = rep[lv], mult_a = (int)orbs[lv].size();
        std::vector<u16> V; std::vector<u8> inB; std::vector<u8> inB_flag(N, 0);
        for (u16 u : orbs[lv]) inB_flag[u] = 1;
        for (int p2 = pos; p2 < L; ++p2)
            for (u16 u : orbs[ord[p2]]) { V.push_back(u); inB.push_back(p2 == pos ? 1 : 0); }

        struct BTask {
            int b, mult_b, add_b;
            std::vector<int> stab_ab;
            PairGeom P;
            std::vector<std::vector<std::pair<int, u64>>> active_ys_by_x;
        };
        std::vector<BTask> tasks;
        const auto &stab_a = stab_rep[lv];
        std::vector<u8> seen_b(N, 0);
        for (u16 b : V) {
            if (seen_b[b]) continue;
            int mult_b = 0;
            for (int g : stab_a) { u16 b2 = act_u[g][b]; if (!seen_b[b2]) { seen_b[b2] = 1; mult_b++; } }
            std::vector<int> stab_ab;
            for (int g : stab_a) if (act_u[g][b] == b) stab_ab.push_back(g);
            BTask bt;
            bt.b = b; bt.mult_b = mult_b; bt.add_b = inB_flag[b] ? 1 : 0;
            bt.stab_ab = std::move(stab_ab);
            tasks.push_back(std::move(bt));
        }

        // Precompute PairGeom and active (x,y) orbits in parallel on CPU!
        {
            std::atomic<size_t> next_i{0};
            auto cpu_worker = [&]() {
                std::vector<u8> seen_xy((size_t)nx * ny, 0);
                while (true) {
                    size_t ti = next_i.fetch_add(1);
                    if (ti >= tasks.size()) break;
                    auto& T = tasks[ti];
                    build_pair_geom(a, T.b, V, inB, T.P);
                    std::fill(seen_xy.begin(), seen_xy.end(), 0);
                    T.active_ys_by_x.assign(nx, {});
                    for (int x = 0; x < nx; ++x) {
                        for (int y = 0; y < ny; ++y) {
                            if (seen_xy[(size_t)x * ny + y]) continue;
                            u64 mult_xy_w = 0;
                            for (int g : T.stab_ab) {
                                int x2, y2;
                                if (self_dual && (g & 1)) { x2 = act_y[g][y]; y2 = act_x[g][x]; }
                                else                      { x2 = act_x[g][x]; y2 = act_y[g][y]; }
                                if (!seen_xy[(size_t)x2 * ny + y2]) {
                                    seen_xy[(size_t)x2 * ny + y2] = 1;
                                    mult_xy_w += (u64)wx[x2] * wy[y2];
                                }
                            }
                            T.active_ys_by_x[x].push_back({y, mult_xy_w});
                        }
                    }
                }
            };
            int nt = std::min(n_cpu_threads, (int)std::max<size_t>(1, tasks.size()));
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t) ths.emplace_back(cpu_worker);
            for (auto& th : ths) th.join();
        }

        // Archival buffers (Tier 1 / Tier 2 / Tier 3) when --archive-dir is set
        const bool do_archive = !archive_dir.empty();
        struct BOrbitArchiveRec {
            u16 b, add_b;
            u32 mult_b, cs, nQ, ad3, ad2, xy_count, reserved;
            u256 pair_acc;
            u256 c_sum[5];
            u256 tr1_sum;
        };
        static_assert(sizeof(BOrbitArchiveRec) == 256, "BOrbitArchiveRec must be 256 bytes");
        std::vector<BOrbitArchiveRec> arch_borbits;
        u256 lvl_c_tot[2][5];
        u256 lvl_tr1_tot(0);
        std::vector<u32> sl_bi;
        std::vector<u16> sl_x, sl_y;
        std::vector<u64> sl_w;
        std::vector<u64> sl_c_lo[5], sl_c_hi[5], sl_c_tp[5];
        std::vector<u64> sl_tr1_lo, sl_tr1_hi, sl_tr1_tp;
        if (do_archive) {
            arch_borbits.reserve(tasks.size());
            size_t est_xy = 0;
            for (const auto& T : tasks) for (const auto& ays : T.active_ys_by_x) est_xy += ays.size();
            sl_bi.reserve(est_xy); sl_x.reserve(est_xy); sl_y.reserve(est_xy); sl_w.reserve(est_xy);
            for (int mu = 0; mu < 5; ++mu) {
                sl_c_lo[mu].reserve(est_xy); sl_c_hi[mu].reserve(est_xy); sl_c_tp[mu].reserve(est_xy);
            }
            sl_tr1_lo.reserve(est_xy); sl_tr1_hi.reserve(est_xy); sl_tr1_tp.reserve(est_xy);
        }

        // Reusable GPU buffers for this level
        GpuBuf b_s_al, b_s_be, b_al_vals, b_be_vals, b_ia, b_ib;
        GpuBuf b_be_off, b_be_p, b_al_off, b_al_p;
        GpuBuf b_ca_al, b_cb_be, b_orig_b, b_sh_a, b_Q, b_q_of_p;
        GpuBuf b_sos_ibs, b_small_ibs, b_sos_ias, b_small_c_ps;
        GpuBuf b_t_al_vals, b_t_be_vals, b_bp0_ib, b_bq1_ib;
        GpuBuf b_c0_off, b_c0_ia, b_c0_cnt, b_c1_off, b_c1_ia, b_c1_cnt;
        GpuBuf b_p0_off, b_p0_k, b_q1_off, b_q1_k;
        GpuBuf b_Lt_sub, b_L_sub, b_L_sub_f, b_U_sub, b_U_sub_f;
        GpuBuf b_W0x, b_W1x, b_Q0x, b_Q1x, b_Q2x;
        GpuBuf b_In_u64, b_In_f, b_Out_u64, b_Out_f, b_A_ab_f, b_T_f, b_T_u64;
        GpuBuf b_subA, b_subB, b_subC, b_row_max, b_T_max, b_safe, b_any_unsafe, b_ys, b_c_out, b_tr1_out;
        GpuBuf b_A_rns, b_B_rns_T, b_C_rns;
        Rns7LtRunner rns_lt(use_rns7 ? cublasLt : nullptr);

        u32* d_any_unsafe = (u32*)b_any_unsafe.get(sizeof(u32));

        const int NH = 1 << n_hi, NL = 1 << n_lo;
        u256 grand60(0);
        const double alpha = 1.0, beta = 0.0;

        for (size_t ti = 0; ti < tasks.size(); ++ti) {
            const auto& T = tasks[ti];
            const auto& P = T.P;
            const int cs = P.cs, nQ = P.nQ, ncols = cs + 2 * nQ;
            const int ad3 = P.ad3, ad2 = P.ad2;
            const int ad3_t = P.ad3_t;
            const int K0 = P.K_bp0, K1 = P.K_bq1;
            const int d3f = 1 << P.ka, d2f = 1 << P.lb;

            // Upload PairGeom arrays once per (a, b) pair
            u16* d_s_al      = b_s_al.upload(P.s_al);
            u16* d_s_be      = b_s_be.upload(P.s_be);
            u16* d_al_vals   = b_al_vals.upload(P.al_vals);
            u16* d_be_vals   = b_be_vals.upload(P.be_vals);
            u16* d_ia        = b_ia.upload(P.ia);
            u16* d_ib        = b_ib.upload(P.ib);
            int* d_be_off    = b_be_off.upload(P.be_row_off);
            u16* d_be_p      = b_be_p.upload(P.be_row_p);
            int* d_al_off    = b_al_off.upload(P.al_row_off);
            u16* d_al_p      = b_al_p.upload(P.al_row_p);
            u16* d_ca_al     = b_ca_al.upload(P.ca_of_al);
            u16* d_cb_be     = b_cb_be.upload(P.cb_of_be);
            u16* d_orig_b    = b_orig_b.upload(P.orig_b);
            int* d_Q         = b_Q.upload(P.Q);
            int* d_q_of_p    = b_q_of_p.upload(P.q_of_p);
            int* d_sos_ibs   = b_sos_ibs.upload(P.sos_ibs);
            int* d_small_ibs = b_small_ibs.upload(P.small_ibs);
            int* d_sos_ias    = b_sos_ias.upload(P.sos_ias);
            u16* d_small_c_ps = b_small_c_ps.upload(P.small_c_ps);
            u16* d_t_al_vals = b_t_al_vals.upload(P.t_al_vals);
            u16* d_t_be_vals = b_t_be_vals.upload(P.t_be_vals);
            u16* d_bp0_ib    = b_bp0_ib.upload(P.bp0_ib);
            u16* d_bq1_ib    = b_bq1_ib.upload(P.bq1_ib);
            int* d_c0_off    = b_c0_off.upload(P.c0_bp_off);
            u16* d_c0_ia     = b_c0_ia.upload(P.c0_bp_ia);
            u32* d_c0_cnt    = b_c0_cnt.upload(P.c0_bp_cnt);
            int* d_c1_off    = b_c1_off.upload(P.c1_bq_off);
            u16* d_c1_ia     = b_c1_ia.upload(P.c1_bq_ia);
            u32* d_c1_cnt    = b_c1_cnt.upload(P.c1_bq_cnt);
            int* d_p0_off    = b_p0_off.upload(P.p0_off);
            int* d_p0_k      = b_p0_k.upload(P.p0_k);
            int* d_q1_off    = b_q1_off.upload(P.q1_off);
            int* d_q1_k      = b_q1_k.upload(P.q1_k);

            u32*    d_Lt_sub  = (u32*)b_Lt_sub.get((size_t)ad3_t * ad3_t * sizeof(u32));
            u32*    d_L_sub   = (u32*)b_L_sub.get((size_t)ad3 * ad3 * sizeof(u32));
            double* d_L_sub_f = (double*)b_L_sub_f.get((size_t)ad3 * ad3 * sizeof(double));
            u64*    d_W0x     = (u64*)b_W0x.get((size_t)ad3_t * std::max(1, K0) * sizeof(u64));
            u64*    d_W1x     = (u64*)b_W1x.get((size_t)ad3_t * std::max(1, K1) * sizeof(u64));
            u64*    d_Q0x     = (u64*)b_Q0x.get((size_t)std::max(1, K0) * std::max(1, K0) * sizeof(u64));
            u64*    d_Q1x     = (u64*)b_Q1x.get((size_t)std::max(1, K0) * std::max(1, K1) * sizeof(u64));
            u64*    d_Q2x     = (u64*)b_Q2x.get((size_t)std::max(1, K1) * std::max(1, K1) * sizeof(u64));

            // Decide whether to use single-call Direct A_ab * In (when no Zeta-SOS is used, or --rns7-all)
            // vs Kronecker + Zeta-SOS (for k <= 4 on high-FP64 GPUs like A100).
            const bool use_direct_gemm = (P.sos_ibs.empty() && P.sos_ias.empty());
            const bool pair_use_rns7   = use_rns7 && (use_direct_gemm || rns7_all) && (cs >= rns7_min_cs);
            const int  write_f64       = pair_use_rns7 ? 0 : 1;

            const int M_p = pad16(cs), K_p = pad16(cs), N_p = pad16(ncols);
            // Choose max ny_chunk so buffers fit comfortably in vram_budget_bytes
            size_t per_y_bytes = pair_use_rns7
                ? ((size_t)RNS_S * M_p * K_p + (size_t)RNS_S * N_p * K_p + (size_t)RNS_S * 4ULL * M_p * N_p + 16ULL * cs * ncols)
                : (use_direct_gemm
                    ? (((size_t)cs * cs + 4ULL * cs * ncols) * sizeof(u64))
                    : (((size_t)ad3 * ad2 * ncols + 3ULL * cs * ncols) * sizeof(u64)));
            int max_ny_chunk = std::max(1, std::min(ny, (int)(vram_budget_bytes / std::max<size_t>(1, per_y_bytes))));

            int max_c_ia = 0;
            for (int ia : P.gemm_ias) max_c_ia = std::max(max_c_ia, P.al_row_off[ia + 1] - P.al_row_off[ia]);
            int max_r_ib = 0;
            for (int ib : P.gemm_ibs) max_r_ib = std::max(max_r_ib, P.be_row_off[ib + 1] - P.be_row_off[ib]);

            std::vector<u8> h_sh_a(d3f);
            u256 pair_acc(0);
            u256 pair_c_sum[5];
            u256 pair_tr1_sum(0);
            u32  pair_xy_count = 0;
            const u64 pre_xy_orbits = st.xy_orbits;
            const size_t pre_sl_sz = sl_bi.size();

            // Optimistic zero-sync safety guard: run all batches of this b-orbit without per-batch
            // h_safe D2H syncs, checking d_any_unsafe ONCE per b-orbit; if ever triggered, retry
            // this b-orbit with exact u64 fallback.
            for (int attempt = 0; attempt < 2; ++attempt) {
                const bool force_u64 = (attempt == 1);
                pair_acc = u256(0);
                for (int mu = 0; mu < 5; ++mu) pair_c_sum[mu] = u256(0);
                pair_tr1_sum = u256(0);
                pair_xy_count = 0;
                st.xy_orbits = pre_xy_orbits;
                if (do_archive && attempt == 1) {
                    sl_bi.resize(pre_sl_sz); sl_x.resize(pre_sl_sz); sl_y.resize(pre_sl_sz); sl_w.resize(pre_sl_sz);
                    for (int mu = 0; mu < 5; ++mu) {
                        sl_c_lo[mu].resize(pre_sl_sz); sl_c_hi[mu].resize(pre_sl_sz); sl_c_tp[mu].resize(pre_sl_sz);
                    }
                    sl_tr1_lo.resize(pre_sl_sz); sl_tr1_hi.resize(pre_sl_sz); sl_tr1_tp.resize(pre_sl_sz);
                }
                if (!force_u64) CUDA_CK(cudaMemset(d_any_unsafe, 0, sizeof(u32)));

                for (int x = 0; x < nx; ++x) {
                    const auto& ays = T.active_ys_by_x[x];
                    if (ays.empty()) continue;

                    // Build Lt_sub, L_sub, L_sub_f once per x
                    const u32* d_Lx = d_L_tab + (size_t)x * NH;
                    int nL_max = std::max(ad3_t * ad3_t, ad3 * ad3);
                    k_build_L_subs<<<(nL_max + 255) / 256, 256>>>(d_Lx, d_t_al_vals, ad3_t, d_al_vals, ad3,
                                                                  d_Lt_sub, d_L_sub, d_L_sub_f);

                    // Upload sh_a for Step 1 SOS if needed
                    u8* d_sh_a = nullptr;
                    if (!P.sos_ibs.empty() && !force_u64) {
                        const u8* cx = cx_sh.data() + (size_t)x * NH;
                        for (int ma = 0; ma < d3f; ++ma) h_sh_a[ma] = cx[P.orig_a[ma]];
                        d_sh_a = b_sh_a.upload(h_sh_a);
                    }

                    // Build W0x, Q0x, W1x, Q1x, Q2x ONCE per x!
                    if (K0 > 0) {
                        k_build_Wx<<<dim3((K0 + 255) / 256, ad3_t), 256>>>(d_Lt_sub, ad3_t, d_c0_off, d_c0_ia, d_c0_cnt, K0, d_W0x);
                        k_build_Qx<<<dim3((K0 + 255) / 256, K0), 256>>>(d_c0_off, d_c0_ia, d_c0_cnt, d_W0x, K0, K0, d_Q0x);
                    }
                    if (K1 > 0) {
                        k_build_Wx<<<dim3((K1 + 255) / 256, ad3_t), 256>>>(d_Lt_sub, ad3_t, d_c1_off, d_c1_ia, d_c1_cnt, K1, d_W1x);
                        if (K0 > 0)
                            k_build_Qx<<<dim3((K1 + 255) / 256, K0), 256>>>(d_c0_off, d_c0_ia, d_c0_cnt, d_W1x, K0, K1, d_Q1x);
                        k_build_Qx<<<dim3((K1 + 255) / 256, K1), 256>>>(d_c1_off, d_c1_ia, d_c1_cnt, d_W1x, K1, K1, d_Q2x);
                    }

                    // Process active y's in chunks of max_ny_chunk
                    for (int y0 = 0; y0 < (int)ays.size(); y0 += max_ny_chunk) {
                        int ny_chunk = std::min(max_ny_chunk, (int)ays.size() - y0);
                        std::vector<int> h_ys(ny_chunk);
                        for (int iy = 0; iy < ny_chunk; ++iy) h_ys[iy] = ays[y0 + iy].first;
                        int* d_ys = b_ys.upload(h_ys);

                        // Build U_sub & U_sub_f for all y in chunk
                        u32*    d_U_sub   = (u32*)b_U_sub.get((size_t)ny_chunk * ad2 * ad2 * sizeof(u32));
                        double* d_U_sub_f = (double*)b_U_sub_f.get((size_t)ny_chunk * ad2 * ad2 * sizeof(double));
                        k_build_U_subs<<<dim3((ad2 * ad2 + 255) / 256, ny_chunk), 256>>>(
                            d_U_tab, NL, d_ys, ny_chunk, d_be_vals, ad2, d_U_sub, d_U_sub_f);

                        // Build In_u64, optional In_f = [Z0 | Z1 | Z2] + row_max_in
                        size_t in_elems = (size_t)ny_chunk * cs * ncols;
                        u64*    d_In_u64  = (u64*)b_In_u64.get(in_elems * sizeof(u64));
                        double* d_In_f    = (!force_u64 && write_f64) ? (double*)b_In_f.get(in_elems * sizeof(double)) : nullptr;
                        u64*    d_Out_u64 = (u64*)b_Out_u64.get(in_elems * sizeof(u64));
                        u64*    d_row_max = (u64*)b_row_max.get((size_t)ny_chunk * cs * sizeof(u64));
                        CUDA_CK(cudaMemset(d_row_max, 0, (size_t)ny_chunk * cs * sizeof(u64)));

                        i8* d_B_rns_T = (!force_u64 && pair_use_rns7)
                            ? (i8*)b_B_rns_T.get((size_t)RNS_S * ny_chunk * N_p * K_p * sizeof(i8)) : nullptr;
                        int z_bx = std::max(1, std::min(8, (ncols + 255) / 256));
                        k_build_Z_all<<<dim3(z_bx, cs, (ny_chunk + 3) / 4), 256>>>(
                            d_U_tab, NL, d_ys, ny_chunk, cs, nQ, ncols,
                            d_t_be_vals, d_bp0_ib, d_bq1_ib,
                            d_p0_off, d_p0_k, d_q1_off, d_q1_k, d_q_of_p,
                            K0, K1, d_Q0x, d_Q1x, d_Q2x,
                            d_In_u64, d_In_f, (!force_u64 && write_f64) ? 1 : 0,
                            K_p, N_p, d_B_rns_T, d_row_max);

                        // Prepare Stage 3 output buffers early so fused RNS7 CRT+trace can accumulate directly
                        u64* d_c_out = (u64*)b_c_out.get((size_t)ny_chunk * 15 * sizeof(u64));
                        CUDA_CK(cudaMemset(d_c_out, 0, (size_t)ny_chunk * 15 * sizeof(u64)));
                        u64* d_tr1_out = nullptr;
                        if (do_archive) {
                            d_tr1_out = (u64*)b_tr1_out.get((size_t)ny_chunk * 3 * sizeof(u64));
                            CUDA_CK(cudaMemset(d_tr1_out, 0, (size_t)ny_chunk * 3 * sizeof(u64)));
                        }

                        size_t t_elems = (size_t)ny_chunk * ad3 * ad2 * ncols;
                        bool rns7_fused_c0 = false;
                        if (!force_u64) {
                            // Tight provable FP64/RNS7 safety guard (zero per-batch D2H sync!)
                            u64* d_T_max = (u64*)b_T_max.get((size_t)ny_chunk * ad3 * ad2 * sizeof(u64));
                            u8*  d_safe  = (u8*)b_safe.get(ny_chunk);
                            k_check_fp64_safe<<<ny_chunk, 256>>>(
                                ny_chunk, cs, ad3, ad2, d_L_sub, d_U_sub, d_ia, d_ib,
                                d_be_off, d_be_p, d_row_max, d_T_max, d_safe, d_any_unsafe);

                            if (pair_use_rns7) {
                                st.fp64_batches++;
                                i8*  d_A_rns   = (i8*)b_A_rns.get((size_t)RNS_S * ny_chunk * M_p * K_p * sizeof(i8));
                                i32* d_C_rns   = (i32*)b_C_rns.get((size_t)RNS_S * ny_chunk * M_p * N_p * sizeof(i32));
                                k_build_A_ab_rns7<<<dim3((K_p + 255) / 256, M_p, (ny_chunk + 3) / 4), 256>>>(
                                    ny_chunk, cs, M_p, K_p, ad3, ad2, d_ia, d_ib, d_L_sub, d_U_sub, d_A_rns);
                                if (N_p > cs) {
                                    k_pack_In_H_rns7_T<<<dim3((K_p + 255) / 256, N_p - cs, ny_chunk), 256>>>(
                                        ny_chunk, cs, ncols, K_p, N_p, d_In_u64, d_B_rns_T);
                                }
                                rns_lt.run(M_p, K_p, N_p, RNS_S * ny_chunk, d_B_rns_T, d_A_rns, d_C_rns);
                                int nt = (cs + 31) / 32;
                                int gx0 = nt * (nt + 1) / 2;
                                k_crt7_trace_c0<<<dim3(gx0, ny_chunk), 256>>>(
                                    ny_chunk, cs, ncols, M_p, N_p, d_q_of_p, d_C_rns, d_Out_u64, d_c_out, d_tr1_out);
                                if (nQ > 0) {
                                    k_crt7_reconstruct_H<<<dim3((2 * nQ + 31) / 32, (cs + 7) / 8, ny_chunk), dim3(32, 8)>>>(
                                        ny_chunk, cs, nQ, ncols, M_p, N_p, d_C_rns, d_Out_u64);
                                }
                                rns7_fused_c0 = true;
                            } else if (use_direct_gemm) {
                                st.fp64_batches++;
                                double* d_A_ab_f = (double*)b_A_ab_f.get((size_t)ny_chunk * cs * cs * sizeof(double));
                                double* d_Out_f  = (double*)b_Out_f.get(in_elems * sizeof(double));
                                k_build_A_ab_f<<<dim3((cs + 255) / 256, cs, ny_chunk), 256>>>(
                                    ny_chunk, cs, ad3, ad2, d_ia, d_ib, d_L_sub_f, d_U_sub_f, d_A_ab_f);
                                CUBLAS_CK(cublasDgemmStridedBatched(
                                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                    ncols, cs, cs, &alpha,
                                    d_In_f, ncols, (long long)cs * ncols,
                                    d_A_ab_f, cs, (long long)cs * cs,
                                    &beta,
                                    d_Out_f, ncols, (long long)cs * ncols,
                                    ny_chunk));
                                int nblk = (int)std::min<size_t>(4096, (in_elems + 255) / 256);
                                k_round_Out_f<<<nblk, 256>>>(in_elems, d_Out_f, d_Out_u64);
                            } else {
                                st.fp64_batches++;
                                double* d_T_f = (double*)b_T_f.get(t_elems * sizeof(double));
                                int N_tot = ny_chunk * ncols;

                                // --- STEP 1 (along ia, across all ny_chunk stacked!) ---
                                if (!P.sos_ibs.empty()) {
                                    int bdim = std::min(256, std::max(32, d3f / 2));
                                    k_step1_sos_L<<<dim3(N_tot, (int)P.sos_ibs.size()), bdim>>>(
                                        ny_chunk, cs, ad3, ad2, ncols, P.ka, d3f,
                                        d_sos_ibs, (int)P.sos_ibs.size(), d_be_off, d_be_p,
                                        d_ia, d_ca_al, d_sh_a, d_In_u64, d_T_f, nullptr, 1);
                                }
                                if (!P.small_ibs.empty()) {
                                    k_step1_small_r<<<dim3((N_tot + 255) / 256, (int)P.small_ibs.size(), ad3), 256>>>(
                                        ny_chunk, cs, ad3, ad2, ncols, d_small_ibs, (int)P.small_ibs.size(),
                                        d_be_off, d_be_p, d_ia, d_L_sub_f, d_In_f, d_T_f);
                                }
                                if (!P.gemm_ibs.empty()) {
                                    double* d_subA = (double*)b_subA.get((size_t)ad3 * max_r_ib * sizeof(double));
                                    double* d_subB = (double*)b_subB.get((size_t)max_r_ib * N_tot * sizeof(double));
                                    double* d_subC = (double*)b_subC.get((size_t)ad3 * N_tot * sizeof(double));
                                    for (int ib : P.gemm_ibs) {
                                        int e0 = P.be_row_off[ib], r = P.be_row_off[ib + 1] - e0;
                                        int nb_pack = std::max((ad3 * r + 255) / 256, std::min(1024, (r * N_tot + 255) / 256));
                                        k_step1_pack_AB<<<nb_pack, 256>>>(ad3, r, cs, ny_chunk, ncols,
                                                                          d_be_p + e0, d_ia, d_L_sub_f, d_In_f, d_subA, d_subB);
                                        CUBLAS_CK(cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                                              N_tot, ad3, r, &alpha,
                                                              d_subB, N_tot, d_subA, r, &beta, d_subC, N_tot));
                                        k_step1_scatter_C<<<dim3((N_tot + 255) / 256, ad3), 256>>>(
                                            ad3, ad2, ib, ny_chunk, ncols, d_subC, d_T_f);
                                    }
                                }

                                // --- STEP 2 (along ib, batched across ny_chunk!) ---
                                if (!P.sos_ias.empty()) {
                                    int bdim = std::min(256, std::max(32, d2f / 2));
                                    k_step2_sos_U<<<dim3(N_tot, (int)P.sos_ias.size()), bdim>>>(
                                        ny_chunk, cs, ad3, ad2, ncols, P.lb, d2f,
                                        d_sos_ias, (int)P.sos_ias.size(), d_al_off, d_al_p,
                                        d_ib, d_cb_be, d_dy_sh, NL, d_ys, d_orig_b,
                                        d_T_f, nullptr, 1, d_Out_u64);
                                }
                                if (!P.small_c_ps.empty()) {
                                    k_step2_small_c<<<dim3((ncols + 255) / 256, (int)P.small_c_ps.size(), ny_chunk), 256>>>(
                                        ny_chunk, cs, ad3, ad2, ncols, d_small_c_ps, (int)P.small_c_ps.size(),
                                        d_ia, d_ib, d_U_sub_f, d_T_f, d_Out_u64);
                                }
                                if (!P.gemm_ias.empty()) {
                                    double* d_subA_b = (double*)b_subA.get((size_t)ny_chunk * max_c_ia * ad2 * sizeof(double));
                                    double* d_subC_b = (double*)b_subC.get((size_t)ny_chunk * max_c_ia * ncols * sizeof(double));
                                    long long stride_T = (long long)ad3 * ad2 * ncols;
                                    for (int ia : P.gemm_ias) {
                                        int e0 = P.al_row_off[ia], c_ia = P.al_row_off[ia + 1] - e0;
                                        k_step2_pack_A<<<dim3((ad2 + 255) / 256, c_ia, ny_chunk), 256>>>(
                                            ny_chunk, c_ia, ad2, d_al_p + e0, d_ib, d_U_sub_f, d_subA_b);
                                        CUBLAS_CK(cublasDgemmStridedBatched(
                                            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                            ncols, c_ia, ad2, &alpha,
                                            d_T_f + (size_t)ia * ad2 * ncols, ncols, stride_T,
                                            d_subA_b, ad2, (long long)c_ia * ad2,
                                            &beta,
                                            d_subC_b, ncols, (long long)c_ia * ncols,
                                            ny_chunk));
                                        k_step2_scatter_C<<<dim3((ncols + 255) / 256, c_ia, ny_chunk), 256>>>(
                                            ny_chunk, c_ia, cs, ncols, d_al_p + e0, d_subC_b, d_Out_u64);
                                    }
                                }
                            }
                        } else {
                            // Exact u64 GPU fallback for entire chunk (provably < 2^64 globally)
                            st.u64_fallbacks += ny_chunk;
                            u64* d_T_u64 = (u64*)b_T_u64.get(t_elems * sizeof(u64));
                            for (int iy = 0; iy < ny_chunk; ++iy) {
                                k_step1_u64_fallback<<<dim3((ncols + 255) / 256, ad2, ad3), 256>>>(
                                    iy, cs, ad3, ad2, ncols, d_be_off, d_be_p, d_ia, d_L_sub, d_In_u64, d_T_u64);
                                k_step2_u64_fallback<<<dim3((ncols + 255) / 256, cs), 256>>>(
                                    iy, cs, ad3, ad2, ncols, d_ia, d_ib, d_U_sub, d_T_u64, d_Out_u64);
                            }
                        }

                        // --- STAGE 3: Exact 192-bit Trace Moments c[0..4] (+ optional Tr(G0)) ---
                        if (!rns7_fused_c0) {
                            int nt = (cs + 31) / 32;
                            int gx0 = nt * (nt + 1) / 2;
                            k_trace_c0<<<dim3(gx0, ny_chunk), 256>>>(ny_chunk, cs, ncols, d_Out_u64, d_c_out, d_tr1_out);
                        }
                        if (nQ > 0) {
                            k_trace_g0h12<<<dim3(nQ, ny_chunk), 256>>>(ny_chunk, cs, nQ, ncols, d_Q, d_Out_u64, d_c_out);
                            int nq_tiles = (nQ + 31) / 32;
                            k_trace_qpairs<<<dim3(nq_tiles, nq_tiles, ny_chunk), 256>>>(
                                ny_chunk, cs, nQ, ncols, d_Q, d_s_al, d_s_be,
                                d_Lx, d_U_tab, NL, d_ys, d_In_u64, d_Out_u64, d_c_out);
                        }

                        std::vector<u64> h_c(ny_chunk * 15);
                        CUDA_CK(cudaMemcpy(h_c.data(), d_c_out, (size_t)ny_chunk * 15 * sizeof(u64), cudaMemcpyDeviceToHost));
                        std::vector<u64> h_tr1;
                        if (do_archive) {
                            h_tr1.resize(ny_chunk * 3);
                            CUDA_CK(cudaMemcpy(h_tr1.data(), d_tr1_out, (size_t)ny_chunk * 3 * sizeof(u64), cudaMemcpyDeviceToHost));
                        }

                        for (int iy = 0; iy < ny_chunk; ++iy) {
                            st.xy_orbits++;
                            pair_xy_count++;
                            u64 mult_xy_w = ays[y0 + iy].second;
                            u256 w60(0);
                            for (int mu = 0; mu <= 4; ++mu) {
                                const u64* ptr = &h_c[(iy * 5 + mu) * 3];
                                u256 cmu = u256::from_u192(ptr[0], ptr[1], ptr[2]);
                                w60 += cmu * (u64)(60 / (mu + 1 + T.add_b));
                                if (do_archive) {
                                    pair_c_sum[mu] += cmu * mult_xy_w;
                                    sl_c_lo[mu].push_back(ptr[0]);
                                    sl_c_hi[mu].push_back(ptr[1]);
                                    sl_c_tp[mu].push_back(ptr[2]);
                                }
                            }
                            pair_acc += w60 * mult_xy_w;
                            if (do_archive) {
                                const u64* tp = &h_tr1[iy * 3];
                                pair_tr1_sum += u256::from_u192(tp[0], tp[1], tp[2]) * mult_xy_w;
                                sl_bi.push_back((u32)ti);
                                sl_x.push_back((u16)x);
                                sl_y.push_back((u16)ays[y0 + iy].first);
                                sl_w.push_back(mult_xy_w);
                                sl_tr1_lo.push_back(tp[0]);
                                sl_tr1_hi.push_back(tp[1]);
                                sl_tr1_tp.push_back(tp[2]);
                            }
                        }
                    }
                }

                if (!force_u64) {
                    u32 h_any_unsafe = 0;
                    CUDA_CK(cudaMemcpy(&h_any_unsafe, d_any_unsafe, sizeof(u32), cudaMemcpyDeviceToHost));
                    if (h_any_unsafe == 0) break;
                }
            }

            u64 ab_mult = (u64)mult_a * (u64)T.mult_b;
            grand60 += pair_acc * ab_mult;
            if (do_archive) {
                BOrbitArchiveRec rec{};
                rec.b = (u16)T.b; rec.add_b = (u16)T.add_b;
                rec.mult_b = (u32)T.mult_b; rec.cs = (u32)cs; rec.nQ = (u32)nQ;
                rec.ad3 = (u32)ad3; rec.ad2 = (u32)ad2; rec.xy_count = pair_xy_count;
                rec.pair_acc = pair_acc;
                for (int mu = 0; mu < 5; ++mu) {
                    rec.c_sum[mu] = pair_c_sum[mu];
                    lvl_c_tot[T.add_b][mu] += pair_c_sum[mu] * ab_mult;
                }
                rec.tr1_sum = pair_tr1_sum;
                lvl_tr1_tot += pair_tr1_sum * ab_mult;
                arch_borbits.push_back(rec);
            }

            if (verbose && ((ti + 1) % std::max<size_t>(1, tasks.size() / 4) == 0 || ti + 1 == tasks.size())) {
                printf("    [pos=%2d] %zu/%zu b-orbits done (%.1fs, xy=%llu, fb=%llu)\n",
                       pos, ti + 1, tasks.size(), now_sec() - t0,
                       (unsigned long long)st.xy_orbits, (unsigned long long)st.u64_fallbacks);
                fflush(stdout);
            }
        }
        CUDA_CK(cudaGetLastError());

        u256 grand60_raw = grand60;
        u64 rem = grand60.divmod(10);
        if (rem != 0) {
            fprintf(stderr, "FATAL: grand60 mod 10 = %llu != 0 at pos=%d!\n", (unsigned long long)rem, pos);
            exit(4);
        }
        st.exact_val = grand60;
        st.seconds = now_sec() - t0;

        // Write Tier 1 / Tier 2 / Tier 3 archival files atomically
        if (do_archive) {
            std::filesystem::create_directories(archive_dir);
            // Tier 1: marginals_level_<pos>.bin
            {
                std::string p_fin = archive_dir + "/marginals_level_" + std::to_string(pos) + ".bin";
                std::string p_tmp = p_fin + ".tmp";
                std::ofstream f(p_tmp, std::ios::binary);
                const char magic[8] = {'D','9','M','A','R','G','0','1'};
                u32 hdr[4] = {(u32)pos, (u32)pop_hi[a], (u32)mult_a, (u32)tasks.size()};
                u64 xy_u64 = st.xy_orbits;
                f.write(magic, 8);
                f.write((const char*)hdr, sizeof(hdr));
                f.write((const char*)&xy_u64, sizeof(xy_u64));
                f.write((const char*)&st.exact_val, sizeof(u256));
                f.write((const char*)&grand60_raw, sizeof(u256));
                f.write((const char*)lvl_c_tot, sizeof(lvl_c_tot));
                f.write((const char*)&lvl_tr1_tot, sizeof(u256));
                f.close();
                std::filesystem::rename(p_tmp, p_fin);
            }
            // Tier 2: borbits_level_<pos>.bin
            {
                std::string p_fin = archive_dir + "/borbits_level_" + std::to_string(pos) + ".bin";
                std::string p_tmp = p_fin + ".tmp";
                std::ofstream f(p_tmp, std::ios::binary);
                const char magic[8] = {'D','9','B','O','R','B','0','1'};
                u32 hdr[4] = {(u32)pos, (u32)arch_borbits.size(), (u32)a, (u32)mult_a};
                u64 resv = 0;
                f.write(magic, 8);
                f.write((const char*)hdr, sizeof(hdr));
                f.write((const char*)&resv, sizeof(resv));
                if (!arch_borbits.empty())
                    f.write((const char*)arch_borbits.data(), arch_borbits.size() * sizeof(BOrbitArchiveRec));
                f.close();
                std::filesystem::rename(p_tmp, p_fin);
            }
            // Tier 3: slices_level_<pos>.d9s (columnar SoA)
            {
                std::string p_fin = archive_dir + "/slices_level_" + std::to_string(pos) + ".d9s";
                std::string p_tmp = p_fin + ".tmp";
                std::ofstream f(p_tmp, std::ios::binary);
                const char magic[8] = {'D','9','S','L','C','E','0','1'};
                u32 hdr[2] = {(u32)pos, (u32)tasks.size()};
                u64 total_xy = (u64)sl_bi.size();
                u64 flags = 1ULL; // bit 0: includes exact 192-bit Tr(G0)
                f.write(magic, 8);
                f.write((const char*)hdr, sizeof(hdr));
                f.write((const char*)&total_xy, sizeof(total_xy));
                f.write((const char*)&flags, sizeof(flags));
                if (total_xy > 0) {
                    f.write((const char*)sl_bi.data(), total_xy * sizeof(u32));
                    f.write((const char*)sl_x.data(),  total_xy * sizeof(u16));
                    f.write((const char*)sl_y.data(),  total_xy * sizeof(u16));
                    f.write((const char*)sl_w.data(),  total_xy * sizeof(u64));
                    for (int mu = 0; mu < 5; ++mu) {
                        f.write((const char*)sl_c_lo[mu].data(), total_xy * sizeof(u64));
                        f.write((const char*)sl_c_hi[mu].data(), total_xy * sizeof(u64));
                        f.write((const char*)sl_c_tp[mu].data(), total_xy * sizeof(u64));
                    }
                    f.write((const char*)sl_tr1_lo.data(), total_xy * sizeof(u64));
                    f.write((const char*)sl_tr1_hi.data(), total_xy * sizeof(u64));
                    f.write((const char*)sl_tr1_tp.data(), total_xy * sizeof(u64));
                }
                f.close();
                std::filesystem::rename(p_tmp, p_fin);
            }
        }
        return st;
    }
};

// ============================================================================
// Main CLI
// ============================================================================
static void print_usage(const char* prog) {
    printf("Usage: %s [options]\n", prog);
    printf("  --verify-n8              Run the bit-exact n=8 gate (default: on for --levels runs)\n");
    printf("  --levels <p0> <p1>       Compute B9 orbit levels pos in [p0, p1) (0 <= p0 < p1 <= 82)\n");
    printf("  --checkpoint-dir <dir>   Save/resume per-level checkpoints in <dir>\n");
    printf("  --archive-dir <dir>      Save Tier 1/2/3 structural & verification archives in <dir>\n");
    printf("  --force                  Recompute even if checkpoint exists\n");
    printf("  --threads <n>            CPU threads for PairGeom precomputation (default: min(8, cores))\n");
    printf("  --vram-mb <mb>           VRAM budget for batching in MB (default: auto 68%% of GPU VRAM, max 16384)\n");
    printf("  --rns7                   Use 7-modulus CRT-RNS INT8 Tensor Core GEMM (fast on T4, L4 & A100)\n");
    printf("  --rns7-all               Also use RNS7 on k<=4 levels (bypasses slow FP64 on T4/L4)\n");
    printf("  --rns7-min-cs <n>        Only use RNS7 when cs >= n (default: 0; e.g. 900 on A100)\n");
    printf("  --skip-verify-n8         Do not run the pre-flight n=8 gate (advanced; e.g. per-level pipeline runs)\n");
    printf("  --quiet                  Less per-level progress output\n");
}

int main(int argc, char** argv) {
    bool verify_n8 = false;
    bool skip_verify_n8 = false;
    int p0 = -1, p1 = -1;
    std::string ckpt_dir;
    std::string archive_dir;
    bool force = false;
    bool verbose = true;
    bool use_rns7 = false;
    bool rns7_all = false;
    int rns7_min_cs = 0;
    int n_threads = std::min(8, std::max(1, (int)std::thread::hardware_concurrency()));
    size_t vram_mb = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--verify-n8") verify_n8 = true;
        else if (arg == "--skip-verify-n8") skip_verify_n8 = true;
        else if (arg == "--levels" && i + 2 < argc) { p0 = std::atoi(argv[++i]); p1 = std::atoi(argv[++i]); }
        else if (arg == "--checkpoint-dir" && i + 1 < argc) { ckpt_dir = argv[++i]; }
        else if (arg == "--archive-dir" && i + 1 < argc) { archive_dir = argv[++i]; }
        else if (arg == "--force") force = true;
        else if (arg == "--rns7") use_rns7 = true;
        else if (arg == "--rns7-all") { use_rns7 = true; rns7_all = true; }
        else if (arg == "--rns7-min-cs" && i + 1 < argc) { rns7_min_cs = std::max(0, std::atoi(argv[++i])); }
        else if (arg == "--quiet") verbose = false;
        else if (arg == "--threads" && i + 1 < argc) { n_threads = std::max(1, std::atoi(argv[++i])); }
        else if (arg == "--vram-mb" && i + 1 < argc) { vram_mb = (size_t)std::atoll(argv[++i]); }
        else { print_usage(argv[0]); return 1; }
    }
    // The n=8 gate is a pre-flight check for production runs: enable it by default
    // whenever orbit levels are requested, unless explicitly skipped.
    if (!verify_n8 && !skip_verify_n8 && p0 >= 0 && p1 > p0) verify_n8 = true;
    if (!verify_n8 && (p0 < 0 || p1 <= p0)) { print_usage(argv[0]); return 1; }

    int ndev = 0;
    CUDA_CK(cudaGetDeviceCount(&ndev));
    if (ndev < 1) { fprintf(stderr, "No CUDA GPU found!\n"); return 1; }
    cudaDeviceProp prop;
    CUDA_CK(cudaGetDeviceProperties(&prop, 0));
    if (vram_mb == 0) {
        size_t auto_mb = (size_t)((double)prop.totalGlobalMem * 0.68 / (1024.0 * 1024.0));
        vram_mb = std::min<size_t>(16384, std::max<size_t>(2048, auto_mb));
    }
    printf("GPU: %s (SM %d.%d, %.1f GB VRAM, %d SMs) | CPU threads: %d | VRAM budget: %zu MB | Mode: %s",
           prop.name, prop.major, prop.minor, prop.totalGlobalMem / 1e9, prop.multiProcessorCount,
           n_threads, vram_mb, use_rns7 ? (rns7_all ? "RNS7-INT8-ALL" : "RNS7-INT8") : "FP64");
    if (use_rns7 && rns7_min_cs > 0) printf(" (min_cs=%d)", rns7_min_cs);
    if (!archive_dir.empty()) printf(" | Archive: %s", archive_dir.c_str());
    printf("\n");
    fflush(stdout);

    cublasHandle_t cublas;
    cublasLtHandle_t cublasLt;
    CUBLAS_CK(cublasCreate(&cublas));
    CUBLAS_CK(cublasLtCreate(&cublasLt));

    size_t vram_bytes = vram_mb * 1024ULL * 1024ULL;

    if (verify_n8) {
        printf("\n=== Pre-flight n=8 Verification Gate (B8: m=4, k_glob=4) ===\n");
        FastBandSolver B8;
        B8.init(4, 4);
        GpuBuf bL, bU, bDy;
        u32* dL  = bL.upload(B8.L_tab);
        u32* dU  = bU.upload(B8.U_tab);
        u8*  dDy = bDy.upload(B8.dy_sh);
        double t0 = now_sec();
        u256 total(0);
        u64 tot_xy = 0, tot_fb = 0;
        for (int pos = 0; pos < B8.L; ++pos) {
            auto st = B8.solve_level_gpu(pos, cublas, cublasLt, use_rns7, rns7_min_cs, rns7_all, dL, dU, dDy, n_threads, vram_bytes, false);
            total += st.exact_val;
            tot_xy += st.xy_orbits;
            tot_fb += st.u64_fallbacks;
        }
        double dt = now_sec() - t0;
        std::string s_cfull = total.str();
        // D(8;4,5) = C_full(8;4,5) - 2^70 - 2^56 + 1
        // Compute via u128 since C_full(8;4,5) < 2^74
        u128 cfull_128 = ((u128)total.w[1] << 64) | total.w[0];
        u128 d8_128 = cfull_128 - (((u128)1) << 70) - (((u128)1) << 56) + 1;
        u256 d8_u256; d8_u256.w[0] = (u64)d8_128; d8_u256.w[1] = (u64)(d8_128 >> 64);
        std::string s_d8 = d8_u256.str();

        printf("  C_full(8;4,5) = %s (expected 13489558176655383889213)\n", s_cfull.c_str());
        printf("  D(8;4,5)      = %s (expected 12308894498343934657854)\n", s_d8.c_str());
        printf("  Solved %d levels (%llu orbits, %llu fallbacks) in %.3fs\n",
               B8.L, (unsigned long long)tot_xy, (unsigned long long)tot_fb, dt);
        if (s_cfull != "13489558176655383889213" || s_d8 != "12308894498343934657854") {
            fprintf(stderr, "FATAL: n=8 VERIFICATION FAILED!\n");
            CUBLAS_CK(cublasDestroy(cublas));
            return 5;
        }
        printf("  >>> n=8 BIT-EXACT VERIFICATION PASSED! <<<\n\n");
        fflush(stdout);
    }

    if (p0 >= 0 && p1 > p0) {
        FastBandSolver B9;
        B9.init(5, 4);
        if (p1 > B9.L) p1 = B9.L;
        if (!ckpt_dir.empty()) std::filesystem::create_directories(ckpt_dir);
        if (!archive_dir.empty()) std::filesystem::create_directories(archive_dir);

        GpuBuf bL, bU, bDy;
        u32* dL  = bL.upload(B9.L_tab);
        u32* dU  = bU.upload(B9.U_tab);
        u8*  dDy = bDy.upload(B9.dy_sh);

        printf("=== Running B9 Orbit Levels [%d, %d) on GPU ===\n", p0, p1);
        fflush(stdout);
        double t_all = now_sec();
        u256 range_sum(0);
        u64 range_xy = 0, range_fb = 0;

        for (int pos = p0; pos < p1; ++pos) {
            std::string ckpt_path = ckpt_dir.empty() ? "" : (ckpt_dir + "/level_" + std::to_string(pos) + ".txt");
            if (!ckpt_path.empty() && !force && std::filesystem::exists(ckpt_path)) {
                printf("  [pos=%2d] checkpoint exists (%s), skipping.\n", pos, ckpt_path.c_str());
                fflush(stdout);
                continue;
            }
            auto st = B9.solve_level_gpu(pos, cublas, cublasLt, use_rns7, rns7_min_cs, rns7_all, dL, dU, dDy, n_threads, vram_bytes, verbose, archive_dir);
            int k_hi = (int)B9.pop_hi[B9.rep[B9.ord[pos]]];
            size_t osz = B9.orbs[B9.ord[pos]].size();
            std::string val_s = st.exact_val.str();
            printf("  EXACT pos=%2d (k=%d, orb_sz=%3zu) = %s (%llu xy, %.2fs, fp64=%llu, fb=%llu)\n",
                   pos, k_hi, osz, val_s.c_str(),
                   (unsigned long long)st.xy_orbits, st.seconds,
                   (unsigned long long)st.fp64_batches, (unsigned long long)st.u64_fallbacks);
            fflush(stdout);

            range_sum += st.exact_val;
            range_xy += st.xy_orbits;
            range_fb += st.u64_fallbacks;

            if (!ckpt_path.empty()) {
                std::string tmp_path = ckpt_path + ".tmp";
                std::ofstream ofs(tmp_path);
                ofs << "pos=" << pos << "\n"
                    << "k=" << k_hi << "\n"
                    << "orb_sz=" << osz << "\n"
                    << "xy_orbits=" << st.xy_orbits << "\n"
                    << "value=" << val_s << "\n"
                    << "seconds=" << st.seconds << "\n"
                    << "fp64_batches=" << st.fp64_batches << "\n"
                    << "u64_fallbacks=" << st.u64_fallbacks << "\n";
                ofs.close();
                std::filesystem::rename(tmp_path, ckpt_path);
            }
        }
        printf("=== Finished [%d, %d) in %.2fs | range_xy=%llu | range_fb=%llu | range_sum=%s ===\n",
               p0, p1, now_sec() - t_all, (unsigned long long)range_xy, (unsigned long long)range_fb,
               range_sum.str().c_str());
        fflush(stdout);
    }

    CUBLAS_CK(cublasLtDestroy(cublasLt));
    CUBLAS_CK(cublasDestroy(cublas));
    return 0;
}
