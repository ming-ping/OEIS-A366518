// untw.c -- Fix(pi) at n = 9 for pi = (01)(23) on A x pi_B on B (see untw_trace.py), up-set view.
//   Fix = sum_{x,y inv} w_x w_y sum_{u1,u2 in J} F(hi1&hi2, lo1|lo(pi u2)) * F(hi1&hi(pi u2), lo1|lo2)
//   F(m,M) = sum_{a in J^pi} L_x(hi_a & m) U_y(lo_a | M)
//          = sum_{s subset m} l_x(s) sum_{t subset ~M} mu_y(t) C(s,t),  C(s,t) = #{a in J^pi: s <= hi_a, t & lo_a = 0}
// args: pi_B as 5 digits, then the list of (x,y) jobs on stdin: K, then K lines "x ytrue".
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
typedef unsigned __int128 u128;
static int S1[5], S2[10], S3[10], S4[5];
static int pib[5];
static int imgset(int s) { int t = 0; for (int i = 0; i < 5; i++) if (s >> i & 1) t |= 1 << pib[i]; return t; }
static int idx_of(const int *S, int n, int s) { for (int i = 0; i < n; i++) if (S[i] == s) return i; return -1; }
static int maskimg(const int *S, int n, int m) { int r = 0; for (int i = 0; i < n; i++) if (m >> i & 1) r |= 1 << idx_of(S, n, imgset(S[i])); return r; }
static void print_u128(u128 x) { char b[64]; int i = 63; b[i] = 0; if (!x) { puts("0"); return; } while (x) { b[--i] = '0' + (int)(x % 10); x /= 10; } puts(b + i); }

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    for (int i = 0; i < 5; i++) pib[i] = argv[1][i] - '0';
    int k = 0;
    for (int a = 0; a < 5; a++) S1[a] = 1 << a;
    for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) S2[k++] = (1 << a) | (1 << b);
    k = 0; for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) for (int c = b + 1; c < 5; c++) S3[k++] = (1 << a) | (1 << b) | (1 << c);
    k = 0; for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) for (int c = b + 1; c < 5; c++) for (int d = c + 1; d < 5; d++) S4[k++] = (1 << a) | (1 << b) | (1 << c) | (1 << d);
    int up23[1024];
    for (int lm = 0; lm < 1024; lm++) { int u = 0; for (int i = 0; i < 10; i++) if (lm >> i & 1) for (int j = 0; j < 10; j++) if ((S2[i] & S3[j]) == S2[i]) u |= 1 << j; up23[lm] = u; }
    // J in up-set form
    int N = 0; int *lo = malloc(sizeof(int) * 6212), *hi = malloc(sizeof(int) * 6212);
    for (int lm = 0; lm < 1024; lm++) { int req = up23[lm], fr = 1023 ^ req; for (int sub = fr;; sub = (sub - 1) & fr) { lo[N] = lm; hi[N] = req | sub; N++; if (!sub) break; } }
    if (N != 6212) { fprintf(stderr, "N=%d\n", N); return 1; }
    // pi action on states
    int *pj = malloc(sizeof(int) * N);
    {
        int *key = malloc(sizeof(int) * (1 << 20)); memset(key, -1, sizeof(int) * (1 << 20));
        for (int i = 0; i < N; i++) key[(lo[i] << 10) | hi[i]] = i;
        for (int i = 0; i < N; i++) { int l2 = maskimg(S2, 10, lo[i]), h2 = maskimg(S3, 10, hi[i]); pj[i] = key[(l2 << 10) | h2]; if (pj[i] < 0) return 2; }
        free(key);
    }
    // C(s,t) over invariant a: start with indicator at (hi_a, ~lo_a), superset-sum in s-coordinate, subset-sum in t-coordinate
    uint32_t *C = calloc(1 << 20, sizeof(uint32_t));
    for (int i = 0; i < N; i++) if (pj[i] == i) C[(hi[i] << 10) | (1023 & ~lo[i])]++;
    for (int b = 0; b < 10; b++)  // s: sum over hi supersets -> C[s] = sum_{h >= s}
        for (int s = 0; s < 1024; s++) if (!(s >> b & 1)) for (int t = 0; t < 1024; t++) C[(s << 10) | t] += C[((s | 1 << b) << 10) | t];
    for (int b = 0; b < 10; b++)  // t: t subset of ~lo  -> sum over supersets of t in the ~lo coordinate
        for (int s = 0; s < 1024; s++) for (int t = 0; t < 1024; t++) if (!(t >> b & 1)) C[(s << 10) | t] += C[(s << 10) | t | 1 << b];
    // l_x(s) = 2^{#4-sets not in x and not above s};  mu_y(t) = 2^{#1-sets in ytrue not below any 2-set in t}
    int K; if (scanf("%d", &K) != 1) return 1;
    uint64_t *G = malloc(sizeof(uint64_t) * (1 << 20)), *F = malloc(sizeof(uint64_t) * (1 << 20));
    u128 total = 0;
    for (int job = 0; job < K; job++) {
        int x, yt; if (scanf("%d %d", &x, &yt) != 2) return 1;
        uint64_t wx = (x == 0) ? 2 : 1, wy = (yt == 31) ? 2 : 1;
        uint64_t ell[1024], mu[1024];
        for (int s = 0; s < 1024; s++) { int c = 0; for (int j = 0; j < 5; j++) { if (x >> j & 1) continue; int ab = 0; for (int i = 0; i < 10; i++) if ((s >> i & 1) && (S3[i] & S4[j]) == S3[i]) { ab = 1; break; } if (!ab) c++; } ell[s] = 1ULL << c; }
        for (int t = 0; t < 1024; t++) { int c = 0; for (int j = 0; j < 5; j++) { if (!(yt >> j & 1)) continue; int bl = 0; for (int i = 0; i < 10; i++) if ((t >> i & 1) && (S1[j] & S2[i]) == S1[j]) { bl = 1; break; } if (!bl) c++; } mu[t] = 1ULL << c; }
        // G(s, M) = sum_{t subset ~M} mu(t) C(s,t)
        for (int s = 0; s < 1024; s++) {
            uint64_t *row = G + ((size_t)s << 10);
            for (int t = 0; t < 1024; t++) row[t] = mu[t] * C[(s << 10) | t];
            for (int b = 0; b < 10; b++) for (int t = 0; t < 1024; t++) if (t >> b & 1) row[t] += row[t ^ (1 << b)];
            // row[t'] now = sum_{t subset t'} ...; G(s,M) = row[~M]
        }
        // F(m, M) = sum_{s subset m} ell(s) G(s, M)
        for (int M = 0; M < 1024; M++) {
            uint64_t col[1024];
            for (int s = 0; s < 1024; s++) col[s] = ell[s] * G[((size_t)s << 10) | (1023 & ~M)];
            for (int b = 0; b < 10; b++) for (int s = 0; s < 1024; s++) if (s >> b & 1) col[s] += col[s ^ (1 << b)];
            for (int m = 0; m < 1024; m++) F[((size_t)m << 10) | M] = col[m];
        }
        u128 acc = 0;
        for (int u1 = 0; u1 < N; u1++) {
            uint64_t a1 = 0;
            for (int u2 = 0; u2 < N; u2++) {
                int p2 = pj[u2];
                uint64_t f1 = F[((size_t)(hi[u1] & hi[u2]) << 10) | (lo[u1] | lo[p2])];
                uint64_t f2 = F[((size_t)(hi[u1] & hi[p2]) << 10) | (lo[u1] | lo[u2])];
                acc += (u128)f1 * f2;
            }
            (void)a1;
        }
        total += acc * (wx * wy);
    }
    print_u128(total);
    return 0;
}
