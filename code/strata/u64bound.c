// u64bound.c -- rigorous per-(a,b) upper bound for the entries of Out = A_ab [Z0|Z1|Z2] (and the step-1
// intermediate T) in the u64 fallback of d9_band_cuda.cu, over the full state set V = J (worst case).
//   Out[p,q] = sum_{u in V} sum_{v in class q} A[p, s(u)] B[t(u), t(v)]
//            <= |class q| * sum_u L0(hi_a & hi_u) U31(lo_b | lo_u) L0(hi_b & hi_u) U31(lo_a | lo_u)
// (L_x increasing in alpha and decreasing in x; U_y decreasing in beta and increasing in y; all factors >= 1.)
// Both orientations: s-classes keyed by (hi_a & hi_u, lo_b | lo_u) and t-classes by (hi_b & hi_u, lo_a | lo_u);
// the bound uses the max class size over both keyings. args: a_start a_step.  prints max bound (u128) and argmax.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
typedef unsigned __int128 u128;
static int S1[5], S2[10], S3[10], S4[5];
static uint64_t L0[1024], U31[1024];
static void pr(u128 x) { char b[64]; int i = 63; b[i] = 0; if (!x) { printf("0"); return; } while (x) { b[--i] = '0' + (int)(x % 10); x /= 10; } printf("%s", b + i); }
int main(int argc, char **argv) {
    int a0 = atoi(argv[1]), ast = atoi(argv[2]);
    int k = 0;
    for (int a = 0; a < 5; a++) S1[a] = 1 << a;
    for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) S2[k++] = (1 << a) | (1 << b);
    k = 0; for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) for (int c = b + 1; c < 5; c++) S3[k++] = (1 << a) | (1 << b) | (1 << c);
    k = 0; for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) for (int c = b + 1; c < 5; c++) for (int d = c + 1; d < 5; d++) S4[k++] = (1 << a) | (1 << b) | (1 << c) | (1 << d);
    int up12[32], up34[1024], up23[1024];
    for (int m = 0; m < 1024; m++) { int u = 0, v = 0; for (int i = 0; i < 10; i++) if (m >> i & 1) { for (int j = 0; j < 10; j++) if ((S2[i] & S3[j]) == S2[i]) u |= 1 << j; for (int j = 0; j < 5; j++) if ((S3[i] & S4[j]) == S3[i]) v |= 1 << j; } up23[m] = u; up34[m] = v; }
    for (int m = 0; m < 32; m++) { int u = 0; for (int i = 0; i < 5; i++) if (m >> i & 1) for (int j = 0; j < 10; j++) if ((S1[i] & S2[j]) == S1[i]) u |= 1 << j; up12[m] = u; }
    for (int al = 0; al < 1024; al++) { uint64_t t = 0; for (int s = al;; s = (s - 1) & al) { t += 1ULL << (5 - __builtin_popcount(up34[s])); if (!s) break; } L0[al] = t; }
    for (int be = 0; be < 1024; be++) { uint64_t t = 0; for (int s = 31;; s = (s - 1) & 31) { t += 1ULL << (10 - __builtin_popcount(up12[s] | be)); if (!s) break; } U31[be] = t; }
    int N = 0, lo[6212], hi[6212];
    for (int lm = 0; lm < 1024; lm++) { int req = up23[lm], fr = 1023 ^ req; for (int sub = fr;; sub = (sub - 1) & fr) { lo[N] = lm; hi[N] = req | sub; N++; if (!sub) break; } }
    uint16_t *cnt = calloc(1 << 20, 2), *cnt2 = calloc(1 << 20, 2); int *touched = malloc(sizeof(int) * 2 * N);
    u128 best = 0; int ba = -1, bb = -1; uint64_t bsum = 0; int bcls = 0;
    for (int a = a0; a < N; a += ast) for (int b = 0; b < N; b++) {
        uint64_t sum = 0; int mc = 0, nt = 0;
        for (int u = 0; u < N; u++) {
            int ks = ((hi[a] & hi[u]) << 10) | (lo[b] | lo[u]), kt = ((hi[b] & hi[u]) << 10) | (lo[a] | lo[u]);
            sum += L0[hi[a] & hi[u]] * U31[lo[b] | lo[u]] * L0[hi[b] & hi[u]] * U31[lo[a] | lo[u]];
            if (!cnt[ks]++) touched[nt++] = ks; if (cnt[ks] > mc) mc = cnt[ks];
            if (!cnt2[kt]++) touched[nt++] = kt | (1 << 30); if (cnt2[kt] > mc) mc = cnt2[kt];
        }
        for (int i = 0; i < nt; i++) { int t = touched[i]; if (t >> 30) cnt2[t & 0xFFFFF] = 0; else cnt[t] = 0; }
        u128 bd = (u128)sum * mc;
        if (bd > best) { best = bd; ba = a; bb = b; bsum = sum; bcls = mc; }
    }
    pr(best); printf(" %d %d %llu %d\n", ba, bb, (unsigned long long)bsum, bcls);
    return 0;
}
