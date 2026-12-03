// slc.c -- independent per-slice moments c_0..c_4 for the archive (my up-set formulation, my bit order).
//   c_mu(a,b,x,y) = sum_{i+j=mu} Tr(P_i P_j),  P(lambda) = K1 D K2 D,  D = diag(lambda^[u in B]),
//   K1[u,v] = L_x(hi_a&hi_u&hi_v) U_y(lo_b|lo_u|lo_v),  K2[v,u'] = L_x(hi_b&hi_v&hi_u') U_y(lo_a|lo_v|lo_u').
// stdin: n, n lines "lo hi inB"; K, K lines "ia ib x ytrue".  stdout: K lines "c0 c1 c2 c3 c4".
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
typedef unsigned __int128 u128;
static int S1[5], S2[10], S3[10], S4[5];
static uint64_t Lt[32][1024], Ut[32][1024];
static void pr(u128 x) { char b[64]; int i = 63; b[i] = 0; if (!x) { printf("0"); return; } while (x) { b[--i] = '0' + (int)(x % 10); x /= 10; } printf("%s", b + i); }
static void mm(int n, const uint64_t *A, const uint64_t *B, uint64_t *C, const int *mask, int want) { // C = A * diag([inB==want]) * B
    memset(C, 0, 8 * (size_t)n * n);
    for (int i = 0; i < n; i++) for (int t = 0; t < n; t++) { if (mask[t] != want) continue; uint64_t c = A[(size_t)i * n + t]; if (!c) continue; const uint64_t *b = B + (size_t)t * n; uint64_t *r = C + (size_t)i * n; for (int j = 0; j < n; j++) r[j] += c * b[j]; }
}
static u128 trp(int n, const uint64_t *A, const uint64_t *B, const int *mask, int want) { // Tr(A diag B diag'), diag on the trailing index of each
    u128 s = 0;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) s += (u128)A[(size_t)i * n + j] * B[(size_t)j * n + i];
    (void)mask; (void)want; return s;
}
int main(void) {
    int k = 0;
    for (int a = 0; a < 5; a++) S1[a] = 1 << a;
    for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) S2[k++] = (1 << a) | (1 << b);
    k = 0; for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) for (int c = b + 1; c < 5; c++) S3[k++] = (1 << a) | (1 << b) | (1 << c);
    k = 0; for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) for (int c = b + 1; c < 5; c++) for (int d = c + 1; d < 5; d++) S4[k++] = (1 << a) | (1 << b) | (1 << c) | (1 << d);
    int up12[32], up34[1024];
    for (int m = 0; m < 1024; m++) { int v = 0; for (int i = 0; i < 10; i++) if (m >> i & 1) for (int j = 0; j < 5; j++) if ((S3[i] & S4[j]) == S3[i]) v |= 1 << j; up34[m] = v; }
    for (int m = 0; m < 32; m++) { int u = 0; for (int i = 0; i < 5; i++) if (m >> i & 1) for (int j = 0; j < 10; j++) if ((S1[i] & S2[j]) == S1[i]) u |= 1 << j; up12[m] = u; }
    for (int x = 0; x < 32; x++) for (int al = 0; al < 1024; al++) { uint64_t t = 0; for (int s = al;; s = (s - 1) & al) { t += 1ULL << (5 - __builtin_popcount(up34[s] | x)); if (!s) break; } Lt[x][al] = t; }
    for (int y = 0; y < 32; y++) for (int be = 0; be < 1024; be++) { uint64_t t = 0; for (int s = y;; s = (s - 1) & y) { t += 1ULL << (10 - __builtin_popcount(up12[s] | be)); if (!s) break; } Ut[y][be] = t; }
    int n; if (scanf("%d", &n) != 1) return 1;
    int *lo = malloc(4 * n), *hi = malloc(4 * n), *inB = malloc(4 * n);
    for (int i = 0; i < n; i++) if (scanf("%d %d %d", &lo[i], &hi[i], &inB[i]) != 3) return 1;
    int *sid = malloc(4 * n), *tid = malloc(4 * n), *sa = malloc(4 * n), *sb = malloc(4 * n), *ta = malloc(4 * n), *tb = malloc(4 * n);
    int *key = malloc(sizeof(int) * (1 << 20)); for (int i = 0; i < (1 << 20); i++) key[i] = -1;
    size_t cap = (size_t)n * n;
    uint64_t *K1 = malloc(8 * cap), *K2 = malloc(8 * cap), *T[2] = {malloc(8 * cap), malloc(8 * cap)}, *R[2][2];
    uint32_t *Nb[2] = {malloc(4 * cap), malloc(4 * cap)};
    for (int w = 0; w < 2; w++) for (int bb = 0; bb < 2; bb++) R[w][bb] = malloc(8 * cap);
    int K; if (scanf("%d", &K) != 1) return 1;
    for (int kk = 0; kk < K; kk++) {
        int a, b, x, y; if (scanf("%d %d %d %d", &a, &b, &x, &y) != 4) return 1;
        // s-classes: K1[u,v] depends on u via (hi_a&hi_u, lo_b|lo_u); t-classes: K2[v,u'] via (hi_b&hi_u', lo_a|lo_u')
        int cs = 0, ct = 0;
        for (int u = 0; u < n; u++) { int h = hi[a] & hi[u], l = lo[b] | lo[u], k = (h << 10) | l; if (key[k] < 0) { key[k] = cs; sa[cs] = h; sb[cs] = l; cs++; } sid[u] = key[k]; }
        for (int p = 0; p < cs; p++) key[(sa[p] << 10) | sb[p]] = -1;
        for (int u = 0; u < n; u++) { int h = hi[b] & hi[u], l = lo[a] | lo[u], k = (h << 10) | l; if (key[k] < 0) { key[k] = ct; ta[ct] = h; tb[ct] = l; ct++; } tid[u] = key[k]; }
        for (int q = 0; q < ct; q++) key[(ta[q] << 10) | tb[q]] = -1;
        for (int bb = 0; bb < 2; bb++) memset(Nb[bb], 0, 4 * (size_t)cs * ct);
        for (int u = 0; u < n; u++) Nb[inB[u]][(size_t)sid[u] * ct + tid[u]]++;
        for (int p = 0; p < cs; p++) for (int v = 0; v < n; v++) K1[(size_t)p * n + v] = Lt[x][sa[p] & hi[v]] * Ut[y][sb[p] | lo[v]];
        for (int v = 0; v < n; v++) for (int q = 0; q < ct; q++) K2[(size_t)v * ct + q] = Lt[x][hi[v] & ta[q]] * Ut[y][lo[v] | tb[q]];
        // T_w[p,q] = sum_{v: inB(v)=w} K1[p,v] K2[v,q]
        for (int w = 0; w < 2; w++) memset(T[w], 0, 8 * (size_t)cs * ct);
        for (int p = 0; p < cs; p++) for (int v = 0; v < n; v++) {
            uint64_t c = K1[(size_t)p * n + v]; const uint64_t *k2 = K2 + (size_t)v * ct; uint64_t *t = T[inB[v]] + (size_t)p * ct;
            for (int q = 0; q < ct; q++) t[q] += c * k2[q];
        }
        // R_{w,b}[p,p'] = sum_q N_b[p,q] T_w[p',q]
        for (int w = 0; w < 2; w++) for (int bb = 0; bb < 2; bb++)
            for (int p = 0; p < cs; p++) { const uint32_t *nr = Nb[bb] + (size_t)p * ct;
                for (int p2 = 0; p2 < cs; p2++) { const uint64_t *tr = T[w] + (size_t)p2 * ct; uint64_t acc = 0;
                    for (int q = 0; q < ct; q++) acc += nr[q] * tr[q];
                    R[w][bb][(size_t)p * cs + p2] = acc; } }
        // c_mu = sum_{w1+w2+b+b'=mu} Tr(R_{w2,b} R_{w1,b'})  (192-bit totals)
        u128 c[5] = {0, 0, 0, 0, 0}; uint64_t ch[5] = {0, 0, 0, 0, 0};
        for (int p = 0; p < cs; p++) {
            u128 r[5] = {0, 0, 0, 0, 0};
            for (int p2 = 0; p2 < cs; p2++) {
                size_t e = (size_t)p * cs + p2, f = (size_t)p2 * cs + p;
                for (int w2 = 0; w2 < 2; w2++) for (int b1 = 0; b1 < 2; b1++) { uint64_t A = R[w2][b1][e]; if (!A) continue;
                    for (int w1 = 0; w1 < 2; w1++) for (int b2 = 0; b2 < 2; b2++) r[w1 + w2 + b1 + b2] += (u128)A * R[w1][b2][f]; }
            }
            for (int m = 0; m < 5; m++) { u128 o = c[m]; c[m] += r[m]; if (c[m] < o) ch[m]++; }
        }
        // Tr(G0) = sum_{u,v not in B} K1[v,u] K2[u,v] = sum_{p,q} N_0[p,q] T_0[p,q]
        u128 g0 = 0;
        for (size_t e = 0; e < (size_t)cs * ct; e++) g0 += (u128)Nb[0][e] * T[0][e];
        for (int m = 0; m < 5; m++) { printf("%llu:", (unsigned long long)ch[m]); pr(c[m]); putchar(' '); }
        printf("0:"); pr(g0); putchar('\n');
        fflush(stdout);
    }
    return 0;
}
