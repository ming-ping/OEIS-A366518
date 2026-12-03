// tp.c -- Fix of a transposition at n = 9 (see transp_trace.py).  stdin: K, then K lines
// "lo1 hi1 lo2 hi2 weight" (S5-orbit representatives of (u1,u2) in up-set form).  Output: partial sum.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
typedef unsigned __int128 u128;
static int S1[5], S2[10], S3[10], S4[5];
static uint64_t Lt[32][1024], Ut[32][1024];
static void print_u128(u128 x) { char b[64]; int i = 63; b[i] = 0; if (!x) { puts("0"); return; } while (x) { b[--i] = '0' + (int)(x % 10); x /= 10; } puts(b + i); }
int main(void) {
    int k = 0;
    for (int a = 0; a < 5; a++) S1[a] = 1 << a;
    for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) S2[k++] = (1 << a) | (1 << b);
    k = 0; for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) for (int c = b + 1; c < 5; c++) S3[k++] = (1 << a) | (1 << b) | (1 << c);
    k = 0; for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) for (int c = b + 1; c < 5; c++) for (int d = c + 1; d < 5; d++) S4[k++] = (1 << a) | (1 << b) | (1 << c) | (1 << d);
    int up23[1024], up12[32], up34[1024];
    for (int m = 0; m < 1024; m++) { int u = 0, v = 0; for (int i = 0; i < 10; i++) if (m >> i & 1) { for (int j = 0; j < 10; j++) if ((S2[i] & S3[j]) == S2[i]) u |= 1 << j; for (int j = 0; j < 5; j++) if ((S3[i] & S4[j]) == S3[i]) v |= 1 << j; } up23[m] = u; up34[m] = v; }
    for (int m = 0; m < 32; m++) { int u = 0; for (int i = 0; i < 5; i++) if (m >> i & 1) for (int j = 0; j < 10; j++) if ((S1[i] & S2[j]) == S1[i]) u |= 1 << j; up12[m] = u; }
    // L_x(alpha) = sum_{lo subset alpha} 2^{5 - |up34(lo) | x|};  U_yt(beta) = sum_{lo subset yt} 2^{10 - |up12(lo) | beta|}
    for (int x = 0; x < 32; x++) for (int al = 0; al < 1024; al++) { uint64_t t = 0; for (int s = al;; s = (s - 1) & al) { t += 1ULL << (5 - __builtin_popcount(up34[s] | x)); if (!s) break; } Lt[x][al] = t; }
    for (int y = 0; y < 32; y++) for (int be = 0; be < 1024; be++) { uint64_t t = 0; for (int s = y;; s = (s - 1) & y) { t += 1ULL << (10 - __builtin_popcount(up12[s] | be)); if (!s) break; } Ut[y][be] = t; }
    int N = 0, lo[6212], hi[6212];
    for (int lm = 0; lm < 1024; lm++) { int req = up23[lm], fr = 1023 ^ req; for (int sub = fr;; sub = (sub - 1) & fr) { lo[N] = lm; hi[N] = req | sub; N++; if (!sub) break; } }
    int K; if (scanf("%d", &K) != 1) return 1;
    u128 total = 0;
    static uint64_t P[32][32], Q[32][32];
    for (int kk = 0; kk < K; kk++) {
        int l1, h1, l2, h2; long long w;
        if (scanf("%d %d %d %d %lld", &l1, &h1, &l2, &h2, &w) != 5) return 1;
        for (int x = 0; x < 32; x++) for (int y = 0; y < 32; y++) P[x][y] = Q[x][y] = 0;
        int m = h1 & h2, M = l1 | l2;
        for (int a = 0; a < N; a++) {
            uint64_t Lp[32], Up[32], Lq[32], Uq[32];
            for (int x = 0; x < 32; x++) { Lp[x] = Lt[x][hi[a] & m]; Lq[x] = Lt[x][hi[a] & h1] * Lt[x][hi[a] & h2]; }
            for (int y = 0; y < 32; y++) { Up[y] = Ut[y][lo[a] | l1] * Ut[y][lo[a] | l2]; Uq[y] = Ut[y][lo[a] | M]; }
            for (int x = 0; x < 32; x++) for (int y = 0; y < 32; y++) { P[x][y] += Lp[x] * Up[y]; Q[x][y] += Lq[x] * Uq[y]; }
        }
        u128 s = 0;
        for (int x = 0; x < 32; x++) for (int y = 0; y < 32; y++) {
            uint64_t ww = (x == 0 ? 2 : 1) * (y == 31 ? 2 : 1);
            s += (u128)P[x][y] * Q[x][y] * ww;
        }
        total += s * (u128)w;
    }
    print_u128(total);
    return 0;
}
