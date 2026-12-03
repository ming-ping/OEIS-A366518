// twc.c -- twisted trace at n = 9 (B4 x B5 split), see twist_trace.py for the derivation.
// stdin:  N, then N lines "Pmask Qmask" (J(5;2,3) states: P over the 10 2-subsets, Q over the 10 3-subsets)
//         then N lines "sigma(s)" (index of the twisted image state)
//         then 4 x 3 entries "var primed" (which representative fibre, and whether its image is used,
//         for each singleton i and each of the 3 middle fibres containing i)
//         then K, then K lines "rep weight" (representatives of the first variable, with orbit weights)
// stdout: the partial sum  sum_rep weight * sum_x w_x sum_{v1,v2} prod_i L_x(alpha_i)
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
typedef unsigned __int128 u128;

static int sub2[10], sub3[10], sub4[5];
static uint32_t Ltab[32][1024];

static void print_u128(u128 x) {
    char buf[64]; int i = 63; buf[i] = 0;
    if (x == 0) { puts("0"); return; }
    while (x) { buf[--i] = '0' + (int)(x % 10); x /= 10; }
    puts(buf + i);
}

int main(void) {
    int k2 = 0, k3 = 0, k4 = 0;
    for (int s = 0; s < 32; s++) {  // lexicographic order of combinations(range(5), k)
        (void)s;
    }
    // generate in itertools.combinations order
    for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) sub2[k2++] = (1 << a) | (1 << b);
    for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) for (int c = b + 1; c < 5; c++) sub3[k3++] = (1 << a) | (1 << b) | (1 << c);
    for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) for (int c = b + 1; c < 5; c++) for (int d = c + 1; d < 5; d++) sub4[k4++] = (1 << a) | (1 << b) | (1 << c) | (1 << d);
    // L_x(alpha) = sum_{Pi subset alpha (3-subsets)} 2^{#4-subsets q not in x and not above any p in Pi}
    for (int x = 0; x < 32; x++)
        for (int al = 0; al < 1024; al++) {
            uint32_t tot = 0;
            for (int pm = al;; pm = (pm - 1) & al) {
                int fr = 0;
                for (int j = 0; j < 5; j++) {
                    if (x >> j & 1) continue;
                    int above = 0;
                    for (int i = 0; i < 10; i++) if ((pm >> i & 1) && (sub3[i] & sub4[j]) == sub3[i]) { above = 1; break; }
                    if (!above) fr++;
                }
                tot += 1u << fr;
                if (pm == 0) break;
            }
            Ltab[x][al] = tot;
        }
    int N; if (scanf("%d", &N) != 1) return 1;
    int *Pm = malloc(sizeof(int) * N), *Qm = malloc(sizeof(int) * N), *sg = malloc(sizeof(int) * N);
    for (int i = 0; i < N; i++) if (scanf("%d %d", &Pm[i], &Qm[i]) != 2) return 1;
    for (int i = 0; i < N; i++) if (scanf("%d", &sg[i]) != 1) return 1;
    int spec[4][3][2];
    for (int i = 0; i < 4; i++) for (int k = 0; k < 3; k++) if (scanf("%d %d", &spec[i][k][0], &spec[i][k][1]) != 2) return 1;
    uint16_t *h = malloc(sizeof(uint16_t) * N), *hp = malloc(sizeof(uint16_t) * N);
    for (int i = 0; i < N; i++) { h[i] = (~Qm[i]) & 1023; }
    for (int i = 0; i < N; i++) { hp[i] = h[sg[i]]; }
    int K; if (scanf("%d", &K) != 1) return 1;
    u128 total = 0;
    for (int kk = 0; kk < K; kk++) {
        int rep; long long wt;
        if (scanf("%d %lld", &rep, &wt) != 2) return 1;
        u128 sub = 0;
        for (int x = 0; x < 32; x++) {
            uint32_t wx = (x == 0) ? 2 : 1;  // the 5-set B may be added iff no 4-set chosen in fibre {}
            const uint32_t *Lx = Ltab[x];
            u128 sx = 0;
            for (int v1 = 0; v1 < N; v1++) {
                uint64_t acc = 0;
                int part[4], use2[4][2];  // partial masks from vars 0,1; var-2 usage (h, hp)
                int vv01[2] = {rep, v1};
                for (int i = 0; i < 4; i++) {
                    int a = 1023; use2[i][0] = use2[i][1] = 0;
                    for (int k = 0; k < 3; k++) {
                        int var = spec[i][k][0], pr = spec[i][k][1];
                        if (var == 2) { use2[i][pr] = 1; continue; }
                        int v = vv01[var];
                        a &= pr ? hp[v] : h[v];
                    }
                    part[i] = a;
                }
                for (int v2 = 0; v2 < N; v2++) {
                    uint64_t prod = 1;
                    int hv = h[v2], hpv = hp[v2];
                    for (int i = 0; i < 4; i++) {
                        int a = part[i];
                        if (use2[i][0]) a &= hv;
                        if (use2[i][1]) a &= hpv;
                        prod *= Lx[a];
                    }
                    acc += prod;
                }
                sx += acc;
            }
            sub += sx * wx;
        }
        total += sub * (u128)wt;
    }
    print_u128(total);
    return 0;
}
