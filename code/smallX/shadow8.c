// shadow.c -- histogram of |up-shadow(X)| over ALL r-subsets X of the 126 4-sets of [9], r <= 6, no symmetry.
// args: proc nproc ; first index i0 runs over i0 = proc (mod nproc).  Output: lines "r s count".
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#ifndef RMAX
#define RMAX 8
#endif
static int up[126][5], cnt[126], cov;
static uint64_t H[9][127];
static void rec(int start, int depth) {
    H[depth][cov]++;
    if (depth == RMAX) return;
    for (int i = start; i < 126; i++) {
        for (int j = 0; j < 5; j++) if (cnt[up[i][j]]++ == 0) cov++;
        rec(i + 1, depth + 1);
        for (int j = 0; j < 5; j++) if (--cnt[up[i][j]] == 0) cov--;
    }
}
int main(int argc, char **argv) {
    int proc = atoi(argv[1]), np = atoi(argv[2]);
    int f4[126], f5[126], n4 = 0, n5 = 0;
    for (int m = 0; m < 512; m++) { int c = __builtin_popcount(m); if (c == 4) f4[n4++] = m; if (c == 5) f5[n5++] = m; }
    for (int i = 0; i < 126; i++) { int k = 0; for (int j = 0; j < 126; j++) if ((f4[i] & f5[j]) == f4[i]) up[i][k++] = j; }
    for (int i0 = proc; i0 < 126; i0 += np) {
        for (int j = 0; j < 5; j++) if (cnt[up[i0][j]]++ == 0) cov++;
        rec(i0 + 1, 1);
        for (int j = 0; j < 5; j++) if (--cnt[up[i0][j]] == 0) cov--;
    }
    for (int r = 1; r <= RMAX; r++) for (int s = 0; s <= 126; s++) if (H[r][s]) printf("%d %d %llu\n", r, s, (unsigned long long)H[r][s]);
    return 0;
}
