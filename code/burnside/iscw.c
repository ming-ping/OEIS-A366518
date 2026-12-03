// iscw.c -- weighted bipartite counter.
//   count = sum over S subset of L of  prod over R nodes r of (1 + #slots of r not killed by S)
// Each R node has 1 or 2 slots; slot (r,j) is killed if some chosen l in S is incident to it.
// Input: nL nR m, then m incidences 'l r j' (j in {0,1}), then an order of the nL left vertices.
// State = killed bits of the slots of active R nodes (2 bits per active node, 128-bit key).
// Input (stdin): n m, then m edges "u v" (0-based), then a vertex order (n ints).
// Output: count (decimal, 128-bit unsigned) and DP statistics on stderr.
// State = set of chosen vertices among the current frontier (processed vertices with
// unprocessed neighbours), stored as a 64-bit slot mask. Counts are unsigned __int128;
// an overflow guard aborts if any count could exceed 2^127.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef unsigned __int128 u128;
typedef struct { u128 key; u128 val; } Ent;
typedef struct { Ent *t; size_t cap, n; } Map;

static void map_init(Map *m, size_t cap) { m->cap = cap; m->n = 0; m->t = calloc(cap, sizeof(Ent)); for (size_t i = 0; i < cap; i++) m->t[i].key = ~(u128)0; }
static inline uint64_t hsh(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x; }
static void map_add(Map *m, u128 k, u128 v);
static void map_grow(Map *m) {
    Map nm; map_init(&nm, m->cap * 2);
    for (size_t i = 0; i < m->cap; i++) if (m->t[i].key != ~(u128)0) map_add(&nm, m->t[i].key, m->t[i].val);
    free(m->t); *m = nm;
}
static void map_add(Map *m, u128 k, u128 v) {
    if (2 * (m->n + 1) > m->cap) map_grow(m);
    size_t i = hsh((uint64_t)k ^ hsh((uint64_t)(k >> 64))) & (m->cap - 1);
    while (m->t[i].key != ~(u128)0 && m->t[i].key != k) i = (i + 1) & (m->cap - 1);
    if (m->t[i].key == ~(u128)0) { m->t[i].key = k; m->t[i].val = 0; m->n++; }
    u128 old = m->t[i].val; m->t[i].val += v;
    if (m->t[i].val < old || (m->t[i].val >> 127)) { fprintf(stderr, "overflow\n"); exit(3); }
}

static void print_u128(u128 x) {
    char buf[64]; int i = 63; buf[i] = 0;
    if (x == 0) { puts("0"); return; }
    while (x) { buf[--i] = '0' + (int)(x % 10); x /= 10; }
    puts(buf + i);
}

int main(void) {
    int nL, nR, m;
    if (scanf("%d %d %d", &nL, &nR, &m) != 3) return 1;
    int *il = malloc(sizeof(int) * m), *ir = malloc(sizeof(int) * m), *ij = malloc(sizeof(int) * m);
    for (int i = 0; i < m; i++) if (scanf("%d %d %d", &il[i], &ir[i], &ij[i]) != 3) return 1;
    int *ord = malloc(sizeof(int) * nL), *pos = malloc(sizeof(int) * nL);
    for (int i = 0; i < nL; i++) { if (scanf("%d", &ord[i]) != 1) return 1; pos[ord[i]] = i; }
    int *nslot = calloc(nR, sizeof(int)), *last = malloc(sizeof(int) * nR);
    for (int r = 0; r < nR; r++) last[r] = -1;
    int *deg = calloc(nL, sizeof(int));
    for (int i = 0; i < m; i++) { deg[il[i]]++; if (ij[i] + 1 > nslot[ir[i]]) nslot[ir[i]] = ij[i] + 1; if (pos[il[i]] > last[ir[i]]) last[ir[i]] = pos[il[i]]; }
    int **ar = malloc(sizeof(int *) * nL), **aj = malloc(sizeof(int *) * nL);
    for (int i = 0; i < nL; i++) { ar[i] = malloc(sizeof(int) * (deg[i] + 1)); aj[i] = malloc(sizeof(int) * (deg[i] + 1)); deg[i] = 0; }
    for (int i = 0; i < m; i++) { int l = il[i]; ar[l][deg[l]] = ir[i]; aj[l][deg[l]] = ij[i]; deg[l]++; }
    // R nodes never touched: weight 1 + nslots (all alive). Slot counts may be declared by a header line? we
    // read declared slot counts below.
    int *decl = malloc(sizeof(int) * nR);
    for (int r = 0; r < nR; r++) { if (scanf("%d", &decl[r]) != 1) return 1; }
    u128 base = 1;
    for (int r = 0; r < nR; r++) if (last[r] < 0) base *= (u128)(1 + decl[r]);
    int *slot = malloc(sizeof(int) * nR); for (int r = 0; r < nR; r++) slot[r] = -1;
    u128 freeslots = ~(u128)0; int width = 0, maxw = 0; size_t maxstates = 1;
    Map cur; map_init(&cur, 1 << 10); map_add(&cur, 0, 1);
    for (int i = 0; i < nL; i++) {
        int v = ord[i];
        u128 kill = 0;
        int fin[64], nf = 0;
        for (int j = 0; j < deg[v]; j++) {
            int r = ar[v][j];
            if (slot[r] < 0) {
                if (!freeslots) { fprintf(stderr, "frontier > 64 nodes\n"); return 2; }
                int s = 0; while (!((freeslots >> (2 * s)) & 1)) s++;
                freeslots &= ~((u128)3 << (2 * s)); slot[r] = s;
                if (++width > maxw) maxw = width;
            }
            kill |= (u128)1 << (2 * slot[r] + aj[v][j]);
            if (last[r] == i) { int dup = 0; for (int q = 0; q < nf; q++) if (fin[q] == r) dup = 1; if (!dup) fin[nf++] = r; }
        }
        Map nxt; map_init(&nxt, cur.cap);
        for (size_t k = 0; k < cur.cap; k++) {
            if (cur.t[k].key == ~(u128)0) continue;
            u128 st = cur.t[k].key, c = cur.t[k].val;
            for (int take = 0; take < 2; take++) {
                u128 s2 = take ? (st | kill) : st, c2 = c;
                for (int q = 0; q < nf; q++) {
                    int r = fin[q], sb = 2 * slot[r];
                    int killed = (int)((s2 >> sb) & 3);
                    int alive = decl[r] - __builtin_popcount(killed);
                    u128 w = (u128)(1 + alive);
                    if (c2 && w > (~(u128)0 >> 1) / c2) { fprintf(stderr, "overflow\n"); return 3; }
                    c2 *= w;
                    s2 &= ~((u128)3 << sb);
                }
                map_add(&nxt, s2, c2);
            }
        }
        free(cur.t); cur = nxt;
        if (cur.n > maxstates) maxstates = cur.n;
        for (int q = 0; q < nf; q++) { int r = fin[q]; freeslots |= (u128)3 << (2 * slot[r]); slot[r] = -1; width--; }
    }
    u128 tot = 0;
    for (size_t k = 0; k < cur.cap; k++) if (cur.t[k].key != ~(u128)0) tot += cur.t[k].val;
    if (base > 1 && tot > (~(u128)0 >> 1) / base) { fprintf(stderr, "overflow\n"); return 3; }
    tot *= base;
    fprintf(stderr, "nL=%d nR=%d m=%d maxwidth=%d maxstates=%zu\n", nL, nR, m, maxw, maxstates);
    print_u128(tot);
    return 0;
}
