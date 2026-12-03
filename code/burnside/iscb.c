// iscb.c -- bipartite variant: count = sum_{S subset L} 2^{#R vertices with no neighbour in S}.
// Input: nL nR m, edges 'l r' (l in [0,nL), r in [0,nR)), then an order of the nL left vertices.
// State = set of 'killed' active right vertices (64-bit slot mask).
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
typedef struct { uint64_t key; u128 val; } Ent;
typedef struct { Ent *t; size_t cap, n; } Map;

static void map_init(Map *m, size_t cap) { m->cap = cap; m->n = 0; m->t = calloc(cap, sizeof(Ent)); for (size_t i = 0; i < cap; i++) m->t[i].key = UINT64_MAX; }
static inline uint64_t hsh(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x; }
static void map_add(Map *m, uint64_t k, u128 v);
static void map_grow(Map *m) {
    Map nm; map_init(&nm, m->cap * 2);
    for (size_t i = 0; i < m->cap; i++) if (m->t[i].key != UINT64_MAX) map_add(&nm, m->t[i].key, m->t[i].val);
    free(m->t); *m = nm;
}
static void map_add(Map *m, uint64_t k, u128 v) {
    if (2 * (m->n + 1) > m->cap) map_grow(m);
    size_t i = hsh(k) & (m->cap - 1);
    while (m->t[i].key != UINT64_MAX && m->t[i].key != k) i = (i + 1) & (m->cap - 1);
    if (m->t[i].key == UINT64_MAX) { m->t[i].key = k; m->t[i].val = 0; m->n++; }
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
    int *eu = malloc(sizeof(int) * m), *ev = malloc(sizeof(int) * m);
    for (int i = 0; i < m; i++) if (scanf("%d %d", &eu[i], &ev[i]) != 2) return 1;
    int *ord = malloc(sizeof(int) * nL), *pos = malloc(sizeof(int) * nL);
    for (int i = 0; i < nL; i++) { if (scanf("%d", &ord[i]) != 1) return 1; pos[ord[i]] = i; }
    int *deg = calloc(nL, sizeof(int)), *first = malloc(sizeof(int) * nR), *last = malloc(sizeof(int) * nR);
    for (int r = 0; r < nR; r++) { first[r] = nL; last[r] = -1; }
    for (int i = 0; i < m; i++) { deg[eu[i]]++; int p = pos[eu[i]]; if (p < first[ev[i]]) first[ev[i]] = p; if (p > last[ev[i]]) last[ev[i]] = p; }
    int **adj = malloc(sizeof(int *) * nL);
    for (int i = 0; i < nL; i++) { adj[i] = malloc(sizeof(int) * (deg[i] + 1)); deg[i] = 0; }
    for (int i = 0; i < m; i++) adj[eu[i]][deg[eu[i]]++] = ev[i];
    int isolated = 0; for (int r = 0; r < nR; r++) if (last[r] < 0) isolated++;
    int *slot = malloc(sizeof(int) * nR); for (int r = 0; r < nR; r++) slot[r] = -1;
    uint64_t freeslots = ~0ULL; int width = 0, maxw = 0; size_t maxstates = 1;
    Map cur; map_init(&cur, 1 << 10); map_add(&cur, 0, 1);
    for (int i = 0; i < nL; i++) {
        int v = ord[i];
        uint64_t nb = 0, fin = 0;
        for (int j = 0; j < deg[v]; j++) {
            int r = adj[v][j];
            if (slot[r] < 0) {
                if (!freeslots) { fprintf(stderr, "frontier > 64\n"); return 2; }
                int s = __builtin_ctzll(freeslots); freeslots &= ~(1ULL << s); slot[r] = s;
                if (++width > maxw) maxw = width;
            }
            nb |= 1ULL << slot[r];
            if (last[r] == i) fin |= 1ULL << slot[r];
        }
        Map nxt; map_init(&nxt, cur.cap);
        for (size_t k = 0; k < cur.cap; k++) {
            if (cur.t[k].key == UINT64_MAX) continue;
            uint64_t st = cur.t[k].key; u128 c = cur.t[k].val;
            for (int take = 0; take < 2; take++) {
                uint64_t s2 = take ? (st | nb) : st;
                int freebits = __builtin_popcountll(fin & ~s2);  // finished right vertices not killed
                u128 c2 = c << freebits;
                if ((c2 >> freebits) != c) { fprintf(stderr, "overflow\n"); return 3; }
                map_add(&nxt, s2 & ~fin, c2);
            }
        }
        free(cur.t); cur = nxt;
        if (cur.n > maxstates) maxstates = cur.n;
        for (int j = 0; j < deg[v]; j++) { int r = adj[v][j]; if (last[r] == i && slot[r] >= 0) { freeslots |= 1ULL << slot[r]; slot[r] = -1; width--; } }
    }
    u128 tot = 0;
    for (size_t k = 0; k < cur.cap; k++) if (cur.t[k].key != UINT64_MAX) tot += cur.t[k].val;
    if (isolated >= 127 || (tot >> (127 - isolated))) { fprintf(stderr, "overflow\n"); return 3; }
    tot <<= isolated;
    fprintf(stderr, "nL=%d nR=%d m=%d maxwidth=%d maxstates=%zu\n", nL, nR, m, maxw, maxstates);
    print_u128(tot);
    return 0;
}
