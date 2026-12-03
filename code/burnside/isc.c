// isc.c -- exact count of independent sets of a graph by frontier dynamic programming.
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
    int n, m;
    if (scanf("%d %d", &n, &m) != 2) return 1;
    int *eu = malloc(sizeof(int) * m), *ev = malloc(sizeof(int) * m);
    for (int i = 0; i < m; i++) if (scanf("%d %d", &eu[i], &ev[i]) != 2) return 1;
    int *ord = malloc(sizeof(int) * n), *pos = malloc(sizeof(int) * n);
    for (int i = 0; i < n; i++) { if (scanf("%d", &ord[i]) != 1) return 1; pos[ord[i]] = i; }
    // adjacency lists
    int *deg = calloc(n, sizeof(int));
    for (int i = 0; i < m; i++) { deg[eu[i]]++; deg[ev[i]]++; }
    int **adj = malloc(sizeof(int *) * n);
    for (int i = 0; i < n; i++) { adj[i] = malloc(sizeof(int) * (deg[i] + 1)); deg[i] = 0; }
    for (int i = 0; i < m; i++) { adj[eu[i]][deg[eu[i]]++] = ev[i]; adj[ev[i]][deg[ev[i]]++] = eu[i]; }
    int *last = malloc(sizeof(int) * n);  // last position at which vertex is needed
    for (int v = 0; v < n; v++) { last[v] = pos[v]; for (int j = 0; j < deg[v]; j++) if (pos[adj[v][j]] > last[v]) last[v] = pos[adj[v][j]]; }
    int *slot = malloc(sizeof(int) * n); for (int v = 0; v < n; v++) slot[v] = -1;
    uint64_t freeslots = ~0ULL; int maxw = 0, width = 0;
    Map cur; map_init(&cur, 1 << 10); map_add(&cur, 0, 1);
    size_t maxstates = 1;
    for (int i = 0; i < n; i++) {
        int v = ord[i];
        if (!freeslots) { fprintf(stderr, "frontier > 64\n"); return 2; }
        int s = __builtin_ctzll(freeslots); freeslots &= ~(1ULL << s); slot[v] = s; width++;
        if (width > maxw) maxw = width;
        uint64_t nbmask = 0;  // chosen earlier neighbours that are still in the frontier
        for (int j = 0; j < deg[v]; j++) { int u = adj[v][j]; if (pos[u] < i) nbmask |= 1ULL << slot[u]; }
        // vertices leaving the frontier after this step
        uint64_t drop = 0;
        if (last[v] == i) drop |= 1ULL << s;
        for (int j = 0; j < deg[v]; j++) { int u = adj[v][j]; if (pos[u] < i && last[u] == i) drop |= 1ULL << slot[u]; }
        Map nxt; map_init(&nxt, cur.cap);
        for (size_t k = 0; k < cur.cap; k++) {
            if (cur.t[k].key == UINT64_MAX) continue;
            uint64_t st = cur.t[k].key; u128 c = cur.t[k].val;
            map_add(&nxt, st & ~drop, c);                         // v excluded
            if (!(st & nbmask)) map_add(&nxt, (st | (1ULL << s)) & ~drop, c);  // v included
        }
        free(cur.t); cur = nxt;
        if (cur.n > maxstates) maxstates = cur.n;
        for (int b = 0; b < 64; b++) if (drop >> b & 1) { freeslots |= 1ULL << b; width--; }
    }
    u128 tot = 0;
    for (size_t k = 0; k < cur.cap; k++) if (cur.t[k].key != UINT64_MAX) tot += cur.t[k].val;
    fprintf(stderr, "n=%d m=%d maxwidth=%d maxstates=%zu\n", n, m, maxw, maxstates);
    print_u128(tot);
    return 0;
}
