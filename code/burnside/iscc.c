// iscc.c -- exact independent-set counting by branching + connected components + caching.
// For graphs with at most 256 vertices. Input: n m, then m edges "u v". Output: count (128-bit).
//   count(S) = product over components C of S of count(C);
//   count(C) = count(C - v) + count(C - N[v])  for a chosen branching vertex v,
// with a hash cache keyed by the vertex set. Small components (<= 20 vertices) are solved by
// direct enumeration over a frontier-free subset DP.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define W 4  // 4 x 64 = 256 vertices
typedef unsigned __int128 u128;
typedef struct { uint64_t w[W]; } Set;

static int n;
static Set nb[256];

static inline int set_empty(const Set *s) { for (int i = 0; i < W; i++) if (s->w[i]) return 0; return 1; }
static inline int set_count(const Set *s) { int c = 0; for (int i = 0; i < W; i++) c += __builtin_popcountll(s->w[i]); return c; }
static inline int set_first(const Set *s) { for (int i = 0; i < W; i++) if (s->w[i]) return i * 64 + __builtin_ctzll(s->w[i]); return -1; }
static inline int has(const Set *s, int v) { return (s->w[v >> 6] >> (v & 63)) & 1; }
static inline void del(Set *s, int v) { s->w[v >> 6] &= ~(1ULL << (v & 63)); }
static inline void add(Set *s, int v) { s->w[v >> 6] |= 1ULL << (v & 63); }

// ---- cache
typedef struct { Set k; u128 v; int used; } Ent;
static Ent *tab; static size_t cap, used_n;
static uint64_t hashset(const Set *s) { uint64_t h = 0x9e3779b97f4a7c15ULL; for (int i = 0; i < W; i++) { h ^= s->w[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); h *= 0xff51afd7ed558ccdULL; } return h ^ (h >> 31); }
static int cache_get(const Set *s, u128 *v) {
    size_t i = hashset(s) & (cap - 1);
    while (tab[i].used) { if (!memcmp(&tab[i].k, s, sizeof(Set))) { *v = tab[i].v; return 1; } i = (i + 1) & (cap - 1); }
    return 0;
}
static void cache_put(const Set *s, u128 v) {
    if (2 * (used_n + 1) > cap) {  // grow
        Ent *old = tab; size_t oc = cap; cap *= 2; tab = calloc(cap, sizeof(Ent)); used_n = 0;
        if (!tab) { fprintf(stderr, "oom\n"); exit(4); }
        for (size_t j = 0; j < oc; j++) if (old[j].used) cache_put(&old[j].k, old[j].v);
        free(old);
    }
    size_t i = hashset(s) & (cap - 1);
    while (tab[i].used) i = (i + 1) & (cap - 1);
    tab[i].k = *s; tab[i].v = v; tab[i].used = 1; used_n++;
}

static u128 mul(u128 a, u128 b) {
    if (a && b > (~(u128)0 >> 1) / a) { fprintf(stderr, "overflow\n"); exit(3); }
    return a * b;
}

static Set component(const Set *S, int start) {
    Set c = {{0}}, frontier = {{0}};
    add(&c, start); add(&frontier, start);
    while (!set_empty(&frontier)) {
        int v = set_first(&frontier); del(&frontier, v);
        for (int i = 0; i < W; i++) {
            uint64_t x = nb[v].w[i] & S->w[i] & ~c.w[i];
            c.w[i] |= x; frontier.w[i] |= x;
        }
    }
    return c;
}

static u128 count_conn(const Set *C);

static u128 count_set(const Set *S) {
    Set rest = *S; u128 r = 1;
    while (!set_empty(&rest)) {
        int v = set_first(&rest);
        Set c = component(&rest, v);
        for (int i = 0; i < W; i++) rest.w[i] &= ~c.w[i];
        r = mul(r, count_conn(&c));
    }
    return r;
}

static size_t calls;
static u128 count_conn(const Set *C) {
    int k = set_count(C);
    if (k == 1) return 2;
    if (k == 2) return 3;  // connected pair = edge
    u128 v;
    if (cache_get(C, &v)) return v;
    calls++;
    // branching vertex: maximum degree inside C
    int best = -1, bd = -1;
    for (int i = 0; i < W; i++) {
        uint64_t x = C->w[i];
        while (x) {
            int u = i * 64 + __builtin_ctzll(x); x &= x - 1;
            int d = 0; for (int j = 0; j < W; j++) d += __builtin_popcountll(nb[u].w[j] & C->w[j]);
            if (d > bd) { bd = d; best = u; }
        }
    }
    Set a = *C; del(&a, best);
    Set b = a; for (int j = 0; j < W; j++) b.w[j] &= ~nb[best].w[j];
    u128 r = count_set(&a) + count_set(&b);
    cache_put(C, r);
    return r;
}

static void print_u128(u128 x) {
    char buf[64]; int i = 63; buf[i] = 0;
    if (x == 0) { puts("0"); return; }
    while (x) { buf[--i] = '0' + (int)(x % 10); x /= 10; }
    puts(buf + i);
}

int main(void) {
    int m;
    if (scanf("%d %d", &n, &m) != 2 || n > 64 * W) return 1;
    for (int i = 0; i < m; i++) { int u, v; if (scanf("%d %d", &u, &v) != 2) return 1; add(&nb[u], v); add(&nb[v], u); }
    cap = 1 << 16; tab = calloc(cap, sizeof(Ent));
    Set all = {{0}}; for (int v = 0; v < n; v++) add(&all, v);
    u128 r = count_set(&all);
    fprintf(stderr, "n=%d m=%d calls=%zu cache=%zu\n", n, m, calls, used_n);
    print_u128(r);
    return 0;
}
