/*
 * lut_bench.c - Step 0.4: per-kernel latency micro-benchmark for the latency look-up table.
 *
 * Measures the single-token (decode) kernels a llama2.c-style runtime executes, at the
 * bit-widths the compression search can choose. Weight-quantized kernels follow runq.c:
 * group-wise symmetric quantization (group = GS), activations quantized to int8 per group,
 * int32 accumulation per group, float scale per group. INT4 / INT3 weights are bit-packed and
 * unpacked inside the inner loop, so the unpack cost is part of the measurement.
 *
 * stdin : one kernel per line   "<op> <bits> <a> <b> <c>"
 *     matvec    bits K N 0        y[N] = W[N,K] x[K]            bits: 32 8 4 3
 *     rmsnorm   32   D 0 0
 *     rope      32   D HD 0       rotate q and k (D values each), head dim HD
 *     swiglu    32   H 0 0        silu(a) * b over H values
 *     attention kvb  NH HD CTX    NH heads, head dim HD, CTX cached positions, KV in kvb bits (32 8 4)
 *     embed     bits V D 0        dequantize one row of a V x D table
 *   k-means weight clustering (bits = index bits: 4 -> 16 centroids, 3 -> 8; one codebook per matrix):
 *     cmatvec   bits K N 0        unpack index, look up centroid, multiply-add in float
 *     lmatvec   bits K N 0        build T[i][c] = x_i * C[c] once, then rows only look up and add
 *     lmatvec2  4    K N 0        byte table T2[p][byte] = x_2p*C[lo] + x_2p+1*C[hi]: K/2 lookups per row
 *     cembed    bits V D 0        one embedding row from indices + codebook
 * stdout: CSV  op,bits,a,b,c,median_us,min_us,calls_per_repeat
 *
 * Build:  gcc -O3 -march=native -o lut_bench lut_bench.c -lm      (Linux / Raspberry Pi / Kaggle)
 *         zig cc -O3 -march=native -o lut_bench.exe lut_bench.c   (Windows)
 * The kernels are plain portable C; for the ESP32-S3 the same file builds as an ESP-IDF
 * component (ESP_PLATFORM selects esp_timer as the clock).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef GS
#define GS 32
#endif
#define REPEATS 7
#define MIN_REPEAT_US 10000.0

#if defined(ESP_PLATFORM)
#include "esp_timer.h"
static double now_us(void) { return (double)esp_timer_get_time(); }
#elif defined(_WIN32)
#include <windows.h>
static double now_us(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1e6 / (double)f.QuadPart;
}
#else
#include <time.h>
static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
#endif

static volatile float g_sink;
static uint32_t rng_state = 12345u;
static float frand(void) {  /* xorshift, uniform in [-1, 1) */
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return (float)(rng_state >> 8) / 8388608.0f - 1.0f;
}
static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "out of memory (%zu bytes)\n", n); exit(1); }
    return p;
}

/* ------------------------------------------------------------------ quantization helpers */
static void quantize_act(const float *x, int8_t *q, float *s, int n) {  /* int8 per group */
    for (int g = 0; g < n / GS; g++) {
        float m = 0.f;
        for (int i = 0; i < GS; i++) { float a = fabsf(x[g * GS + i]); if (a > m) m = a; }
        float sc = m / 127.f; s[g] = sc;
        float inv = sc > 0 ? 1.f / sc : 0.f;
        for (int i = 0; i < GS; i++) q[g * GS + i] = (int8_t)roundf(x[g * GS + i] * inv);
    }
}
/* packed size in bytes of n weights at `bits` bits */
static size_t packed_bytes(size_t n, int bits) {
    return bits == 8 ? n : bits == 4 ? n / 2 : bits == 3 ? n / 8 * 3 : n * 4;
}
/* unpack one group (GS values) of 4-bit / 3-bit weights to int8 */
static inline void unpack4(const uint8_t *p, int8_t *o) {
    for (int i = 0; i < GS / 2; i++) { o[2 * i] = (int8_t)(p[i] & 15) - 8; o[2 * i + 1] = (int8_t)(p[i] >> 4) - 8; }
}
static inline void unpack3(const uint8_t *p, int8_t *o) {  /* 8 values in 3 bytes */
    for (int i = 0; i < GS / 8; i++) {
        uint32_t v = p[3 * i] | (p[3 * i + 1] << 8) | ((uint32_t)p[3 * i + 2] << 16);
        for (int j = 0; j < 8; j++) o[8 * i + j] = (int8_t)((v >> (3 * j)) & 7) - 4;
    }
}

/* ------------------------------------------------------------------ kernels */
typedef struct {
    int op, bits, a, b, c;
    float *x, *y, *wf, *ws, *xs, *k32, *v32, *att, *ks, *vs;
    int8_t *xq;
    uint8_t *wq, *kq, *vq;
    float *cb, *tbl;  /* codebook, lookup table */
} Kernel;

enum { MATVEC, RMSNORM, ROPE, SWIGLU, ATTENTION, EMBED, CMATVEC, LMATVEC, LMATVEC2, CEMBED };

static void k_matvec(Kernel *k) {
    int K = k->a, N = k->b, G = K / GS;
    if (k->bits == 32) {
        for (int n = 0; n < N; n++) {
            const float *w = k->wf + (size_t)n * K;
            float acc = 0.f;
            for (int i = 0; i < K; i++) acc += w[i] * k->x[i];
            k->y[n] = acc;
        }
        return;
    }
    quantize_act(k->x, k->xq, k->xs, K);
    size_t row_bytes = packed_bytes(K, k->bits), grp_bytes = packed_bytes(GS, k->bits);
    int8_t tmp[GS];
    for (int n = 0; n < N; n++) {
        const uint8_t *row = k->wq + (size_t)n * row_bytes;
        const float *sw = k->ws + (size_t)n * G;
        float acc = 0.f;
        for (int g = 0; g < G; g++) {
            const int8_t *xg = k->xq + g * GS;
            const int8_t *wg;
            if (k->bits == 8) wg = (const int8_t *)(row + g * grp_bytes);
            else { if (k->bits == 4) unpack4(row + g * grp_bytes, tmp); else unpack3(row + g * grp_bytes, tmp); wg = tmp; }
            int32_t d = 0;
            for (int i = 0; i < GS; i++) d += (int32_t)xg[i] * (int32_t)wg[i];
            acc += (float)d * sw[g] * k->xs[g];
        }
        k->y[n] = acc;
    }
}

static void k_rmsnorm(Kernel *k) {
    int D = k->a; float ss = 0.f;
    for (int i = 0; i < D; i++) ss += k->x[i] * k->x[i];
    ss = 1.f / sqrtf(ss / D + 1e-5f);
    for (int i = 0; i < D; i++) k->y[i] = k->wf[i] * (ss * k->x[i]);
}

static void k_rope(Kernel *k) {  /* as run.c: pos-dependent angles, q and k */
    int D = k->a, HD = k->b, pos = 77;
    for (int i = 0; i < D; i += 2) {
        float freq = 1.0f / powf(10000.0f, (float)(i % HD) / (float)HD);
        float val = pos * freq, fcr = cosf(val), fci = sinf(val);
        for (int v = 0; v < 2; v++) {
            float *vec = v == 0 ? k->x : k->y;
            float v0 = vec[i], v1 = vec[i + 1];
            vec[i] = v0 * fcr - v1 * fci; vec[i + 1] = v0 * fci + v1 * fcr;
        }
    }
}

static void k_swiglu(Kernel *k) {
    for (int i = 0; i < k->a; i++) { float v = k->x[i]; k->y[i] = v / (1.f + expf(-v)) * k->wf[i]; }
}

static void k_attention(Kernel *k) {  /* one decode step over CTX cached keys / values */
    int NH = k->a, HD = k->b, T = k->c, kvd = NH * HD, kvb = k->bits;
    float scale = 1.f / sqrtf((float)HD);
    for (int h = 0; h < NH; h++) {
        const float *q = k->x + h * HD;
        float *att = k->att + (size_t)h * T, mx = -1e30f;
        for (int t = 0; t < T; t++) {
            float s = 0.f;
            if (kvb == 32) { const float *kk = k->k32 + (size_t)t * kvd + h * HD; for (int i = 0; i < HD; i++) s += q[i] * kk[i]; }
            else if (kvb == 8) { const int8_t *kk = (const int8_t *)k->kq + (size_t)t * kvd + h * HD;
                for (int i = 0; i < HD; i++) s += q[i] * (float)kk[i] * k->ks[h * HD + i]; }  /* per-channel key scale */
            else { const uint8_t *kk = k->kq + ((size_t)t * kvd + h * HD) / 2;
                for (int i = 0; i < HD / 2; i++) { s += q[2 * i] * (float)((kk[i] & 15) - 8) * k->ks[h * HD + 2 * i];
                                                    s += q[2 * i + 1] * (float)((kk[i] >> 4) - 8) * k->ks[h * HD + 2 * i + 1]; } }
            att[t] = s * scale; if (att[t] > mx) mx = att[t];
        }
        float sum = 0.f;
        for (int t = 0; t < T; t++) { att[t] = expf(att[t] - mx); sum += att[t]; }
        for (int t = 0; t < T; t++) att[t] /= sum;
        float *o = k->y + h * HD;
        memset(o, 0, HD * sizeof(float));
        for (int t = 0; t < T; t++) {
            float a = att[t];
            if (kvb == 32) { const float *vv = k->v32 + (size_t)t * kvd + h * HD; for (int i = 0; i < HD; i++) o[i] += a * vv[i]; }
            else if (kvb == 8) { const int8_t *vv = (const int8_t *)k->vq + (size_t)t * kvd + h * HD; a *= k->vs[t];  /* per-token value scale */
                for (int i = 0; i < HD; i++) o[i] += a * (float)vv[i]; }
            else { const uint8_t *vv = k->vq + ((size_t)t * kvd + h * HD) / 2; a *= k->vs[t];
                for (int i = 0; i < HD / 2; i++) { o[2 * i] += a * (float)((vv[i] & 15) - 8); o[2 * i + 1] += a * (float)((vv[i] >> 4) - 8); } }
        }
    }
}

static void k_embed(Kernel *k) {  /* dequantize row `tok` of a V x D table */
    int V = k->a, D = k->b, tok = (V * 7) / 11;
    if (k->bits == 32) { memcpy(k->y, k->wf + (size_t)tok * D, D * sizeof(float)); return; }
    size_t row_bytes = packed_bytes(D, k->bits), grp_bytes = packed_bytes(GS, k->bits);
    const uint8_t *row = k->wq + (size_t)tok * row_bytes;
    int8_t tmp[GS];
    for (int g = 0; g < D / GS; g++) {
        const int8_t *wg;
        if (k->bits == 8) wg = (const int8_t *)(row + g * grp_bytes);
        else { if (k->bits == 4) unpack4(row + g * grp_bytes, tmp); else unpack3(row + g * grp_bytes, tmp); wg = tmp; }
        float s = k->ws[(size_t)tok * (D / GS) + g];
        for (int i = 0; i < GS; i++) k->y[g * GS + i] = wg[i] * s;
    }
}

/* ------------------------------------------------------------------ k-means clustered weights */
/* indices are packed like the uniform codes: 4-bit = 2 per byte (low nibble first), 3-bit = 8 per 3 bytes */
static inline void unpack_idx(const uint8_t *p, uint8_t *o, int bits) {
    if (bits == 4) { for (int i = 0; i < GS / 2; i++) { o[2 * i] = p[i] & 15; o[2 * i + 1] = p[i] >> 4; } return; }
    for (int i = 0; i < GS / 8; i++) {
        uint32_t v = p[3 * i] | (p[3 * i + 1] << 8) | ((uint32_t)p[3 * i + 2] << 16);
        for (int j = 0; j < 8; j++) o[8 * i + j] = (uint8_t)((v >> (3 * j)) & 7);
    }
}

static void k_cmatvec(Kernel *k) {  /* y = W x with W[n][i] = C[idx[n][i]] */
    int K = k->a, N = k->b;
    size_t row_bytes = packed_bytes(K, k->bits), grp_bytes = packed_bytes(GS, k->bits);
    uint8_t id[GS];
    for (int n = 0; n < N; n++) {
        const uint8_t *row = k->wq + (size_t)n * row_bytes;
        float acc = 0.f;
        for (int g = 0; g < K / GS; g++) {
            unpack_idx(row + g * grp_bytes, id, k->bits);
            const float *xg = k->x + g * GS;
            for (int i = 0; i < GS; i++) acc += k->cb[id[i]] * xg[i];
        }
        k->y[n] = acc;
    }
}

static void k_lmatvec(Kernel *k) {  /* table of input x centroid products, rows are lookups + adds only */
    int K = k->a, N = k->b, nc = 1 << k->bits;
    for (int i = 0; i < K; i++)
        for (int c = 0; c < nc; c++) k->tbl[i * nc + c] = k->x[i] * k->cb[c];
    size_t row_bytes = packed_bytes(K, k->bits), grp_bytes = packed_bytes(GS, k->bits);
    uint8_t id[GS];
    for (int n = 0; n < N; n++) {
        const uint8_t *row = k->wq + (size_t)n * row_bytes;
        float acc = 0.f;
        for (int g = 0; g < K / GS; g++) {
            unpack_idx(row + g * grp_bytes, id, k->bits);
            const float *t = k->tbl + (size_t)g * GS * nc;
            for (int i = 0; i < GS; i++) acc += t[i * nc + id[i]];
        }
        k->y[n] = acc;
    }
}

static void k_lmatvec2(Kernel *k) {  /* 4-bit only: one lookup per byte = two weights */
    int K = k->a, N = k->b, P = K / 2;
    for (int p = 0; p < P; p++) {
        float a[16], b[16], *t = k->tbl + (size_t)p * 256;
        for (int c = 0; c < 16; c++) { a[c] = k->x[2 * p] * k->cb[c]; b[c] = k->x[2 * p + 1] * k->cb[c]; }
        for (int hi = 0; hi < 16; hi++)
            for (int lo = 0; lo < 16; lo++) t[hi * 16 + lo] = a[lo] + b[hi];
    }
    for (int n = 0; n < N; n++) {
        const uint8_t *row = k->wq + (size_t)n * P;
        float acc = 0.f;
        for (int p = 0; p < P; p++) acc += k->tbl[(size_t)p * 256 + row[p]];
        k->y[n] = acc;
    }
}

static void k_cembed(Kernel *k) {
    int V = k->a, D = k->b, tok = (V * 7) / 11;
    size_t row_bytes = packed_bytes(D, k->bits), grp_bytes = packed_bytes(GS, k->bits);
    const uint8_t *row = k->wq + (size_t)tok * row_bytes;
    uint8_t id[GS];
    for (int g = 0; g < D / GS; g++) {
        unpack_idx(row + g * grp_bytes, id, k->bits);
        for (int i = 0; i < GS; i++) k->y[g * GS + i] = k->cb[id[i]];
    }
}

static void run(Kernel *k) {
    switch (k->op) {
        case MATVEC: k_matvec(k); break;
        case RMSNORM: k_rmsnorm(k); break;
        case ROPE: k_rope(k); break;
        case SWIGLU: k_swiglu(k); break;
        case ATTENTION: k_attention(k); break;
        case EMBED: k_embed(k); break;
        case CMATVEC: k_cmatvec(k); break;
        case LMATVEC: k_lmatvec(k); break;
        case LMATVEC2: k_lmatvec2(k); break;
        case CEMBED: k_cembed(k); break;
    }
    g_sink += k->y[0];
}

/* ------------------------------------------------------------------ setup */
static float *frand_buf(size_t n) { float *p = xmalloc(n * sizeof(float)); for (size_t i = 0; i < n; i++) p[i] = frand(); return p; }
static uint8_t *rand_bytes(size_t n) { uint8_t *p = xmalloc(n); for (size_t i = 0; i < n; i++) p[i] = (uint8_t)((rng_state = rng_state * 1664525u + 1013904223u) >> 24); return p; }

static int setup(Kernel *k) {
    int a = k->a, b = k->b, c = k->c, bits = k->bits;
    switch (k->op) {
        case MATVEC: case EMBED: {
            int K = k->op == MATVEC ? a : b, rows = k->op == MATVEC ? b : a;
            if (bits != 32 && K % GS) { fprintf(stderr, "K=%d not a multiple of GS=%d\n", K, GS); return 0; }
            k->x = frand_buf(K); k->y = xmalloc(sizeof(float) * (k->op == MATVEC ? rows : K));
            if (bits == 32) k->wf = frand_buf((size_t)rows * K);
            else { k->wq = rand_bytes(packed_bytes((size_t)rows * K, bits)); k->ws = frand_buf((size_t)rows * K / GS);
                   k->xq = xmalloc(K); k->xs = xmalloc(sizeof(float) * (K / GS)); }
            return 1; }
        case CMATVEC: case LMATVEC: case LMATVEC2: case CEMBED: {
            int emb = k->op == CEMBED, K = emb ? b : a, rows = emb ? a : b;
            if ((bits != 4 && bits != 3) || (k->op == LMATVEC2 && bits != 4) || K % GS) {
                fprintf(stderr, "clustered kernel needs bits 4/3 (lmatvec2: 4) and K %% %d == 0\n", GS); return 0; }
            k->x = frand_buf(K); k->y = xmalloc(sizeof(float) * (emb ? K : rows));
            k->wq = rand_bytes(packed_bytes((size_t)rows * K, bits));  /* any bit pattern is a valid index */
            k->cb = frand_buf(16);
            if (k->op == LMATVEC) k->tbl = xmalloc(sizeof(float) * (size_t)K * (1 << bits));
            if (k->op == LMATVEC2) k->tbl = xmalloc(sizeof(float) * (size_t)(K / 2) * 256);
            return 1; }
        case RMSNORM: case SWIGLU: k->x = frand_buf(a); k->y = xmalloc(sizeof(float) * a); k->wf = frand_buf(a); return 1;
        case ROPE: k->x = frand_buf(a); k->y = frand_buf(a); return 1;
        case ATTENTION: {
            size_t kv = (size_t)c * a * b;
            k->x = frand_buf((size_t)a * b); k->y = xmalloc(sizeof(float) * a * b); k->att = xmalloc(sizeof(float) * a * c);
            if (bits == 32) { k->k32 = frand_buf(kv); k->v32 = frand_buf(kv); }
            else { k->kq = rand_bytes(packed_bytes(kv, bits)); k->vq = rand_bytes(packed_bytes(kv, bits));
                   k->ks = frand_buf((size_t)a * b); k->vs = frand_buf(c); }
            return 1; }
    }
    return 0;
}

static void teardown(Kernel *k) {
    void *ps[] = {k->x, k->y, k->wf, k->ws, k->xs, k->k32, k->v32, k->att, k->ks, k->vs, k->xq, k->wq, k->kq, k->vq, k->cb, k->tbl};
    for (size_t i = 0; i < sizeof(ps) / sizeof(ps[0]); i++) free(ps[i]);
}

static int cmp_d(const void *p, const void *q) { double a = *(const double *)p, b = *(const double *)q; return (a > b) - (a < b); }

/* --selftest: the three clustered matvec kernels must equal W x with W = C[idx], computed the plain way */
static int selftest(void) {
    int K = 256, N = 64, worst = 0;
    for (int bits = 3; bits <= 4; bits++) {
        int ops[] = {CMATVEC, LMATVEC, LMATVEC2};
        for (int o = 0; o < 3; o++) {
            if (ops[o] == LMATVEC2 && bits != 4) continue;
            Kernel k; memset(&k, 0, sizeof k);
            k.op = ops[o]; k.bits = bits; k.a = K; k.b = N;
            rng_state = 777u;
            setup(&k);
            run(&k);
            size_t row_bytes = packed_bytes(K, bits), grp_bytes = packed_bytes(GS, bits);
            uint8_t id[GS];
            double maxd = 0;
            for (int n = 0; n < N; n++) {
                double ref = 0;
                for (int g = 0; g < K / GS; g++) {
                    unpack_idx(k.wq + n * row_bytes + g * grp_bytes, id, bits);
                    for (int i = 0; i < GS; i++) ref += (double)k.cb[id[i]] * k.x[g * GS + i];
                }
                double d = fabs(ref - k.y[n]);
                if (d > maxd) maxd = d;
            }
            static const char *nm[] = {"cmatvec", "lmatvec", "lmatvec2"};
            int ok = maxd < 1e-3;
            printf("selftest %-8s bits=%d  max|diff| = %.2e  %s\n", nm[o], bits, maxd, ok ? "ok" : "FAIL");
            worst |= !ok;
            teardown(&k);
        }
    }
    return worst;
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--selftest")) return selftest();
    static const char *names[] = {"matvec", "rmsnorm", "rope", "swiglu", "attention", "embed",
                                  "cmatvec", "lmatvec", "lmatvec2", "cembed"};
    char line[256], opname[32];
    printf("op,bits,a,b,c,median_us,min_us,calls_per_repeat\n");
    while (fgets(line, sizeof line, stdin)) {
        Kernel k; memset(&k, 0, sizeof k);
        if (sscanf(line, "%31s %d %d %d %d", opname, &k.bits, &k.a, &k.b, &k.c) != 5) continue;
        k.op = -1;
        for (int i = 0; i < 10; i++) if (!strcmp(opname, names[i])) k.op = i;
        if (k.op < 0 || !setup(&k)) { fprintf(stderr, "skipped: %s", line); teardown(&k); continue; }
        run(&k);  /* warm-up, also sizes the batch of calls per repeat */
        double t0 = now_us(); run(&k); double one = now_us() - t0;
        int calls = one > 0 ? (int)(MIN_REPEAT_US / one) + 1 : 100000;
        if (calls > 100000) calls = 100000;
        double rep[REPEATS];
        for (int r = 0; r < REPEATS; r++) {
            double s = now_us();
            for (int i = 0; i < calls; i++) run(&k);
            rep[r] = (now_us() - s) / calls;
        }
        qsort(rep, REPEATS, sizeof(double), cmp_d);
        printf("%s,%d,%d,%d,%d,%.4f,%.4f,%d\n", opname, k.bits, k.a, k.b, k.c, rep[REPEATS / 2], rep[0], calls);
        fflush(stdout);
        teardown(&k);
    }
    fprintf(stderr, "done (sink %g)\n", (double)g_sink);
    return 0;
}
