/* kernels_scalar.c - plain C reference kernels (built with -fno-tree-vectorize: the scalar baseline). */
#include <math.h>
#include <string.h>

#include "kernels.h"

void unpack_group_scalar(int8_t *o, const uint8_t *p, int bits) {
    if (bits == 8) {
        memcpy(o, p, GS);
    } else if (bits == 4) {
        for (int i = 0; i < 16; i++) {
            o[i] = (int8_t)((int8_t)(p[i] << 4) >> 4);
            o[i + 16] = (int8_t)((int8_t)p[i] >> 4);
        }
    } else { /* 3 */
        for (int j = 0; j < GS; j++) {
            int lo = (p[j & 7] >> (2 * (j >> 3))) & 3;
            int hi = (p[8 + (j & 3)] >> (j >> 2)) & 1;
            o[j] = (int8_t)((lo | (hi << 2)) - 3);
        }
    }
}

static void mv_f32(float *y, const float *x, const float *W, int N, int K) {
    for (int n = 0; n < N; n++) {
        const float *w = W + (size_t)n * K;
        float acc = 0.f;
        for (int i = 0; i < K; i++) acc += w[i] * x[i];
        y[n] = acc;
    }
}

static void mv_qf(float *y, const float *x, const uint8_t *codes, const float *sc, int N, int K, int bits) {
    int G = K / GS, gb = group_bytes(bits);
    int8_t q[GS];
    for (int n = 0; n < N; n++) {
        const uint8_t *row = codes + (size_t)n * G * gb;
        const float *s = sc + (size_t)n * G;
        float acc = 0.f;
        for (int g = 0; g < G; g++) {
            unpack_group_scalar(q, row + g * gb, bits);
            const float *xg = x + g * GS;
            float d = 0.f;
            for (int i = 0; i < GS; i++) d += (float)q[i] * xg[i];
            acc += d * s[g];
        }
        y[n] = acc;
    }
}

static void quant_act(int8_t *xq, float *xs, const float *x, int K) {
    for (int g = 0; g < K / GS; g++) {
        const float *xg = x + g * GS;
        float m = 0.f;
        for (int i = 0; i < GS; i++) { float a = fabsf(xg[i]); if (a > m) m = a; }
        float inv = m > 0.f ? 127.f / m : 0.f;
        xs[g] = m / 127.f;
        for (int i = 0; i < GS; i++) xq[g * GS + i] = (int8_t)rintf(xg[i] * inv);
    }
}

static void mv_qa8(float *y, const int8_t *xq, const float *xs, const uint8_t *codes, const float *sc, int N, int K, int bits) {
    int G = K / GS, gb = group_bytes(bits);
    int8_t q[GS];
    for (int n = 0; n < N; n++) {
        const uint8_t *row = codes + (size_t)n * G * gb;
        const float *s = sc + (size_t)n * G;
        float acc = 0.f;
        for (int g = 0; g < G; g++) {
            unpack_group_scalar(q, row + g * gb, bits);
            const int8_t *xg = xq + g * GS;
            int32_t d = 0;
            for (int i = 0; i < GS; i++) d += (int32_t)q[i] * (int32_t)xg[i];
            acc += (float)d * (s[g] * xs[g]);
        }
        y[n] = acc;
    }
}

static float dot(const float *a, const float *b, int n) {
    float s = 0.f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static void axpy(float *y, float a, const float *x, int n) {
    for (int i = 0; i < n; i++) y[i] += a * x[i];
}

/* rotate pairs (2i, 2i+1) of every head: x0 cos - x1 sin, x0 sin + x1 cos (llama2.c / Step 3 _rope) */
static void rope(float *v, int nh, int hd, const float *cs, const float *sn) {
    for (int h = 0; h < nh; h++) {
        float *p = v + h * hd;
        for (int i = 0; i < hd / 2; i++) {
            float x0 = p[2 * i], x1 = p[2 * i + 1];
            p[2 * i] = x0 * cs[i] - x1 * sn[i];
            p[2 * i + 1] = x0 * sn[i] + x1 * cs[i];
        }
    }
}

static void rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    float ss = 0.f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float d = sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) o[i] = x[i] / d * w[i];
}

static void silu_mul(float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) a[i] = a[i] / (1.f + expf(-a[i])) * b[i];
}

static void add(float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) a[i] += b[i];
}

static void softmax(float *x, int n) {
    float m = x[0], s = 0.f;
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - m); s += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= s;
}

const Ops OPS_SCALAR = {"scalar", mv_f32, mv_qf, mv_qa8, quant_act, dot, axpy, rope, rmsnorm, silu_mul, add, softmax};

/* ------------------------------------------------------------------ clustering validation (additions) */
void unpack_idx_scalar(uint8_t *o, const uint8_t *p, int bits) {
    if (bits == 4) {
        for (int i = 0; i < 16; i++) { o[i] = p[i] & 15; o[i + 16] = p[i] >> 4; }
    } else { /* 3: same planes as INT3, u = idx in [0, 7] */
        for (int j = 0; j < GS; j++) {
            int lo = (p[j & 7] >> (2 * (j >> 3))) & 3;
            int hi = (p[8 + (j & 3)] >> (j >> 2)) & 1;
            o[j] = (uint8_t)(lo | (hi << 2));
        }
    }
}

/* (a) gather: one codebook load per weight */
void mv_c_gather(float *y, const float *x, const uint8_t *idx, const float *cb, int N, int K, int bits) {
    int G = K / GS, gb = group_bytes(bits);
    uint8_t u[GS];
    for (int n = 0; n < N; n++) {
        const uint8_t *row = idx + (size_t)n * G * gb;
        float acc = 0.f;
        for (int g = 0; g < G; g++) {
            unpack_idx_scalar(u, row + g * gb, bits);
            const float *xg = x + g * GS;
            for (int i = 0; i < GS; i++) acc += cb[u[i]] * xg[i];
        }
        y[n] = acc;
    }
}

/* (c) centroid buckets: K additions into k bins, then k multiplies per row */
void mv_c_bucket(float *y, const float *x, const uint8_t *idx, const float *cb, int N, int K, int bits) {
    int G = K / GS, gb = group_bytes(bits), k = 1 << bits;
    uint8_t u[GS];
    float s[16];
    for (int n = 0; n < N; n++) {
        const uint8_t *row = idx + (size_t)n * G * gb;
        for (int c = 0; c < k; c++) s[c] = 0.f;
        for (int g = 0; g < G; g++) {
            unpack_idx_scalar(u, row + g * gb, bits);
            const float *xg = x + g * GS;
            for (int i = 0; i < GS; i++) s[u[i]] += xg[i];
        }
        float acc = 0.f;
        for (int c = 0; c < k; c++) acc += cb[c] * s[c];
        y[n] = acc;
    }
}

/* INT codes with fp16 scales: mv_qf with the scale read as fp16 (same arithmetic on the rounded scale) */
void mv_qh_scalar(float *y, const float *x, const uint8_t *codes, const __fp16 *sc, int N, int K, int bits) {
    int G = K / GS, gb = group_bytes(bits);
    int8_t q[GS];
    for (int n = 0; n < N; n++) {
        const uint8_t *row = codes + (size_t)n * G * gb;
        const __fp16 *s = sc + (size_t)n * G;
        float acc = 0.f;
        for (int g = 0; g < G; g++) {
            unpack_group_scalar(q, row + g * gb, bits);
            const float *xg = x + g * GS;
            float d = 0.f;
            for (int i = 0; i < GS; i++) d += (float)q[i] * xg[i];
            acc += d * (float)s[g];
        }
        y[n] = acc;
    }
}
