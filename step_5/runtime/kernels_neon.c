/*
 * kernels_neon.c - ARM NEON (AArch64 Advanced SIMD) kernels.
 *
 * matvec: 4 output rows per pass (each 32-value activation group is loaded once and reused by 4 rows).
 * INT4 / INT3 groups are unpacked in registers (custom layouts, see kernels.h); no unpacked copy in memory.
 * ACT_A8: int8 x int8 with vmull_s8 / vmlal_high_s8 (two products per int16 lane, |sum| <= 2*127*127 fits)
 * then pairwise widening adds into int32 (the Cortex-A72 has no SDOT).
 */
#include <arm_neon.h>
#include <math.h>
#include <string.h>

#include "kernels.h"

#define AI static inline __attribute__((always_inline))

/* ------------------------------------------------------------------ unpack one 32-weight group */
AI void unpack(const uint8_t *p, const int bits, int8x16_t *a, int8x16_t *b) {
    if (bits == 8) {
        *a = vld1q_s8((const int8_t *)p);
        *b = vld1q_s8((const int8_t *)p + 16);
    } else if (bits == 4) {
        int8x16_t v = vld1q_s8((const int8_t *)p);
        *a = vshrq_n_s8(vshlq_n_s8(v, 4), 4);   /* low nibbles  -> values 0..15 */
        *b = vshrq_n_s8(v, 4);                  /* high nibbles -> values 16..31 */
    } else {                                    /* 3 bits: 2-bit plane + 1-bit plane */
        static const int8_t SA[16] = {0, 0, 0, 0, 0, 0, 0, 0, -2, -2, -2, -2, -2, -2, -2, -2};
        static const int8_t SB[16] = {-4, -4, -4, -4, -4, -4, -4, -4, -6, -6, -6, -6, -6, -6, -6, -6};
        static const int8_t SC[16] = {0, 0, 0, 0, -1, -1, -1, -1, -2, -2, -2, -2, -3, -3, -3, -3};
        static const int8_t SD[16] = {-4, -4, -4, -4, -5, -5, -5, -5, -6, -6, -6, -6, -7, -7, -7, -7};
        uint8x8_t l = vld1_u8(p);
        uint8x16_t L = vcombine_u8(l, l);
        uint32_t hw;
        memcpy(&hw, p + 8, 4);
        uint8x16_t H = vreinterpretq_u8_u32(vdupq_n_u32(hw));
        uint8x16_t three = vdupq_n_u8(3), one = vdupq_n_u8(1);
        uint8x16_t la = vandq_u8(vshlq_u8(L, vld1q_s8(SA)), three);
        uint8x16_t lb = vandq_u8(vshlq_u8(L, vld1q_s8(SB)), three);
        uint8x16_t ha = vandq_u8(vshlq_u8(H, vld1q_s8(SC)), one);
        uint8x16_t hb = vandq_u8(vshlq_u8(H, vld1q_s8(SD)), one);
        int8x16_t off = vdupq_n_s8(3);
        *a = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(la, vshlq_n_u8(ha, 2))), off);
        *b = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lb, vshlq_n_u8(hb, 2))), off);
    }
}

/* ------------------------------------------------------------------ FP32 matvec */
static void mv_f32(float *y, const float *x, const float *W, int N, int K) {
    int n = 0;
    for (; n + 4 <= N; n += 4) {
        const float *w0 = W + (size_t)n * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
        int i = 0;
        for (; i + 8 <= K; i += 8) {
            float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + 4);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + i), x0); b0 = vfmaq_f32(b0, vld1q_f32(w0 + i + 4), x1);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + i), x0); b1 = vfmaq_f32(b1, vld1q_f32(w1 + i + 4), x1);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + i), x0); b2 = vfmaq_f32(b2, vld1q_f32(w2 + i + 4), x1);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + i), x0); b3 = vfmaq_f32(b3, vld1q_f32(w3 + i + 4), x1);
        }
        for (; i + 4 <= K; i += 4) {
            float32x4_t x0 = vld1q_f32(x + i);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + i), x0); a1 = vfmaq_f32(a1, vld1q_f32(w1 + i), x0);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + i), x0); a3 = vfmaq_f32(a3, vld1q_f32(w3 + i), x0);
        }
        float t0 = vaddvq_f32(vaddq_f32(a0, b0)), t1 = vaddvq_f32(vaddq_f32(a1, b1));
        float t2 = vaddvq_f32(vaddq_f32(a2, b2)), t3 = vaddvq_f32(vaddq_f32(a3, b3));
        for (; i < K; i++) { t0 += w0[i] * x[i]; t1 += w1[i] * x[i]; t2 += w2[i] * x[i]; t3 += w3[i] * x[i]; }
        y[n] = t0; y[n + 1] = t1; y[n + 2] = t2; y[n + 3] = t3;
    }
    for (; n < N; n++) {   /* tail rows (N not a multiple of 4) */
        const float *w = W + (size_t)n * K;
        float32x4_t a = vdupq_n_f32(0), b = a;
        int i = 0;
        for (; i + 8 <= K; i += 8) {
            a = vfmaq_f32(a, vld1q_f32(w + i), vld1q_f32(x + i));
            b = vfmaq_f32(b, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
        }
        for (; i + 4 <= K; i += 4) a = vfmaq_f32(a, vld1q_f32(w + i), vld1q_f32(x + i));
        float t = vaddvq_f32(vaddq_f32(a, b));
        for (; i < K; i++) t += w[i] * x[i];
        y[n] = t;
    }
}

/* ------------------------------------------------------------------ quantized matvec, FP32 activations */
AI float32x4_t gdot_f32(int8x16_t a, int8x16_t b, const float32x4_t *xv) {
    int16x8_t a0 = vmovl_s8(vget_low_s8(a)), a1 = vmovl_high_s8(a);
    int16x8_t b0 = vmovl_s8(vget_low_s8(b)), b1 = vmovl_high_s8(b);
    float32x4_t s = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))), xv[0]);
    s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_high_s16(a0)), xv[1]);
    s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))), xv[2]);
    s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_high_s16(a1)), xv[3]);
    s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b0))), xv[4]);
    s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_high_s16(b0)), xv[5]);
    s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b1))), xv[6]);
    s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_high_s16(b1)), xv[7]);
    return s;
}

AI void mv_qf_impl(float *y, const float *x, const uint8_t *codes, const float *sc, int N, int K, const int bits) {
    const int G = K / GS, gb = group_bytes(bits);
    const size_t rb = (size_t)G * gb;
    int n = 0;
    for (; n + 4 <= N; n += 4) {
        const uint8_t *r0 = codes + (size_t)n * rb, *r1 = r0 + rb, *r2 = r1 + rb, *r3 = r2 + rb;
        const float *s0 = sc + (size_t)n * G, *s1 = s0 + G, *s2 = s1 + G, *s3 = s2 + G;
        float32x4_t c0 = vdupq_n_f32(0), c1 = c0, c2 = c0, c3 = c0;
        for (int g = 0; g < G; g++) {
            float32x4_t xv[8];
            for (int k = 0; k < 8; k++) xv[k] = vld1q_f32(x + g * GS + 4 * k);
            int8x16_t a, b;
            unpack(r0 + g * gb, bits, &a, &b); c0 = vfmaq_n_f32(c0, gdot_f32(a, b, xv), s0[g]);
            unpack(r1 + g * gb, bits, &a, &b); c1 = vfmaq_n_f32(c1, gdot_f32(a, b, xv), s1[g]);
            unpack(r2 + g * gb, bits, &a, &b); c2 = vfmaq_n_f32(c2, gdot_f32(a, b, xv), s2[g]);
            unpack(r3 + g * gb, bits, &a, &b); c3 = vfmaq_n_f32(c3, gdot_f32(a, b, xv), s3[g]);
        }
        y[n] = vaddvq_f32(c0); y[n + 1] = vaddvq_f32(c1); y[n + 2] = vaddvq_f32(c2); y[n + 3] = vaddvq_f32(c3);
    }
    for (; n < N; n++) {
        const uint8_t *r = codes + (size_t)n * rb;
        const float *s = sc + (size_t)n * G;
        float32x4_t c = vdupq_n_f32(0);
        for (int g = 0; g < G; g++) {
            float32x4_t xv[8];
            for (int k = 0; k < 8; k++) xv[k] = vld1q_f32(x + g * GS + 4 * k);
            int8x16_t a, b;
            unpack(r + g * gb, bits, &a, &b);
            c = vfmaq_n_f32(c, gdot_f32(a, b, xv), s[g]);
        }
        y[n] = vaddvq_f32(c);
    }
}

static void mv_qf(float *y, const float *x, const uint8_t *codes, const float *sc, int N, int K, int bits) {
    switch (bits) {
        case 8: mv_qf_impl(y, x, codes, sc, N, K, 8); break;
        case 4: mv_qf_impl(y, x, codes, sc, N, K, 4); break;
        default: mv_qf_impl(y, x, codes, sc, N, K, 3); break;
    }
}

/* ------------------------------------------------------------------ quantized matvec, int8 activations */
AI int32x4_t gdot_a8(int8x16_t a, int8x16_t b, int8x16_t xa, int8x16_t xb) {
    int16x8_t p = vmlal_high_s8(vmull_s8(vget_low_s8(a), vget_low_s8(xa)), a, xa);
    int16x8_t r = vmlal_high_s8(vmull_s8(vget_low_s8(b), vget_low_s8(xb)), b, xb);
    return vpadalq_s16(vpaddlq_s16(p), r);
}

AI void mv_qa8_impl(float *y, const int8_t *xq, const float *xs, const uint8_t *codes, const float *sc, int N, int K,
                    const int bits) {
    const int G = K / GS, gb = group_bytes(bits);
    const size_t rb = (size_t)G * gb;
    int n = 0;
    for (; n + 4 <= N; n += 4) {
        const uint8_t *r0 = codes + (size_t)n * rb, *r1 = r0 + rb, *r2 = r1 + rb, *r3 = r2 + rb;
        const float *s0 = sc + (size_t)n * G, *s1 = s0 + G, *s2 = s1 + G, *s3 = s2 + G;
        float32x4_t c0 = vdupq_n_f32(0), c1 = c0, c2 = c0, c3 = c0;
        for (int g = 0; g < G; g++) {
            int8x16_t xa = vld1q_s8(xq + g * GS), xb = vld1q_s8(xq + g * GS + 16);
            float xg = xs[g];
            int8x16_t a, b;
            unpack(r0 + g * gb, bits, &a, &b); c0 = vfmaq_n_f32(c0, vcvtq_f32_s32(gdot_a8(a, b, xa, xb)), s0[g] * xg);
            unpack(r1 + g * gb, bits, &a, &b); c1 = vfmaq_n_f32(c1, vcvtq_f32_s32(gdot_a8(a, b, xa, xb)), s1[g] * xg);
            unpack(r2 + g * gb, bits, &a, &b); c2 = vfmaq_n_f32(c2, vcvtq_f32_s32(gdot_a8(a, b, xa, xb)), s2[g] * xg);
            unpack(r3 + g * gb, bits, &a, &b); c3 = vfmaq_n_f32(c3, vcvtq_f32_s32(gdot_a8(a, b, xa, xb)), s3[g] * xg);
        }
        y[n] = vaddvq_f32(c0); y[n + 1] = vaddvq_f32(c1); y[n + 2] = vaddvq_f32(c2); y[n + 3] = vaddvq_f32(c3);
    }
    for (; n < N; n++) {
        const uint8_t *r = codes + (size_t)n * rb;
        const float *s = sc + (size_t)n * G;
        float32x4_t c = vdupq_n_f32(0);
        for (int g = 0; g < G; g++) {
            int8x16_t xa = vld1q_s8(xq + g * GS), xb = vld1q_s8(xq + g * GS + 16), a, b;
            unpack(r + g * gb, bits, &a, &b);
            c = vfmaq_n_f32(c, vcvtq_f32_s32(gdot_a8(a, b, xa, xb)), s[g] * xs[g]);
        }
        y[n] = vaddvq_f32(c);
    }
}

static void mv_qa8(float *y, const int8_t *xq, const float *xs, const uint8_t *codes, const float *sc, int N, int K, int bits) {
    switch (bits) {
        case 8: mv_qa8_impl(y, xq, xs, codes, sc, N, K, 8); break;
        case 4: mv_qa8_impl(y, xq, xs, codes, sc, N, K, 4); break;
        default: mv_qa8_impl(y, xq, xs, codes, sc, N, K, 3); break;
    }
}

static void quant_act(int8_t *xq, float *xs, const float *x, int K) {
    for (int g = 0; g < K / GS; g++) {
        const float *xg = x + g * GS;
        float32x4_t v[8], m = vdupq_n_f32(0);
        for (int k = 0; k < 8; k++) { v[k] = vld1q_f32(xg + 4 * k); m = vmaxq_f32(m, vabsq_f32(v[k])); }
        float mx = vmaxvq_f32(m), inv = mx > 0.f ? 127.f / mx : 0.f;
        xs[g] = mx / 127.f;
        int16x8_t h[4];
        for (int k = 0; k < 4; k++)
            h[k] = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v[2 * k], inv))),
                                vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v[2 * k + 1], inv))));
        vst1q_s8(xq + g * GS, vcombine_s8(vqmovn_s16(h[0]), vqmovn_s16(h[1])));
        vst1q_s8(xq + g * GS + 16, vcombine_s8(vqmovn_s16(h[2]), vqmovn_s16(h[3])));
    }
}

/* ------------------------------------------------------------------ elementwise / attention helpers */
static float dot(const float *a, const float *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    for (; i + 4 <= n; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    float s = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static void axpy(float *y, float a, const float *x, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vfmaq_n_f32(vld1q_f32(y + i), vld1q_f32(x + i), a));
    for (; i < n; i++) y[i] += a * x[i];
}

static void rope(float *v, int nh, int hd, const float *cs, const float *sn) {
    int half = hd / 2;
    for (int h = 0; h < nh; h++) {
        float *p = v + h * hd;
        int i = 0;
        for (; i + 4 <= half; i += 4) {
            float32x4x2_t z = vld2q_f32(p + 2 * i);          /* deinterleave: x0 lanes, x1 lanes */
            float32x4_t c = vld1q_f32(cs + i), s = vld1q_f32(sn + i), r0, r1;
            r0 = vfmsq_f32(vmulq_f32(z.val[0], c), z.val[1], s);
            r1 = vfmaq_f32(vmulq_f32(z.val[0], s), z.val[1], c);
            z.val[0] = r0; z.val[1] = r1;
            vst2q_f32(p + 2 * i, z);
        }
        for (; i < half; i++) {
            float x0 = p[2 * i], x1 = p[2 * i + 1];
            p[2 * i] = x0 * cs[i] - x1 * sn[i];
            p[2 * i + 1] = x0 * sn[i] + x1 * cs[i];
        }
    }
}

static void rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    float32x4_t a = vdupq_n_f32(0);
    int i = 0;
    for (; i + 4 <= n; i += 4) { float32x4_t v = vld1q_f32(x + i); a = vfmaq_f32(a, v, v); }
    float ss = vaddvq_f32(a);
    for (; i < n; i++) ss += x[i] * x[i];
    float d = sqrtf(ss / (float)n + eps);
    float32x4_t dv = vdupq_n_f32(d);
    for (i = 0; i + 4 <= n; i += 4) vst1q_f32(o + i, vmulq_f32(vdivq_f32(vld1q_f32(x + i), dv), vld1q_f32(w + i)));
    for (; i < n; i++) o[i] = x[i] / d * w[i];
}

static void silu_mul(float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) a[i] = a[i] / (1.f + expf(-a[i])) * b[i];
}

static void add(float *a, const float *b, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(a + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    for (; i < n; i++) a[i] += b[i];
}

static void softmax(float *x, int n) {
    float32x4_t mv = vdupq_n_f32(-INFINITY);
    int i = 0;
    for (; i + 4 <= n; i += 4) mv = vmaxq_f32(mv, vld1q_f32(x + i));
    float m = vmaxvq_f32(mv), s = 0.f;
    for (; i < n; i++) if (x[i] > m) m = x[i];
    for (i = 0; i < n; i++) { x[i] = expf(x[i] - m); s += x[i]; }
    float32x4_t sv = vdupq_n_f32(s);
    for (i = 0; i + 4 <= n; i += 4) vst1q_f32(x + i, vdivq_f32(vld1q_f32(x + i), sv));
    for (; i < n; i++) x[i] /= s;
}

const Ops OPS_NEON = {"neon", mv_f32, mv_qf, mv_qa8, quant_act, dot, axpy, rope, rmsnorm, silu_mul, add, softmax};

/* ================================================================== clustering validation (additions)
 * Nothing above this line is changed; version-1 files never reach the code below. */

/* indices of one 32-weight group: a = idx 0..15, b = idx 16..31 (same lane order as unpack()) */
AI void unpack_idx(const uint8_t *p, const int bits, uint8x16_t *a, uint8x16_t *b) {
    if (bits == 4) {
        uint8x16_t v = vld1q_u8(p);
        *a = vandq_u8(v, vdupq_n_u8(15));
        *b = vshrq_n_u8(v, 4);
    } else {                                    /* 3 bits: the INT3 planes without the -3 offset */
        static const int8_t SA[16] = {0, 0, 0, 0, 0, 0, 0, 0, -2, -2, -2, -2, -2, -2, -2, -2};
        static const int8_t SB[16] = {-4, -4, -4, -4, -4, -4, -4, -4, -6, -6, -6, -6, -6, -6, -6, -6};
        static const int8_t SC[16] = {0, 0, 0, 0, -1, -1, -1, -1, -2, -2, -2, -2, -3, -3, -3, -3};
        static const int8_t SD[16] = {-4, -4, -4, -4, -5, -5, -5, -5, -6, -6, -6, -6, -7, -7, -7, -7};
        uint8x8_t l = vld1_u8(p);
        uint8x16_t L = vcombine_u8(l, l);
        uint32_t hw;
        memcpy(&hw, p + 8, 4);
        uint8x16_t H = vreinterpretq_u8_u32(vdupq_n_u32(hw));
        uint8x16_t three = vdupq_n_u8(3), one = vdupq_n_u8(1);
        uint8x16_t la = vandq_u8(vshlq_u8(L, vld1q_s8(SA)), three);
        uint8x16_t lb = vandq_u8(vshlq_u8(L, vld1q_s8(SB)), three);
        uint8x16_t ha = vandq_u8(vshlq_u8(H, vld1q_s8(SC)), one);
        uint8x16_t hb = vandq_u8(vshlq_u8(H, vld1q_s8(SD)), one);
        *a = vorrq_u8(la, vshlq_n_u8(ha, 2));
        *b = vorrq_u8(lb, vshlq_n_u8(hb, 2));
    }
}

/* 16 centroid values for 16 indices: byte j of every float comes from one 16-entry table lookup in plane j,
 * then two zip levels put the 4 bytes of each float back together (little-endian) -> 4 x float32x4 */
AI void gather16(uint8x16_t idx, const uint8x16_t *P, float32x4_t *w) {
    uint8x16x2_t z01 = vzipq_u8(vqtbl1q_u8(P[0], idx), vqtbl1q_u8(P[1], idx));
    uint8x16x2_t z23 = vzipq_u8(vqtbl1q_u8(P[2], idx), vqtbl1q_u8(P[3], idx));
    uint16x8x2_t lo = vzipq_u16(vreinterpretq_u16_u8(z01.val[0]), vreinterpretq_u16_u8(z23.val[0]));
    uint16x8x2_t hi = vzipq_u16(vreinterpretq_u16_u8(z01.val[1]), vreinterpretq_u16_u8(z23.val[1]));
    w[0] = vreinterpretq_f32_u16(lo.val[0]); w[1] = vreinterpretq_f32_u16(lo.val[1]);
    w[2] = vreinterpretq_f32_u16(hi.val[0]); w[3] = vreinterpretq_f32_u16(hi.val[1]);
}

AI float32x4_t cdot(const uint8_t *p, const int bits, const uint8x16_t *P, const float32x4_t *xv, float32x4_t c) {
    uint8x16_t ia, ib;
    float32x4_t w[4];
    unpack_idx(p, bits, &ia, &ib);
    gather16(ia, P, w);
    c = vfmaq_f32(c, w[0], xv[0]); c = vfmaq_f32(c, w[1], xv[1]); c = vfmaq_f32(c, w[2], xv[2]); c = vfmaq_f32(c, w[3], xv[3]);
    gather16(ib, P, w);
    c = vfmaq_f32(c, w[0], xv[4]); c = vfmaq_f32(c, w[1], xv[5]); c = vfmaq_f32(c, w[2], xv[6]); c = vfmaq_f32(c, w[3], xv[7]);
    return c;
}

/* (b) tbl: 4 rows per pass, each activation group loaded once (as mv_qf) */
AI void mv_c_tbl_impl(float *y, const float *x, const uint8_t *idx, const float *cb, int N, int K, const int bits) {
    const int G = K / GS, gb = group_bytes(bits), k = 1 << bits;
    const size_t rb = (size_t)G * gb;
    uint8_t pl[4][16];
    memset(pl, 0, sizeof pl);
    for (int c = 0; c < k; c++) {
        uint8_t b[4];
        memcpy(b, cb + c, 4);
        for (int j = 0; j < 4; j++) pl[j][c] = b[j];
    }
    uint8x16_t P[4] = {vld1q_u8(pl[0]), vld1q_u8(pl[1]), vld1q_u8(pl[2]), vld1q_u8(pl[3])};
    int n = 0;
    for (; n + 4 <= N; n += 4) {
        const uint8_t *r0 = idx + (size_t)n * rb, *r1 = r0 + rb, *r2 = r1 + rb, *r3 = r2 + rb;
        float32x4_t c0 = vdupq_n_f32(0), c1 = c0, c2 = c0, c3 = c0;
        for (int g = 0; g < G; g++) {
            float32x4_t xv[8];
            for (int q = 0; q < 8; q++) xv[q] = vld1q_f32(x + g * GS + 4 * q);
            c0 = cdot(r0 + g * gb, bits, P, xv, c0);
            c1 = cdot(r1 + g * gb, bits, P, xv, c1);
            c2 = cdot(r2 + g * gb, bits, P, xv, c2);
            c3 = cdot(r3 + g * gb, bits, P, xv, c3);
        }
        y[n] = vaddvq_f32(c0); y[n + 1] = vaddvq_f32(c1); y[n + 2] = vaddvq_f32(c2); y[n + 3] = vaddvq_f32(c3);
    }
    for (; n < N; n++) {
        const uint8_t *r = idx + (size_t)n * rb;
        float32x4_t c = vdupq_n_f32(0);
        for (int g = 0; g < G; g++) {
            float32x4_t xv[8];
            for (int q = 0; q < 8; q++) xv[q] = vld1q_f32(x + g * GS + 4 * q);
            c = cdot(r + g * gb, bits, P, xv, c);
        }
        y[n] = vaddvq_f32(c);
    }
}

void mv_c_tbl(float *y, const float *x, const uint8_t *idx, const float *cb, int N, int K, int bits) {
    if (bits == 4) mv_c_tbl_impl(y, x, idx, cb, N, K, 4);
    else mv_c_tbl_impl(y, x, idx, cb, N, K, 3);
}

/* INT codes with fp16 scales: a copy of mv_qf_impl whose scale is read as fp16 (published kernel left as it is) */
AI void mv_qh_impl(float *y, const float *x, const uint8_t *codes, const __fp16 *sc, int N, int K, const int bits) {
    const int G = K / GS, gb = group_bytes(bits);
    const size_t rb = (size_t)G * gb;
    int n = 0;
    for (; n + 4 <= N; n += 4) {
        const uint8_t *r0 = codes + (size_t)n * rb, *r1 = r0 + rb, *r2 = r1 + rb, *r3 = r2 + rb;
        const __fp16 *s0 = sc + (size_t)n * G, *s1 = s0 + G, *s2 = s1 + G, *s3 = s2 + G;
        float32x4_t c0 = vdupq_n_f32(0), c1 = c0, c2 = c0, c3 = c0;
        for (int g = 0; g < G; g++) {
            float32x4_t xv[8];
            for (int q = 0; q < 8; q++) xv[q] = vld1q_f32(x + g * GS + 4 * q);
            int8x16_t a, b;
            unpack(r0 + g * gb, bits, &a, &b); c0 = vfmaq_n_f32(c0, gdot_f32(a, b, xv), (float)s0[g]);
            unpack(r1 + g * gb, bits, &a, &b); c1 = vfmaq_n_f32(c1, gdot_f32(a, b, xv), (float)s1[g]);
            unpack(r2 + g * gb, bits, &a, &b); c2 = vfmaq_n_f32(c2, gdot_f32(a, b, xv), (float)s2[g]);
            unpack(r3 + g * gb, bits, &a, &b); c3 = vfmaq_n_f32(c3, gdot_f32(a, b, xv), (float)s3[g]);
        }
        y[n] = vaddvq_f32(c0); y[n + 1] = vaddvq_f32(c1); y[n + 2] = vaddvq_f32(c2); y[n + 3] = vaddvq_f32(c3);
    }
    for (; n < N; n++) {
        const uint8_t *r = codes + (size_t)n * rb;
        const __fp16 *s = sc + (size_t)n * G;
        float32x4_t c = vdupq_n_f32(0);
        for (int g = 0; g < G; g++) {
            float32x4_t xv[8];
            for (int q = 0; q < 8; q++) xv[q] = vld1q_f32(x + g * GS + 4 * q);
            int8x16_t a, b;
            unpack(r + g * gb, bits, &a, &b);
            c = vfmaq_n_f32(c, gdot_f32(a, b, xv), (float)s[g]);
        }
        y[n] = vaddvq_f32(c);
    }
}

void mv_qh_neon(float *y, const float *x, const uint8_t *codes, const __fp16 *sc, int N, int K, int bits) {
    switch (bits) {
        case 8: mv_qh_impl(y, x, codes, sc, N, K, 8); break;
        case 4: mv_qh_impl(y, x, codes, sc, N, K, 4); break;
        default: mv_qh_impl(y, x, codes, sc, N, K, 3); break;
    }
}
