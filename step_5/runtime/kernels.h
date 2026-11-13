/*
 * kernels.h - Step 5 (16) kernels for the SAJA runtime: a plain-C scalar set (the baseline, compiled with
 * auto-vectorization off) and an ARM NEON set, selected at run time through an ops table, so every op of
 * the decoder (matvec, attention dot / axpy, RoPE, RMSNorm, SwiGLU, residual add) switches together.
 *
 * Weight layout (written by step5_export.py, one 32-weight group = one FP32 scale):
 *   bits 32  FP32 row-major, no scales
 *   bits 8   32 bytes / group: int8 two's complement, value i at byte i
 *   bits 4   16 bytes / group: byte i = value i (low nibble) | value i+16 (high nibble), signed nibbles
 *            -> NEON unpack = shl+sshr for values 0..15, one sshr for 16..31 (no zip / interleave)
 *   bits 3   12 bytes / group, u = value + 3 in [0, 6], two bit planes:
 *            bytes 0..7  (low 2 bits)  byte i bits 2m..2m+1 = u[8m + i]
 *            bytes 8..11 (high bit)    byte 8+i bit m      = u[4m + i] >> 2
 *            -> NEON unpack = 2 broadcasts + per-lane variable shifts, no table lookups
 * Scales: FP32 [rows][K / 32].
 *
 * Two activation modes for quantized matrices:
 *   ACT_F32  weights dequantized in registers, FP32 activations (W-only quantization: the arithmetic
 *            Steps 2-4 simulated, so the held-out PPL reproduces Step 4)
 *   ACT_A8   activations quantized to int8 per 32-group (runq.c style), int8 x int8 -> int16 -> int32,
 *            one float multiply per group (faster; its PPL cost is measured separately)
 */
#pragma once
#include <stdint.h>

#define GS 32

typedef enum { K_SCALAR = 0, K_NEON = 1 } KernelImpl;
typedef enum { ACT_F32 = 0, ACT_A8 = 1 } ActMode;

static inline int group_bytes(int bits) { return bits == 8 ? 32 : bits == 4 ? 16 : bits == 3 ? 12 : 128; }

typedef struct {
    const char *name;
    void (*mv_f32)(float *y, const float *x, const float *W, int N, int K);
    void (*mv_qf)(float *y, const float *x, const uint8_t *codes, const float *sc, int N, int K, int bits);
    void (*mv_qa8)(float *y, const int8_t *xq, const float *xs, const uint8_t *codes, const float *sc, int N, int K, int bits);
    void (*quant_act)(int8_t *xq, float *xs, const float *x, int K);
    float (*dot)(const float *a, const float *b, int n);
    void (*axpy)(float *y, float a, const float *x, int n);
    void (*rope)(float *v, int nh, int hd, const float *cs, const float *sn);
    void (*rmsnorm)(float *o, const float *x, const float *w, int n, float eps);
    void (*silu_mul)(float *a, const float *b, int n);
    void (*add)(float *a, const float *b, int n);
    void (*softmax)(float *x, int n);
} Ops;

extern const Ops OPS_SCALAR;
extern const Ops OPS_NEON;

void unpack_group_scalar(int8_t *o, const uint8_t *p, int bits);

/* ------------------------------------------------------------------ clustering validation (STEP5_CLUSTER_PLAN.md)
 * Additions only: used by .sajb version-2 tensor kinds, never by version-1 files.
 *   kind c   k-means clustered matrix: one log2(k)-bit centroid index per weight + one float32 codebook (k values,
 *            sorted) per matrix. k16 indices use the INT4 nibble layout unsigned (byte i = idx i | idx i+16 << 4),
 *            k8 indices the INT3 two-plane layout with u = idx in [0, 7]. W-only (FP32 activations).
 *   kind qh  INT8 / INT4 / INT3 codes as kind q, scales stored as IEEE fp16 (the fair fp16-scale baseline).
 * Clustered matvec variants:  (a) gather  y += cb[idx] * x, scalar
 *                             (b) tbl     NEON: indices -> 4 byte-plane table lookups -> float lanes -> FMA
 *                             (c) bucket  per row s[c] += x[i] (c = idx[i]), then y = sum_c cb[c] * s[c], scalar */
typedef enum { CK_AUTO = 0, CK_GATHER = 1, CK_TBL = 2, CK_BUCKET = 3 } CKern;

typedef void (*MvC)(float *y, const float *x, const uint8_t *idx, const float *cb, int N, int K, int bits);
typedef void (*MvQh)(float *y, const float *x, const uint8_t *codes, const __fp16 *sc, int N, int K, int bits);

void unpack_idx_scalar(uint8_t *o, const uint8_t *p, int bits);                       /* kernels_scalar.c */
void mv_c_gather(float *y, const float *x, const uint8_t *idx, const float *cb, int N, int K, int bits);
void mv_c_bucket(float *y, const float *x, const uint8_t *idx, const float *cb, int N, int K, int bits);
void mv_qh_scalar(float *y, const float *x, const uint8_t *codes, const __fp16 *sc, int N, int K, int bits);
void mv_c_tbl(float *y, const float *x, const uint8_t *idx, const float *cb, int N, int K, int bits); /* kernels_neon.c */
void mv_qh_neon(float *y, const float *x, const uint8_t *codes, const __fp16 *sc, int N, int K, int bits);
