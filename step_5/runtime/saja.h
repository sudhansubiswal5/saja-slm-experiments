/* saja.h - SAJA edge runtime: one decode step of a Step 4 compressed decoder SLM from a .sajb file. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "kernels.h"

#define SAJA_MAX_LAYERS 32

typedef struct {                       /* 256 bytes, written by step5_export.py (HEADER_FMT) */
    char magic[4];
    uint32_t version, dim, n_layers, n_heads, head_dim, hidden_dim, vocab, max_seq, gs;
    float norm_eps, rope_theta;
    uint32_t head_bits, k_bits, v_bits, sinks, window, cap, full_cache;
    uint32_t n_tensors, n_buffers, arena_bytes, persist_bytes, kv_bytes, weights_off, weights_bytes, file_bytes;
    uint32_t n_live, max_n, max_h, max_r;
    uint8_t pad[256 - 124];
} SajbHeader;

typedef struct {                       /* 64 bytes */
    uint32_t live, heads, attn_bits, mlp_bits, svd, n, n_out, n_i4;
    uint32_t kv_sk, kv_sv, kv_k4, kv_k8, kv_v, kv_vs, k4_row, v_row;
} SajbLayer;

typedef struct { char name[24]; uint32_t off, bytes; } SajbBuf;                              /* 32 bytes */
typedef struct { char name[40]; uint32_t kind, bits, rows, cols, off, scale_off; } SajbTensor; /* 64 bytes */

/* .sajb tensor kinds: 0 f32, 1 q (INT, fp32 scales), 2 u16 (index tables); version 2 adds 3 c and 4 qh */
enum { TK_F32 = 0, TK_Q = 1, TK_U16 = 2, TK_C = 3, TK_QH = 4 };

typedef struct {
    int bits, rows, cols; const float *f; const uint8_t *codes; const float *sc;
    int kind; const __fp16 *sch; const float *cb;     /* version 2: kind, fp16 scales (qh), codebook (c) */
} Mat;

typedef struct {
    int live, h, n, attn_bits, mlp_bits, svd, n_out, n_i4, k4_row, v_row;
    const float *attn_norm, *ffn_norm, *ks;
    const uint16_t *i4idx, *oidx;
    Mat wq, wk, wv, wo, w1, w2, w3, w1v, w2v, w3v;    /* SVD: w1 = U*S (out x r), w1v = V^T (r x in) */
    __fp16 *sk, *sv;                                  /* sinks: FP16 keys (pre-RoPE) / values      */
    uint8_t *k4;                                      /* ring: INT4 key nibbles, W x k4_row         */
    int8_t *k8;                                       /* ring: INT8 outlier key channels, W x n_out */
    uint8_t *v;                                       /* ring: INT4 / INT8 values, W x v_row        */
    float *vs;                                        /* ring: value scale per (slot, head)         */
    float *kf, *vf;                                   /* version 2, k_bits = 32: FP32 full cache    */
} Layer;

enum { P_ATTN_MV, P_ATTN, P_MLP_MV, P_HEAD, P_OTHER, P_N };

typedef struct {
    SajbHeader hd;
    uint8_t *file;                     /* the whole .sajb (weights stay here: "weights in RAM" on the Pi) */
    uint8_t *arena;                    /* THE tensor arena: every activation + the KV cache              */
    Layer L[SAJA_MAX_LAYERS];
    Mat emb;
    const float *norm, *rcos, *rsin;
    float *x, *xb, *q, *k, *v, *att, *keyt, *hb, *hb2, *tmp, *tmp2, *logits, *xs;
    int8_t *xq;
    const Ops *ops;
    ActMode act;
    int profile;
    double prof_ns[P_N];
    CKern ckern;                       /* clustered matvec variant (CK_AUTO: tbl with NEON ops, gather with scalar) */
    int n_v2;                          /* tensors of the version-2 kinds (c, qh) in the file */
} Model;

int saja_load(Model *m, const char *path, const Ops *ops, ActMode act);
void saja_reset(Model *m);                 /* new sequence: clears the residual stream and every KV ring */
float *saja_forward(Model *m, int token, int t);
void saja_free(Model *m);
