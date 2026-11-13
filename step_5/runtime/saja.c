/*
 * saja.c - SAJA edge runtime core (Step 5).
 *
 * Memory (17): exactly two allocations, both at load time - the model file (read-only weights) and ONE tensor
 * arena whose layout was planned offline by step5_export.py. Nothing is allocated per token. In-place ops:
 * residual adds into x, RoPE on q / keys, SwiGLU into hb, the attention output overwrites q.
 *
 * KV cache (18): per layer a fixed-size structure in the arena - `sinks` FP16 slots kept forever plus a ring of
 * `window` slots (slot = (t - sinks) mod window). Keys are stored before RoPE (INT4 nibbles for most channels,
 * INT8 for the outlier channels, static per-channel scales); values INT4 / INT8 with a scale per (slot, head).
 * When read, keys are rotated with their cache position (sinks 0..s-1, window re-indexed so the newest token
 * sits at s+W-1) - the Step 3 / Step 4 semantics, so the logits match Step 4's NumPy decoder.
 */
#include "saja.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}

/* ------------------------------------------------------------------ loading */
static const SajbTensor *find(const Model *m, const char *name) {
    const SajbTensor *T = (const SajbTensor *)(m->file + 256 + 64 * m->hd.n_layers + 32 * m->hd.n_buffers);
    for (uint32_t i = 0; i < m->hd.n_tensors; i++)
        if (!strncmp(T[i].name, name, sizeof T[i].name)) return &T[i];
    return NULL;
}

static const void *tptr(const Model *m, const char *name, int required) {
    const SajbTensor *t = find(m, name);
    if (!t) {
        if (required) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
        return NULL;
    }
    return m->file + m->hd.weights_off + t->off;
}

static Mat mat(const Model *m, const char *name) {
    const SajbTensor *t = find(m, name);
    if (!t) { fprintf(stderr, "missing matrix %s\n", name); exit(1); }
    Mat w = {(int)t->bits, (int)t->rows, (int)t->cols, NULL, NULL, NULL};
    const uint8_t *base = m->file + m->hd.weights_off;
    w.kind = (int)t->kind;
    if (t->kind == TK_C) { w.codes = base + t->off; w.cb = (const float *)(base + t->scale_off); return w; }       /* v2 */
    if (t->kind == TK_QH) { w.codes = base + t->off; w.sch = (const __fp16 *)(base + t->scale_off); return w; }  /* v2 */
    if (t->bits == 32) w.f = (const float *)(base + t->off);
    else { w.codes = base + t->off; w.sc = (const float *)(base + t->scale_off); }
    return w;
}

static void *buf(const Model *m, const char *name) {
    const SajbBuf *B = (const SajbBuf *)(m->file + 256 + 64 * m->hd.n_layers);
    for (uint32_t i = 0; i < m->hd.n_buffers; i++)
        if (!strncmp(B[i].name, name, sizeof B[i].name)) return m->arena + B[i].off;
    fprintf(stderr, "missing arena buffer %s\n", name);
    exit(1);
}

int saja_load(Model *m, const char *path, const Ops *ops, ActMode act) {
    memset(m, 0, sizeof *m);
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return 0; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (posix_memalign((void **)&m->file, 64, (size_t)sz)) return 0;
    if (fread(m->file, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); return 0; }
    fclose(f);
    memcpy(&m->hd, m->file, sizeof m->hd);
    SajbHeader *H = &m->hd;
    if (memcmp(H->magic, "SAJB", 4) || (H->version != 1 && H->version != 2) || H->file_bytes != (uint32_t)sz ||
        H->gs != GS || H->n_layers > SAJA_MAX_LAYERS || (H->version == 1 && H->k_bits == 32)) {
        fprintf(stderr, "%s: bad .sajb header\n", path);
        return 0;
    }
    if (posix_memalign((void **)&m->arena, 64, H->arena_bytes)) return 0;   /* the single arena */
    memset(m->arena, 0, H->arena_bytes);
    m->ops = ops;
    m->act = act;

    m->emb = mat(m, "tok_embeddings");
    m->norm = tptr(m, "norm", 1);
    m->rcos = tptr(m, "rope_cos", 1);
    m->rsin = tptr(m, "rope_sin", 1);
    const SajbLayer *LD = (const SajbLayer *)(m->file + 256);
    char nm[48];
    for (uint32_t l = 0; l < H->n_layers; l++) {
        Layer *L = &m->L[l];
        const SajbLayer *d = &LD[l];
        L->live = d->live;
        if (!L->live) continue;
        L->h = d->heads; L->n = d->n; L->attn_bits = d->attn_bits; L->mlp_bits = d->mlp_bits; L->svd = d->svd;
        L->n_out = d->n_out; L->n_i4 = d->n_i4; L->k4_row = d->k4_row; L->v_row = d->v_row;
#define T(field, key) snprintf(nm, sizeof nm, "l%u." key, l); field = tptr(m, nm, 1)
#define M(field, key) snprintf(nm, sizeof nm, "l%u." key, l); field = mat(m, nm)
        T(L->attn_norm, "attention_norm"); T(L->ffn_norm, "ffn_norm");
        if (H->k_bits != 32) { T(L->ks, "k_scale"); T(L->i4idx, "k_i4idx"); T(L->oidx, "k_oidx"); }  /* FP32 KV: none */
        M(L->wq, "wq"); M(L->wk, "wk"); M(L->wv, "wv"); M(L->wo, "wo");
        M(L->w1, "w1"); M(L->w2, "w2"); M(L->w3, "w3");
        if (L->svd) { M(L->w1v, "w1v"); M(L->w2v, "w2v"); M(L->w3v, "w3v"); }
#undef T
#undef M
        L->sk = (__fp16 *)(m->arena + d->kv_sk); L->sv = (__fp16 *)(m->arena + d->kv_sv);
        L->k4 = m->arena + d->kv_k4; L->k8 = (int8_t *)(m->arena + d->kv_k8);
        L->v = m->arena + d->kv_v; L->vs = (float *)(m->arena + d->kv_vs);
        if (H->k_bits == 32) { L->kf = (float *)(m->arena + d->kv_k4); L->vf = (float *)(m->arena + d->kv_v); }  /* v2 */
    }
    if (H->version == 2) {                         /* count the v2 tensor kinds; A8 kernels do not exist for them */
        const SajbTensor *Tt = (const SajbTensor *)(m->file + 256 + 64 * H->n_layers + 32 * H->n_buffers);
        for (uint32_t i = 0; i < H->n_tensors; i++) m->n_v2 += Tt[i].kind == TK_C || Tt[i].kind == TK_QH;
        if (m->n_v2 && act == ACT_A8) { fprintf(stderr, "%s: no A8 kernels for clustered / fp16-scale tensors\n", path); return 0; }
    }
    m->x = buf(m, "x"); m->xb = buf(m, "xb"); m->q = buf(m, "q"); m->k = buf(m, "k"); m->v = buf(m, "v");
    m->att = buf(m, "att"); m->keyt = buf(m, "keyt"); m->hb = buf(m, "hb"); m->hb2 = buf(m, "hb2");
    m->tmp = buf(m, "tmp"); m->tmp2 = buf(m, "tmp2"); m->logits = buf(m, "logits");
    m->xq = buf(m, "xq"); m->xs = buf(m, "xs");
    return 1;
}

void saja_reset(Model *m) { memset(m->arena, 0, m->hd.persist_bytes); }

void saja_free(Model *m) {
    free(m->file);
    free(m->arena);
    m->file = m->arena = NULL;
}

/* ------------------------------------------------------------------ helpers */
static void prep(Model *m, const float *x, int K, int bits) {     /* int8 activations for the next matvec */
    if (m->act == ACT_A8 && bits != 32) m->ops->quant_act(m->xq, m->xs, x, K);
}

static void mv_v2(Model *m, float *y, const Mat *W, const float *x) {   /* version-2 kinds (W-only) */
    int scalar = m->ops == &OPS_SCALAR;
    if (W->kind == TK_QH) { (scalar ? mv_qh_scalar : mv_qh_neon)(y, x, W->codes, W->sch, W->rows, W->cols, W->bits); return; }
    CKern k = m->ckern == CK_AUTO ? (scalar ? CK_GATHER : CK_TBL) : m->ckern;
    (k == CK_TBL ? mv_c_tbl : k == CK_BUCKET ? mv_c_bucket : mv_c_gather)(y, x, W->codes, W->cb, W->rows, W->cols, W->bits);
}

static void mv(Model *m, float *y, const Mat *W, const float *x) {
    if (W->kind >= TK_C) { mv_v2(m, y, W, x); return; }
    if (W->bits == 32) m->ops->mv_f32(y, x, W->f, W->rows, W->cols);
    else if (m->act == ACT_A8) m->ops->mv_qa8(y, m->xq, m->xs, W->codes, W->sc, W->rows, W->cols, W->bits);
    else m->ops->mv_qf(y, x, W->codes, W->sc, W->rows, W->cols, W->bits);
}

static void embed(Model *m, int tok, float *out) {
    const Mat *E = &m->emb;
    int D = E->cols;
    if (E->kind >= TK_C) {                          /* version 2: clustered / fp16-scale embedding row */
        int G = D / GS, gb = group_bytes(E->bits);
        const uint8_t *row = E->codes + (size_t)tok * G * gb;
        for (int g = 0; g < G; g++) {
            if (E->kind == TK_C) {
                uint8_t u[GS];
                unpack_idx_scalar(u, row + g * gb, E->bits);
                for (int i = 0; i < GS; i++) out[g * GS + i] = E->cb[u[i]];
            } else {
                int8_t q[GS];
                unpack_group_scalar(q, row + g * gb, E->bits);
                float s = (float)E->sch[(size_t)tok * G + g];
                for (int i = 0; i < GS; i++) out[g * GS + i] = (float)q[i] * s;
            }
        }
        return;
    }
    if (E->bits == 32) { memcpy(out, E->f + (size_t)tok * D, D * sizeof(float)); return; }
    int G = D / GS, gb = group_bytes(E->bits);
    const uint8_t *row = E->codes + (size_t)tok * G * gb;
    int8_t q[GS];
    for (int g = 0; g < G; g++) {
        unpack_group_scalar(q, row + g * gb, E->bits);
        float s = E->sc[(size_t)tok * G + g];
        for (int i = 0; i < GS; i++) out[g * GS + i] = (float)q[i] * s;
    }
}

static inline float clampf(float v, float lo, float hi) { return v < lo ? lo : v > hi ? hi : v; }

/* ------------------------------------------------------------------ KV ring buffer */
static void kv_store(Model *m, Layer *L, int t, const float *k, const float *v) {
    if (m->hd.k_bits == 32) {                     /* version 2: FP32 full cache (slot = t), keys pre-RoPE */
        memcpy(L->kf + (size_t)t * L->n, k, L->n * sizeof(float));
        memcpy(L->vf + (size_t)t * L->n, v, L->n * sizeof(float));
        return;
    }
    const int s = m->hd.sinks, W = m->hd.window, n = L->n, hd = m->hd.head_dim, h = L->h;
    if (t < s) {                                  /* attention sink: FP16, kept for the whole generation */
        for (int c = 0; c < n; c++) { L->sk[(size_t)t * n + c] = (__fp16)k[c]; L->sv[(size_t)t * n + c] = (__fp16)v[c]; }
        return;
    }
    const int j = (t - s) % W;                    /* ring slot: overwrites the oldest window entry */
    uint8_t *k4 = L->k4 + (size_t)j * L->k4_row;
    int8_t *k8 = L->k8 + (size_t)j * L->n_out;
    for (int i = 0; i < L->n_i4; i += 2) {
        int c0 = L->i4idx[i];
        int u0 = (int)clampf(rintf(k[c0] / L->ks[c0]), -7.f, 7.f) + 8, u1 = 8;
        if (i + 1 < L->n_i4) { int c1 = L->i4idx[i + 1]; u1 = (int)clampf(rintf(k[c1] / L->ks[c1]), -7.f, 7.f) + 8; }
        k4[i / 2] = (uint8_t)(u0 | (u1 << 4));
    }
    for (int i = 0; i < L->n_out; i++) { int c = L->oidx[i]; k8[i] = (int8_t)clampf(rintf(k[c] / L->ks[c]), -127.f, 127.f); }
    const int vb = m->hd.v_bits;
    const float qmax = vb == 4 ? 7.f : 127.f;
    float *vs = L->vs + (size_t)j * h;
    uint8_t *vr = L->v + (size_t)j * L->v_row;
    for (int hh = 0; hh < h; hh++) {
        const float *vh = v + hh * hd;
        float mx = 0.f;
        for (int i = 0; i < hd; i++) { float a = fabsf(vh[i]); if (a > mx) mx = a; }
        float sc = mx / qmax;
        if (!(sc > 0.f)) sc = 1.f;
        vs[hh] = sc;
        for (int i = 0; i < hd; i++) {
            int qv = (int)clampf(rintf(vh[i] / sc), -qmax, qmax);
            int c = hh * hd + i;
            if (vb == 8) vr[c] = (uint8_t)(int8_t)qv;
            else if (c & 1) vr[c / 2] |= (uint8_t)((qv + 8) << 4);
            else vr[c / 2] = (uint8_t)(qv + 8);
        }
    }
}

static void key_deq(const Layer *L, int slot, float *out) {
    const uint8_t *k4 = L->k4 + (size_t)slot * L->k4_row;
    const int8_t *k8 = L->k8 + (size_t)slot * L->n_out;
    for (int i = 0; i < L->n_i4; i += 2) {
        uint8_t b = k4[i / 2];
        int c0 = L->i4idx[i];
        out[c0] = (float)((b & 15) - 8) * L->ks[c0];
        if (i + 1 < L->n_i4) { int c1 = L->i4idx[i + 1]; out[c1] = (float)((b >> 4) - 8) * L->ks[c1]; }
    }
    for (int i = 0; i < L->n_out; i++) { int c = L->oidx[i]; out[c] = (float)k8[i] * L->ks[c]; }
}

static void val_deq(const Model *m, const Layer *L, int slot, float *out) {   /* integer values, scale applied later */
    const uint8_t *vr = L->v + (size_t)slot * L->v_row;
    if (m->hd.v_bits == 8) for (int c = 0; c < L->n; c++) out[c] = (float)(int8_t)vr[c];
    else for (int c = 0; c < L->n; c += 2) { out[c] = (float)((vr[c / 2] & 15) - 8); out[c + 1] = (float)((vr[c / 2] >> 4) - 8); }
}

/* version 2: attention over the FP32 full cache (positions 0..t, no re-indexing); same op order as attention() */
static void attention_f32(Model *m, Layer *L, int t) {
    const Ops *o = m->ops;
    const int cap = m->hd.cap, hd = m->hd.head_dim, h = L->h, n = L->n, half = hd / 2, M = t + 1;
    const float sq = sqrtf((float)hd);
    o->rope(m->q, h, hd, m->rcos + (size_t)t * half, m->rsin + (size_t)t * half);
    float *key = m->keyt;
    for (int mi = 0; mi < M; mi++) {
        memcpy(key, L->kf + (size_t)mi * n, n * sizeof(float));
        o->rope(key, h, hd, m->rcos + (size_t)mi * half, m->rsin + (size_t)mi * half);
        for (int hh = 0; hh < h; hh++) m->att[hh * cap + mi] = o->dot(m->q + hh * hd, key + hh * hd, hd) / sq;
    }
    for (int hh = 0; hh < h; hh++) o->softmax(m->att + hh * cap, M);
    memset(m->q, 0, n * sizeof(float));
    for (int mi = 0; mi < M; mi++) {
        const float *val = L->vf + (size_t)mi * n;
        for (int hh = 0; hh < h; hh++) o->axpy(m->q + hh * hd, m->att[hh * cap + mi], val + hh * hd, hd);
    }
}

static void attention(Model *m, Layer *L, int t) {
    if (m->hd.k_bits == 32) { attention_f32(m, L, t); return; }
    const Ops *o = m->ops;
    const int s = m->hd.sinks, W = m->hd.window, cap = m->hd.cap, hd = m->hd.head_dim, h = L->h, n = L->n, half = hd / 2;
    const int ns = t + 1 < s ? t + 1 : s;
    int j0 = 0, nw = 0;
    if (t >= s) { j0 = t - W + 1 > s ? t - W + 1 : s; nw = t - j0 + 1; }
    const int M = ns + nw, qpos = t < cap - 1 ? t : cap - 1;
    const float sq = sqrtf((float)hd);
    o->rope(m->q, h, hd, m->rcos + (size_t)qpos * half, m->rsin + (size_t)qpos * half);
    float *key = m->keyt;
    for (int mi = 0; mi < M; mi++) {
        int pos;
        if (mi < ns) {
            for (int c = 0; c < n; c++) key[c] = (float)L->sk[(size_t)mi * n + c];
            pos = mi;
        } else {
            int jj = j0 + (mi - ns);
            key_deq(L, (jj - s) % W, key);
            pos = t < cap ? jj : cap - 1 - (t - jj);
        }
        o->rope(key, h, hd, m->rcos + (size_t)pos * half, m->rsin + (size_t)pos * half);
        for (int hh = 0; hh < h; hh++) m->att[hh * cap + mi] = o->dot(m->q + hh * hd, key + hh * hd, hd) / sq;
    }
    for (int hh = 0; hh < h; hh++) o->softmax(m->att + hh * cap, M);
    memset(m->q, 0, n * sizeof(float));            /* attention output overwrites q (in place) */
    float *val = m->keyt;
    for (int mi = 0; mi < M; mi++) {
        if (mi < ns) {
            for (int c = 0; c < n; c++) val[c] = (float)L->sv[(size_t)mi * n + c];
            for (int hh = 0; hh < h; hh++) o->axpy(m->q + hh * hd, m->att[hh * cap + mi], val + hh * hd, hd);
        } else {
            int slot = (j0 + (mi - ns) - s) % W;
            val_deq(m, L, slot, val);
            const float *vs = L->vs + (size_t)slot * h;
            for (int hh = 0; hh < h; hh++) o->axpy(m->q + hh * hd, m->att[hh * cap + mi] * vs[hh], val + hh * hd, hd);
        }
    }
}

/* ------------------------------------------------------------------ one decode step */
#define TIC(c) double _t_##c = m->profile ? now_ns() : 0
#define TOC(c, cat) if (m->profile) m->prof_ns[cat] += now_ns() - _t_##c

float *saja_forward(Model *m, int token, int t) {
    const Ops *o = m->ops;
    const SajbHeader *H = &m->hd;
    const int dim = H->dim, hid = H->hidden_dim;
    const float eps = H->norm_eps;
    if (H->full_cache && t >= (int)H->window) { fprintf(stderr, "full cache holds %u tokens\n", H->window); exit(1); }
    TIC(e);
    embed(m, token, m->x);
    TOC(e, P_OTHER);
    for (uint32_t l = 0; l < H->n_layers; l++) {
        Layer *L = &m->L[l];
        if (!L->live) continue;                      /* dropped block: skipped entirely */
        TIC(a);
        o->rmsnorm(m->xb, m->x, L->attn_norm, dim, eps);
        prep(m, m->xb, dim, L->attn_bits);
        TOC(a, P_OTHER);
        TIC(b);
        mv(m, m->q, &L->wq, m->xb); mv(m, m->k, &L->wk, m->xb); mv(m, m->v, &L->wv, m->xb);
        TOC(b, P_ATTN_MV);
        TIC(c);
        kv_store(m, L, t, m->k, m->v);
        attention(m, L, t);
        TOC(c, P_ATTN);
        TIC(d);
        prep(m, m->q, L->n, L->attn_bits);
        mv(m, m->xb, &L->wo, m->q);
        TOC(d, P_ATTN_MV);
        TIC(f);
        o->add(m->x, m->xb, dim);
        o->rmsnorm(m->xb, m->x, L->ffn_norm, dim, eps);
        TOC(f, P_OTHER);
        TIC(g);
        const int mb = L->mlp_bits, r = L->svd;
        prep(m, m->xb, dim, mb);
        if (r) {
            mv(m, m->tmp, &L->w1v, m->xb); mv(m, m->tmp2, &L->w3v, m->xb);
            prep(m, m->tmp, r, mb); mv(m, m->hb, &L->w1, m->tmp);
            prep(m, m->tmp2, r, mb); mv(m, m->hb2, &L->w3, m->tmp2);
        } else {
            mv(m, m->hb, &L->w1, m->xb); mv(m, m->hb2, &L->w3, m->xb);
        }
        TOC(g, P_MLP_MV);
        TIC(h);
        o->silu_mul(m->hb, m->hb2, hid);
        TOC(h, P_OTHER);
        TIC(i);
        prep(m, m->hb, hid, mb);
        if (r) { mv(m, m->tmp, &L->w2v, m->hb); prep(m, m->tmp, r, mb); mv(m, m->xb, &L->w2, m->tmp); }
        else mv(m, m->xb, &L->w2, m->hb);
        TOC(i, P_MLP_MV);
        TIC(j);
        o->add(m->x, m->xb, dim);
        TOC(j, P_OTHER);
    }
    TIC(k);
    o->rmsnorm(m->xb, m->x, m->norm, dim, eps);
    prep(m, m->xb, dim, m->emb.bits);
    mv(m, m->logits, &m->emb, m->xb);               /* tied classifier */
    TOC(k, P_HEAD);
    return m->logits;
}
