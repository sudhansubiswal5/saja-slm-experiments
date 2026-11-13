/*
 * main.c - SAJA runtime command line (Step 5).
 *
 *   saja info   <m.sajb>
 *   saja logits <m.sajb> <tokens.i32> <n> <out.f32>           [opts]   logits of n tokens (validation)
 *   saja ppl    <m.sajb> <x.i32> <y.i32> <nwin> <len>          [opts]   held-out PPL, fresh cache per window
 *   saja bench  <m.sajb> <ntok> <reps>                          [opts]   greedy generation from BOS, timed
 *   saja gen    <m.sajb> <ntok> <seed> <temp>                   [opts]   sampled token ids (for a text sample)
 *   saja kbench <K> <N> <bits> <reps>                           [opts]   one matvec kernel
 *   saja ktest  <nshapes> <seed>                                         clustered / fp16-scale kernels vs a double reference
 * opts: --impl scalar|neon  --act f32|a8  --cpu <id>  --profile
 * clustering validation (STEP5_CLUSTER_PLAN.md; additions, defaults unchanged):
 *   --ckern gather|tbl|bucket   clustered matvec variant (default: tbl with --impl neon, gather with --impl scalar)
 *   --kind q|c|qh               kbench: INT (published), clustered (bits 4 = k16, 3 = k8) or INT with fp16 scales
 *   --spread                    bench / kbench: also print the min and max of the repeats
 *   --nll-out <f> --argmax-out <f>   ppl: per-window mean NLL (float64) and the greedy token of every position (uint16)
 *
 * Timing: CLOCK_MONOTONIC; PMU: perf_event_open (user-space cycles, instructions, cache misses; the Cortex-A72
 * PMU is exposed with perf_event_paranoid = 2, no root needed). Output: one JSON object on stdout.
 */
#define _GNU_SOURCE
#include <linux/perf_event.h>
#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "saja.h"

static double now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}

/* ------------------------------------------------------------------ PMU */
typedef struct { int fd[3]; int ok; } Pmu;
typedef struct { uint64_t nr, v[3]; } PmuRead;

static int perf_open(uint64_t cfg, int group) {
    struct perf_event_attr a;
    memset(&a, 0, sizeof a);
    a.type = PERF_TYPE_HARDWARE;
    a.size = sizeof a;
    a.config = cfg;
    a.disabled = group == -1;
    a.exclude_kernel = 1;
    a.exclude_hv = 1;
    a.read_format = PERF_FORMAT_GROUP;
    return (int)syscall(__NR_perf_event_open, &a, 0, -1, group, 0);
}
static void pmu_open(Pmu *p) {
    p->fd[0] = perf_open(PERF_COUNT_HW_CPU_CYCLES, -1);
    p->ok = p->fd[0] >= 0;
    if (!p->ok) return;
    p->fd[1] = perf_open(PERF_COUNT_HW_INSTRUCTIONS, p->fd[0]);
    p->fd[2] = perf_open(PERF_COUNT_HW_CACHE_MISSES, p->fd[0]);
}
static void pmu_start(Pmu *p) {
    if (!p->ok) return;
    ioctl(p->fd[0], PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP);
    ioctl(p->fd[0], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
}
static PmuRead pmu_stop(Pmu *p) {
    PmuRead r;
    memset(&r, 0, sizeof r);
    if (!p->ok) return r;
    ioctl(p->fd[0], PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
    if (read(p->fd[0], &r, sizeof r) <= 0) memset(&r, 0, sizeof r);
    return r;
}

/* ------------------------------------------------------------------ options */
typedef struct {
    const Ops *ops; ActMode act; int cpu, profile;
    CKern ckern; int kind, spread; const char *nll_out, *argmax_out;     /* clustering validation */
} Opts;

static void parse_opts(int argc, char **argv, Opts *o) {
    o->ops = &OPS_NEON; o->act = ACT_F32; o->cpu = -1; o->profile = 0;
    o->ckern = CK_AUTO; o->kind = TK_Q; o->spread = 0; o->nll_out = o->argmax_out = NULL;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--ckern") && i + 1 < argc) {
            const char *v = argv[++i];
            o->ckern = !strcmp(v, "gather") ? CK_GATHER : !strcmp(v, "bucket") ? CK_BUCKET : CK_TBL;
        } else if (!strcmp(argv[i], "--kind") && i + 1 < argc) {
            const char *v = argv[++i];
            o->kind = !strcmp(v, "c") ? TK_C : !strcmp(v, "qh") ? TK_QH : TK_Q;
        } else if (!strcmp(argv[i], "--spread")) o->spread = 1;
        else if (!strcmp(argv[i], "--nll-out") && i + 1 < argc) o->nll_out = argv[++i];
        else if (!strcmp(argv[i], "--argmax-out") && i + 1 < argc) o->argmax_out = argv[++i];
        else if (!strcmp(argv[i], "--impl") && i + 1 < argc) o->ops = !strcmp(argv[++i], "scalar") ? &OPS_SCALAR : &OPS_NEON;
        else if (!strcmp(argv[i], "--act") && i + 1 < argc) o->act = !strcmp(argv[++i], "a8") ? ACT_A8 : ACT_F32;
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) o->cpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--profile")) o->profile = 1;
    }
    if (o->cpu >= 0) {
        cpu_set_t s;
        CPU_ZERO(&s);
        CPU_SET(o->cpu, &s);
        sched_setaffinity(0, sizeof s, &s);
    }
}

static void *read_file(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END);
    *n = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    void *b = malloc(*n);
    if (fread(b, 1, *n, f) != *n) { perror(p); exit(1); }
    fclose(f);
    return b;
}

/* peak resident set of THIS program: VmHWM resets at exec (ru_maxrss keeps the Python parent's peak) */
static long peak_rss_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    long kb = -1;
    while (f && fgets(line, sizeof line, f))
        if (!strncmp(line, "VmHWM:", 6)) { kb = atol(line + 6); break; }
    if (f) fclose(f);
    if (kb < 0) { struct rusage u; getrusage(RUSAGE_SELF, &u); kb = u.ru_maxrss; }
    return kb;
}

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

static double nll(const float *lg, int n, int y) {      /* log-sum-exp in double */
    double m = lg[0], s = 0;
    for (int i = 1; i < n; i++) if (lg[i] > m) m = lg[i];
    for (int i = 0; i < n; i++) s += exp((double)lg[i] - m);
    return m + log(s) - lg[y];
}

static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static void print_model(const Model *m) {
    const SajbHeader *H = &m->hd;
    printf("\"model\":{\"dim\":%u,\"n_layers\":%u,\"n_live\":%u,\"hidden\":%u,\"vocab\":%u,\"head_bits\":%u,"
           "\"k_bits\":%u,\"v_bits\":%u,\"sinks\":%u,\"window\":%u,\"full_cache\":%u,\"file_bytes\":%u,"
           "\"weights_bytes\":%u,\"arena_bytes\":%u,\"persist_bytes\":%u,\"kv_bytes\":%u}",
           H->dim, H->n_layers, H->n_live, H->hidden_dim, H->vocab, H->head_bits, H->k_bits, H->v_bits, H->sinks,
           H->window, H->full_cache, H->file_bytes, H->weights_bytes, H->arena_bytes, H->persist_bytes, H->kv_bytes);
}

/* ------------------------------------------------------------------ modes */
static int cmd_logits(int argc, char **argv) {
    if (argc < 6) return 2;
    Opts o;
    parse_opts(argc, argv, &o);
    Model m;
    if (!saja_load(&m, argv[2], o.ops, o.act)) return 1;
    m.ckern = o.ckern;
    size_t nb;
    int32_t *tok = read_file(argv[3], &nb);
    int n = atoi(argv[4]);
    FILE *f = fopen(argv[5], "wb");
    for (int t = 0; t < n; t++) fwrite(saja_forward(&m, tok[t], t), sizeof(float), m.hd.vocab, f);
    fclose(f);
    printf("{\"tokens\":%d,", n);
    print_model(&m);
    printf("}\n");
    return 0;
}

static int cmd_ppl(int argc, char **argv) {
    if (argc < 7) return 2;
    Opts o;
    parse_opts(argc, argv, &o);
    Model m;
    if (!saja_load(&m, argv[2], o.ops, o.act)) return 1;
    size_t nb;
    int32_t *X = read_file(argv[3], &nb), *Y = read_file(argv[4], &nb);
    int nwin = atoi(argv[5]), len = atoi(argv[6]);
    double s = 0, t0 = now_ns();
    long ntok = 0;
    m.ckern = o.ckern;
    if (o.nll_out || o.argmax_out) {               /* clustering validation: per-window NLL + greedy tokens */
        FILE *fn = o.nll_out ? fopen(o.nll_out, "wb") : NULL, *fa = o.argmax_out ? fopen(o.argmax_out, "wb") : NULL;
        if ((o.nll_out && !fn) || (o.argmax_out && !fa)) { perror("ppl output"); return 1; }
        uint16_t *am = malloc(sizeof(uint16_t) * len);
        for (int w = 0; w < nwin; w++) {
            saja_reset(&m);
            double sw = 0;
            for (int t = 0; t < len; t++) {
                const float *lg = saja_forward(&m, X[(size_t)w * len + t], t);
                sw += nll(lg, m.hd.vocab, Y[(size_t)w * len + t]);
                am[t] = (uint16_t)argmax(lg, m.hd.vocab);
                ntok++;
            }
            s += sw;
            double mw = sw / len;
            if (fn) fwrite(&mw, sizeof mw, 1, fn);
            if (fa) fwrite(am, sizeof(uint16_t), len, fa);
        }
        if (fn) fclose(fn);
        if (fa) fclose(fa);
        free(am);
    } else
    for (int w = 0; w < nwin; w++) {
        saja_reset(&m);
        for (int t = 0; t < len; t++) { s += nll(saja_forward(&m, X[(size_t)w * len + t], t), m.hd.vocab, Y[(size_t)w * len + t]); ntok++; }
    }
    printf("{\"windows\":%d,\"len\":%d,\"tokens\":%ld,\"nll_sum\":%.10f,\"ppl\":%.6f,\"seconds\":%.2f,\"impl\":\"%s\",\"act\":\"%s\"}\n",
           nwin, len, ntok, s, exp(s / ntok), (now_ns() - t0) / 1e9, o.ops->name, o.act == ACT_A8 ? "a8" : "f32");
    return 0;
}

static int cmd_bench(int argc, char **argv) {
    if (argc < 5) return 2;
    Opts o;
    parse_opts(argc, argv, &o);
    Model m;
    if (!saja_load(&m, argv[2], o.ops, o.act)) return 1;
    int ntok = atoi(argv[3]), reps = atoi(argv[4]);
    if (m.hd.full_cache && ntok > (int)m.hd.window) ntok = m.hd.window;
    m.profile = o.profile;
    m.ckern = o.ckern;
    Pmu p;
    pmu_open(&p);
    double *per = malloc(sizeof(double) * ntok * reps), *runs = malloc(sizeof(double) * reps);
    uint64_t cyc = 0, ins = 0, mis = 0;
    /* warm-up: ~0.5 s of decoding so the ondemand governor reaches the top clock and caches are warm */
    double tw = now_ns();
    while (now_ns() - tw < 5e8) {
        saja_reset(&m);
        for (int t = 0, tok = 1; t < 32; t++) tok = argmax(saja_forward(&m, tok, t), m.hd.vocab);
    }
    memset(m.prof_ns, 0, sizeof m.prof_ns);
    for (int r = 0; r < reps; r++) {
        saja_reset(&m);
        int tok = 1;
        pmu_start(&p);
        double t0 = now_ns();
        for (int t = 0; t < ntok; t++) {
            double a = now_ns();
            tok = argmax(saja_forward(&m, tok, t), m.hd.vocab);
            per[(size_t)r * ntok + t] = now_ns() - a;
        }
        runs[r] = now_ns() - t0;
        PmuRead pr = pmu_stop(&p);
        cyc += pr.v[0]; ins += pr.v[1]; mis += pr.v[2];
    }
    /* per-position median over reps, then summaries */
    double *col = malloc(sizeof(double) * reps), *med = malloc(sizeof(double) * ntok);
    for (int t = 0; t < ntok; t++) {
        for (int r = 0; r < reps; r++) col[r] = per[(size_t)r * ntok + t];
        qsort(col, reps, sizeof(double), cmp_d);
        med[t] = col[reps / 2];
    }
    qsort(runs, reps, sizeof(double), cmp_d);
    double total = (double)ntok * reps;
    printf("{\"impl\":\"%s\",\"act\":\"%s\",\"tokens\":%d,\"reps\":%d,\"ms_per_token_median_run\":%.5f,",
           o.ops->name, o.act == ACT_A8 ? "a8" : "f32", ntok, reps, runs[reps / 2] / 1e6 / ntok);
    if (o.spread) {                                /* clustering validation: spread of the runs + kernel choice */
        printf("\"ms_per_token_min_run\":%.5f,\"ms_per_token_max_run\":%.5f,\"ms_per_token_runs\":[",
               runs[0] / 1e6 / ntok, runs[reps - 1] / 1e6 / ntok);
        for (int r = 0; r < reps; r++) printf("%s%.5f", r ? "," : "", runs[r] / 1e6 / ntok);
        printf("],\"ckern\":%d,\"n_v2_tensors\":%d,", (int)o.ckern, m.n_v2);
    }
    printf("\"per_position_ms\":[");
    for (int t = 0; t < ntok; t++) printf("%s%.4f", t ? "," : "", med[t] / 1e6);
    printf("],\"pmu\":{\"ok\":%d,\"cycles_per_token\":%.0f,\"instructions_per_token\":%.0f,\"cache_misses_per_token\":%.1f,\"ipc\":%.3f,"
           "\"ghz_effective\":%.3f},", p.ok, cyc / total, ins / total, mis / total, cyc ? (double)ins / cyc : 0,
           cyc / (runs[reps / 2] * reps / 1e9 * 1e9) * 1e0);
    printf("\"profile_ms_per_token\":{\"attn_matvec\":%.5f,\"attention_kv\":%.5f,\"mlp_matvec\":%.5f,\"classifier\":%.5f,\"other\":%.5f},",
           m.prof_ns[P_ATTN_MV] / 1e6 / total, m.prof_ns[P_ATTN] / 1e6 / total, m.prof_ns[P_MLP_MV] / 1e6 / total,
           m.prof_ns[P_HEAD] / 1e6 / total, m.prof_ns[P_OTHER] / 1e6 / total);
    printf("\"peak_rss_kb\":%ld,", peak_rss_kb());
    print_model(&m);
    printf("}\n");
    return 0;
}

static int cmd_gen(int argc, char **argv) {
    if (argc < 6) return 2;
    Opts o;
    parse_opts(argc, argv, &o);
    Model m;
    if (!saja_load(&m, argv[2], o.ops, o.act)) return 1;
    int ntok = atoi(argv[3]);
    unsigned seed = (unsigned)atoi(argv[4]);
    float temp = (float)atof(argv[5]);
    m.ckern = o.ckern;
    if (m.hd.full_cache && ntok > (int)m.hd.window) ntok = m.hd.window;
    srand(seed);
    int tok = 1;
    printf("{\"tokens\":[1");
    for (int t = 0; t < ntok; t++) {
        float *lg = saja_forward(&m, tok, t);
        double mx = lg[0], s = 0, u = (double)rand() / ((double)RAND_MAX + 1.0);
        for (uint32_t i = 1; i < m.hd.vocab; i++) if (lg[i] > mx) mx = lg[i];
        for (uint32_t i = 0; i < m.hd.vocab; i++) s += exp((lg[i] - mx) / temp);
        double c = 0;
        tok = m.hd.vocab - 1;
        for (uint32_t i = 0; i < m.hd.vocab; i++) { c += exp((lg[i] - mx) / temp) / s; if (u < c) { tok = (int)i; break; } }
        printf(",%d", tok);
    }
    printf("]}\n");
    return 0;
}

static int cmd_kbench(int argc, char **argv) {
    if (argc < 6) return 2;
    Opts o;
    parse_opts(argc, argv, &o);
    int K = atoi(argv[2]), N = atoi(argv[3]), bits = atoi(argv[4]), reps = atoi(argv[5]);
    if (bits != 32 && K % GS) { printf("{\"error\":\"K %% 32\"}\n"); return 1; }
    size_t wb = bits == 32 ? (size_t)N * K * 4 : (size_t)N * (K / GS) * group_bytes(bits);
    float *x = malloc(sizeof(float) * K), *y = malloc(sizeof(float) * N), *sc = malloc(sizeof(float) * N * (K / GS + 1));
    float *xs = malloc(sizeof(float) * (K / GS + 1));
    int8_t *xq = malloc(K);
    uint8_t *w = malloc(wb);
    uint32_t r = 12345u;
    for (size_t i = 0; i < wb; i++) { r = r * 1664525u + 1013904223u; w[i] = (uint8_t)(r >> 24); }
    for (int i = 0; i < K; i++) { r = r * 1664525u + 1013904223u; x[i] = (float)(r >> 8) / 8388608.f - 1.f; }
    if (bits == 32) for (size_t i = 0; i < wb / 4; i++) ((float *)w)[i] = ((int)(w[i] & 127) - 64) / 64.f;
    for (int i = 0; i < N * (K / GS); i++) sc[i] = 0.01f;
    const Ops *op = o.ops;
    /* clustering validation: clustered (kind c, any byte is a valid index code) or fp16-scale (kind qh) kernels */
    if (o.kind != TK_Q && (o.act == ACT_A8 || (o.kind == TK_C ? (bits != 4 && bits != 3) : (bits != 8 && bits != 4 && bits != 3)))) {
        printf("{\"error\":\"kind c: bits 4|3, kind qh: bits 8|4|3, W-only\"}\n");
        return 1;
    }
    float cb[16];
    for (int c = 0; c < 16; c++) cb[c] = ((float)c - 7.5f) / 64.f;      /* sorted, like assign_nearest's codebook */
    __fp16 *sch = malloc(sizeof(__fp16) * N * (K / GS + 1));
    for (int i = 0; i < N * (K / GS); i++) sch[i] = (__fp16)0.01f;
    CKern ck = o.ckern == CK_AUTO ? (op == &OPS_SCALAR ? CK_GATHER : CK_TBL) : o.ckern;
    MvC cf = ck == CK_TBL ? mv_c_tbl : ck == CK_BUCKET ? mv_c_bucket : mv_c_gather;
    MvQh qf = op == &OPS_SCALAR ? mv_qh_scalar : mv_qh_neon;
    const char *kname = o.kind == TK_C ? (ck == CK_TBL ? "tbl" : ck == CK_BUCKET ? "bucket" : "gather") : op->name;
#define RUN() do { if (o.kind == TK_C) cf(y, x, w, cb, N, K, bits); \
                   else if (o.kind == TK_QH) qf(y, x, w, sch, N, K, bits); \
                   else if (bits == 32) op->mv_f32(y, x, (float *)w, N, K); \
                   else if (o.act == ACT_A8) { op->quant_act(xq, xs, x, K); op->mv_qa8(y, xq, xs, w, sc, N, K, bits); } \
                   else op->mv_qf(y, x, w, sc, N, K, bits); } while (0)
    double tw = now_ns();
    while (now_ns() - tw < 2e8) RUN();                  /* warm-up (clock ramp, caches) */
    Pmu p;
    pmu_open(&p);
    double best = 1e30, *t = malloc(sizeof(double) * reps), *cpcs = malloc(sizeof(double) * reps);
    int calls = 1;
    { double a = now_ns(); RUN(); double one = now_ns() - a; calls = one > 0 ? (int)(2e6 / one) + 1 : 1000; }
    uint64_t cyc = 0, ins = 0;
    for (int k = 0; k < reps; k++) {
        pmu_start(&p);
        double a = now_ns();
        for (int c = 0; c < calls; c++) RUN();
        t[k] = (now_ns() - a) / calls;
        PmuRead pr = pmu_stop(&p);
        cyc += pr.v[0]; ins += pr.v[1];
        cpcs[k] = (double)pr.v[0] / calls;
        if (t[k] < best) best = t[k];
    }
    qsort(t, reps, sizeof(double), cmp_d);
    qsort(cpcs, reps, sizeof(double), cmp_d);
    double macs = (double)N * K, cpc = p.ok ? (double)cyc / ((double)reps * calls) : 0;
    if (o.spread || o.kind != TK_Q) {              /* clustering validation: per-repeat cycles/MAC, spread, kind */
        printf("{\"K\":%d,\"N\":%d,\"bits\":%d,\"kind\":\"%s\",\"impl\":\"%s\",\"act\":\"f32\",\"median_us\":%.4f,\"min_us\":%.4f,"
               "\"max_us\":%.4f,\"cycles_per_call\":%.0f,\"cycles_per_mac\":%.4f,\"cycles_per_mac_median\":%.4f,"
               "\"cycles_per_mac_min\":%.4f,\"cycles_per_mac_max\":%.4f,\"ipc\":%.3f,\"reps\":%d,\"calls\":%d,\"weight_bytes\":%zu,\"sink\":%g}\n",
               K, N, bits, o.kind == TK_C ? "c" : o.kind == TK_QH ? "qh" : "q", kname,
               t[reps / 2] / 1e3, best / 1e3, t[reps - 1] / 1e3, cpc, cpc / macs,
               cpcs[reps / 2] / macs, cpcs[0] / macs, cpcs[reps - 1] / macs, cyc ? (double)ins / cyc : 0, reps, calls, wb,
               (double)y[0]);
        return 0;
    }
    printf("{\"K\":%d,\"N\":%d,\"bits\":%d,\"impl\":\"%s\",\"act\":\"%s\",\"median_us\":%.4f,\"min_us\":%.4f,"
           "\"cycles_per_call\":%.0f,\"cycles_per_mac\":%.4f,\"ipc\":%.3f,\"gmac_s\":%.3f,\"weight_bytes\":%zu,\"gb_s\":%.3f,\"sink\":%g}\n",
           K, N, bits, op->name, bits == 32 ? "f32" : (o.act == ACT_A8 ? "a8" : "f32"), t[reps / 2] / 1e3, best / 1e3,
           cpc, cpc / macs, cyc ? (double)ins / cyc : 0, macs / t[reps / 2], wb, wb / t[reps / 2], (double)y[0]);
    return 0;
}

/* HK2 (clustering validation): clustered (gather / tbl / bucket, k16 / k8) and fp16-scale INT kernels (scalar / NEON,
 * 8 / 4 / 3 bits) against a double-precision reference on random shapes, codes, codebooks and activations.
 * Pass: max |y - y_ref| <= 1e-5 * max |y_ref| for every kernel and shape. */
static uint32_t lcg(uint32_t *r) { *r = *r * 1664525u + 1013904223u; return *r >> 8; }

static int cmd_ktest(int argc, char **argv) {
    if (argc < 4) return 2;
    int nshapes = atoi(argv[2]);
    uint32_t r = (uint32_t)atoi(argv[3]) * 2654435761u + 1u;
    const char *cname[3] = {"gather", "tbl", "bucket"};
    MvC cfun[3] = {mv_c_gather, mv_c_tbl, mv_c_bucket};
    const char *qname[2] = {"qh_scalar", "qh_neon"};
    MvQh qfun[2] = {mv_qh_scalar, mv_qh_neon};
    double worst = 0;
    int fails = 0;
    printf("{\"tests\":[");
    for (int s = 0; s < nshapes; s++) {
        int K = GS * (1 + (int)(lcg(&r) % 64)), N = 1 + (int)(lcg(&r) % 300);   /* N not always a multiple of 4 */
        float *x = malloc(sizeof(float) * K), *y = malloc(sizeof(float) * N), cb[16];
        double *yr = malloc(sizeof(double) * N);
        for (int i = 0; i < K; i++) x[i] = (float)lcg(&r) / 8388608.f - 1.f;
        for (int bits = 3; bits <= 8; bits++) {
            if (bits != 3 && bits != 4 && bits != 8) continue;
            size_t wb = (size_t)N * (K / GS) * group_bytes(bits);
            uint8_t *w = malloc(wb);
            for (size_t i = 0; i < wb; i++) w[i] = (uint8_t)lcg(&r);
            int G = K / GS, gb = group_bytes(bits);
            if (bits != 8) {                         /* clustered, k = 2^bits */
                int k = 1 << bits;
                for (int c = 0; c < k; c++) cb[c] = (float)lcg(&r) / 8388608.f - 1.f;
                for (int a = 1; a < k; a++) for (int b = a; b > 0 && cb[b] < cb[b - 1]; b--) { float t = cb[b]; cb[b] = cb[b - 1]; cb[b - 1] = t; }
                double ymax = 0;
                for (int n = 0; n < N; n++) {
                    double acc = 0;
                    uint8_t u[GS];
                    for (int g = 0; g < G; g++) {
                        unpack_idx_scalar(u, w + ((size_t)n * G + g) * gb, bits);
                        for (int i = 0; i < GS; i++) acc += (double)cb[u[i]] * x[g * GS + i];
                    }
                    yr[n] = acc;
                    if (fabs(acc) > ymax) ymax = fabs(acc);
                }
                for (int v = 0; v < 3; v++) {
                    cfun[v](y, x, w, cb, N, K, bits);
                    double e = 0;
                    for (int n = 0; n < N; n++) if (fabs(y[n] - yr[n]) > e) e = fabs(y[n] - yr[n]);
                    double rel = ymax > 0 ? e / ymax : e;
                    int ok = rel <= 1e-5;
                    fails += !ok;
                    if (rel > worst) worst = rel;
                    printf("%s{\"K\":%d,\"N\":%d,\"kind\":\"c\",\"k\":%d,\"kernel\":\"%s\",\"rel_err\":%.3e,\"pass\":%d}",
                           s || bits != 3 || v ? "," : "", K, N, k, cname[v], rel, ok);
                }
            }
            {                                        /* INT codes with fp16 scales */
                __fp16 *sh = malloc(sizeof(__fp16) * N * G);
                for (int i = 0; i < N * G; i++) sh[i] = (__fp16)(0.001f + (float)lcg(&r) / 16777216.f * 0.05f);
                double ymax = 0;
                for (int n = 0; n < N; n++) {
                    double acc = 0;
                    int8_t q[GS];
                    for (int g = 0; g < G; g++) {
                        unpack_group_scalar(q, w + ((size_t)n * G + g) * gb, bits);
                        double d = 0;
                        for (int i = 0; i < GS; i++) d += (double)q[i] * x[g * GS + i];
                        acc += d * (double)(float)sh[(size_t)n * G + g];
                    }
                    yr[n] = acc;
                    if (fabs(acc) > ymax) ymax = fabs(acc);
                }
                for (int v = 0; v < 2; v++) {
                    qfun[v](y, x, w, sh, N, K, bits);
                    double e = 0;
                    for (int n = 0; n < N; n++) if (fabs(y[n] - yr[n]) > e) e = fabs(y[n] - yr[n]);
                    double rel = ymax > 0 ? e / ymax : e;
                    int ok = rel <= 1e-5;
                    fails += !ok;
                    if (rel > worst) worst = rel;
                    printf(",{\"K\":%d,\"N\":%d,\"kind\":\"qh\",\"bits\":%d,\"kernel\":\"%s\",\"rel_err\":%.3e,\"pass\":%d}",
                           K, N, bits, qname[v], rel, ok);
                }
                free(sh);
            }
            free(w);
        }
        free(x); free(y); free(yr);
    }
    printf("],\"shapes\":%d,\"worst_rel_err\":%.3e,\"fails\":%d,\"pass\":%d}\n", nshapes, worst, fails, fails == 0);
    return fails ? 3 : 0;
}

static int cmd_info(int argc, char **argv) {
    if (argc < 3) return 2;
    Model m;
    if (!saja_load(&m, argv[2], &OPS_NEON, ACT_F32)) return 1;
    printf("{");
    print_model(&m);
    printf(",\"peak_rss_kb\":%ld}\n", peak_rss_kb());
    return 0;
}

int main(int argc, char **argv) {
    int rc = 2;
    if (argc >= 2) {
        if (!strcmp(argv[1], "info")) rc = cmd_info(argc, argv);
        else if (!strcmp(argv[1], "logits")) rc = cmd_logits(argc, argv);
        else if (!strcmp(argv[1], "ppl")) rc = cmd_ppl(argc, argv);
        else if (!strcmp(argv[1], "bench")) rc = cmd_bench(argc, argv);
        else if (!strcmp(argv[1], "gen")) rc = cmd_gen(argc, argv);
        else if (!strcmp(argv[1], "kbench")) rc = cmd_kbench(argc, argv);
        else if (!strcmp(argv[1], "ktest")) rc = cmd_ktest(argc, argv);
    }
    if (rc == 2) fprintf(stderr, "usage: saja info|logits|ppl|bench|gen|kbench|ktest ... (see main.c)\n");
    return rc;
}
