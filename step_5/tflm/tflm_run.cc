// tflm_run.cc - TensorFlow Lite Micro runner for the Step 5 TinyML baseline (decode-step .tflite models).
//
//   tflm_run bench <model.tflite> <arena_mb> <ntok> <reps>      latency per decode step, arena_used_bytes, PMU
//   tflm_run ppl   <model.tflite> <arena_mb> <x.i32> <y.i32> <nwin> <len>   held-out PPL (host keeps the KV cache)
//
// The model has inputs token [1], pos [1], k_cache [L,256,D], v_cache [L,256,D] and outputs logits, k_new, v_new
// (looked up through the model's SignatureDef). For the full-integer model the cache is INT8 with the input
// tensor's quantization; k_new / v_new are requantized from the output scale to the input scale on the host.
// Everything lives in ONE static tensor arena (TFLM); the cache tensors are part of that arena.
#include <linux/perf_event.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

static double now_ns() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e9 + t.tv_nsec;
}

static std::vector<uint8_t> read_file(const char* p) {
  FILE* f = fopen(p, "rb");
  if (!f) { perror(p); exit(1); }
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> b(n);
  if (fread(b.data(), 1, n, f) != (size_t)n) { perror(p); exit(1); }
  fclose(f);
  return b;
}

static int perf_open(uint64_t cfg, int group) {
  perf_event_attr a;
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

struct Runner {
  std::vector<uint8_t> model_buf;
  uint8_t* arena = nullptr;
  size_t arena_bytes = 0;
  const tflite::Model* model = nullptr;
  tflite::MicroMutableOpResolver<64> resolver;
  tflite::MicroInterpreter* interp = nullptr;
  TfLiteTensor *tok = nullptr, *pos = nullptr, *kc = nullptr, *vc = nullptr, *logits = nullptr, *kn = nullptr, *vn = nullptr;
  int L = 0, CAP = 0, D = 0, V = 0;

  void add_ops() {
    resolver.AddFullyConnected(); resolver.AddGather(); resolver.AddMul(); resolver.AddAdd(); resolver.AddSub();
    resolver.AddRsqrt(); resolver.AddMean(); resolver.AddReshape(); resolver.AddStridedSlice(); resolver.AddPack();
    resolver.AddUnpack(); resolver.AddTranspose(); resolver.AddBatchMatMul(); resolver.AddSoftmax(); resolver.AddLogistic();
    resolver.AddQuantize(); resolver.AddDequantize(); resolver.AddEqual(); resolver.AddLessEqual(); resolver.AddCast();
    resolver.AddExpandDims(); resolver.AddConcatenation(); resolver.AddSquaredDifference(); resolver.AddSum();
    resolver.AddSqrt(); resolver.AddDiv(); resolver.AddNeg(); resolver.AddSlice(); resolver.AddSplit();
    resolver.AddSelectV2(); resolver.AddMaximum(); resolver.AddMinimum(); resolver.AddShape(); resolver.AddFill();
    resolver.AddLess(); resolver.AddGreater(); resolver.AddSquare(); resolver.AddGatherNd(); resolver.AddZerosLike();
    resolver.AddNotEqual(); resolver.AddGreaterEqual(); resolver.AddLog(); resolver.AddExp(); resolver.AddMirrorPad();
  }

  TfLiteTensor* by_sig(bool input, const char* name) {
    auto* sd = model->signature_defs();
    if (!sd || sd->size() == 0) { fprintf(stderr, "model has no SignatureDef\n"); exit(1); }
    auto* list = input ? sd->Get(0)->inputs() : sd->Get(0)->outputs();
    auto* sg = model->subgraphs()->Get(0);
    auto* io = input ? sg->inputs() : sg->outputs();
    for (unsigned i = 0; i < list->size(); i++) {
      if (strcmp(list->Get(i)->name()->c_str(), name)) continue;
      unsigned ti = list->Get(i)->tensor_index();
      for (unsigned j = 0; j < io->size(); j++)
        if ((unsigned)io->Get(j) == ti) return input ? interp->input(j) : interp->output(j);
    }
    fprintf(stderr, "signature tensor %s not found\n", name);
    exit(1);
  }

  void load(const char* path, size_t arena_mb) {
    model_buf = read_file(path);
    model = tflite::GetModel(model_buf.data());
    arena_bytes = arena_mb << 20;
    arena = (uint8_t*)aligned_alloc(16, arena_bytes);   // THE tensor arena
    add_ops();
    interp = new tflite::MicroInterpreter(model, resolver, arena, arena_bytes);
    if (interp->AllocateTensors() != kTfLiteOk) { fprintf(stderr, "AllocateTensors failed\n"); exit(1); }
    tok = by_sig(true, "token"); pos = by_sig(true, "pos"); kc = by_sig(true, "k_cache"); vc = by_sig(true, "v_cache");
    logits = by_sig(false, "logits"); kn = by_sig(false, "k_new"); vn = by_sig(false, "v_new");
    L = kc->dims->data[0]; CAP = kc->dims->data[1]; D = kc->dims->data[2]; V = logits->dims->data[logits->dims->size - 1];
  }

  // The KV cache lives in HOST buffers and is copied into the input tensors before every Invoke(): TFLM's
  // memory planner reuses an input tensor's arena bytes for intermediates once the input has been consumed,
  // so input tensors do not keep their contents across invocations (first version kept the cache in the
  // input tensors -> corrupted cache, PPL in the hundreds).
  std::vector<uint8_t> hk, hv;
  size_t cache_bytes() const { return (size_t)L * CAP * D * (kc->type == kTfLiteInt8 ? 1 : 4); }

  void reset() {
    hk.assign(cache_bytes(), 0);
    hv.assign(cache_bytes(), 0);
    if (kc->type == kTfLiteInt8) {
      memset(hk.data(), kc->params.zero_point, hk.size());
      memset(hv.data(), vc->params.zero_point, hv.size());
    }
  }

  void put(std::vector<uint8_t>& host, const TfLiteTensor* cache, const TfLiteTensor* nw, int t) {
    for (int l = 0; l < L; l++) {
      size_t dst = ((size_t)l * CAP + t) * D, src = (size_t)l * D;
      if (cache->type == kTfLiteInt8) {
        float so = nw->params.scale, si = cache->params.scale;
        int zo = nw->params.zero_point, zi = cache->params.zero_point;
        int8_t* h = (int8_t*)host.data();
        for (int i = 0; i < D; i++) {
          float f = (nw->data.int8[src + i] - zo) * so;
          long q = lrintf(f / si) + zi;
          h[dst + i] = (int8_t)std::min(127L, std::max(-128L, q));
        }
      } else {
        memcpy((float*)host.data() + dst, nw->data.f + src, sizeof(float) * D);
      }
    }
  }

  const float* step(int token, int t, std::vector<float>& lg) {
    memcpy(kc->data.raw, hk.data(), hk.size());
    memcpy(vc->data.raw, hv.data(), hv.size());
    tok->data.i32[0] = token;
    pos->data.i32[0] = t;
    if (interp->Invoke() != kTfLiteOk) { fprintf(stderr, "Invoke failed\n"); exit(1); }
    put(hk, kc, kn, t);
    put(hv, vc, vn, t);
    lg.resize(V);
    for (int i = 0; i < V; i++)
      lg[i] = logits->type == kTfLiteInt8 ? (logits->data.int8[i] - logits->params.zero_point) * logits->params.scale
                                          : logits->data.f[i];
    return lg.data();
  }
};

static long vm_hwm_kb() {   // peak RSS of this program (VmHWM resets at exec)
  FILE* f = fopen("/proc/self/status", "r");
  char line[256];
  long kb = -1;
  while (f && fgets(line, sizeof line, f))
    if (!strncmp(line, "VmHWM:", 6)) { kb = atol(line + 6); break; }
  if (f) fclose(f);
  return kb;
}

static void pin(int cpu) {
  cpu_set_t s;
  CPU_ZERO(&s);
  CPU_SET(cpu, &s);
  sched_setaffinity(0, sizeof s, &s);
}

int main(int argc, char** argv) {
  if (argc < 5) { fprintf(stderr, "usage: see tflm_run.cc\n"); return 2; }
  std::string mode = argv[1];
  pin(3);
  Runner r;
  r.load(argv[2], (size_t)atoi(argv[3]));
  std::vector<float> lg;
  long rss0;
  { rusage u; getrusage(RUSAGE_SELF, &u); rss0 = u.ru_maxrss; }
  if (mode == "bench") {
    int ntok = atoi(argv[4]), reps = atoi(argv[5]);
    double tw = now_ns();
    while (now_ns() - tw < 5e8) { r.reset(); for (int t = 0; t < 16; t++) r.step(1, t, lg); }   // warm-up / clock ramp
    int fd0 = perf_open(PERF_COUNT_HW_CPU_CYCLES, -1), fd1 = fd0 >= 0 ? perf_open(PERF_COUNT_HW_INSTRUCTIONS, fd0) : -1;
    (void)fd1;
    std::vector<double> runs;
    uint64_t cyc = 0, ins = 0;
    for (int k = 0; k < reps; k++) {
      r.reset();
      if (fd0 >= 0) { ioctl(fd0, PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP); ioctl(fd0, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP); }
      double a = now_ns();
      int tok = 1;
      for (int t = 0; t < ntok; t++) {
        const float* l = r.step(tok, t, lg);
        tok = (int)(std::max_element(l, l + r.V) - l);
      }
      runs.push_back((now_ns() - a) / ntok);
      if (fd0 >= 0) {
        ioctl(fd0, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
        struct { uint64_t nr, v[2]; } rd = {0, {0, 0}};
        if (read(fd0, &rd, sizeof rd) > 0) { cyc += rd.v[0]; ins += rd.v[1]; }
      }
    }
    std::sort(runs.begin(), runs.end());
    rusage u;
    getrusage(RUSAGE_SELF, &u);
    double tot = (double)ntok * reps;
    printf("{\"runtime\":\"tflm\",\"tokens\":%d,\"reps\":%d,\"ms_per_token_median_run\":%.5f,\"arena_used_bytes\":%zu,\"host_kv_bytes\":%zu,"
           "\"model_bytes\":%zu,\"cycles_per_token\":%.0f,\"instructions_per_token\":%.0f,\"ipc\":%.3f,\"peak_rss_kb\":%ld,"
           "\"cache_dtype\":\"%s\",\"L\":%d,\"cap\":%d,\"dim\":%d}\n",
           ntok, reps, runs[runs.size() / 2] / 1e6, r.interp->arena_used_bytes(), 2 * r.cache_bytes(), r.model_buf.size(), cyc / tot, ins / tot,
           cyc ? (double)ins / cyc : 0.0, vm_hwm_kb(), r.kc->type == kTfLiteInt8 ? "int8" : "float32", r.L, r.CAP, r.D);
  } else if (mode == "ppl") {
    auto X = read_file(argv[4]), Y = read_file(argv[5]);
    int nwin = atoi(argv[6]), len = atoi(argv[7]);
    const int32_t *x = (const int32_t*)X.data(), *y = (const int32_t*)Y.data();
    double s = 0, a = now_ns();
    long n = 0;
    for (int w = 0; w < nwin; w++) {
      r.reset();
      for (int t = 0; t < len; t++) {
        const float* l = r.step(x[(size_t)w * len + t], t, lg);
        double m = *std::max_element(l, l + r.V), z = 0;
        for (int i = 0; i < r.V; i++) z += std::exp((double)l[i] - m);
        s += m + std::log(z) - l[y[(size_t)w * len + t]];
        n++;
      }
    }
    printf("{\"runtime\":\"tflm\",\"windows\":%d,\"tokens\":%ld,\"ppl\":%.6f,\"seconds\":%.1f,\"arena_used_bytes\":%zu}\n",
           nwin, n, std::exp(s / n), (now_ns() - a) / 1e9, r.interp->arena_used_bytes());
  }
  (void)rss0;
  return 0;
}
