"""Step 5 clustering validation - the Pi 4 part (STEP5_CLUSTER_PLAN.md section 4). Pure Python 3 (no NumPy).

    python3 step5_cluster_pi.py thermal            1 Hz thermal log (run detached, pinned to core 0)
    python3 step5_cluster_pi.py hk2                saja2 ktest (clustered / fp16-scale kernels vs a double reference)
    python3 step5_cluster_pi.py hk1                published .sajb: logits old binary vs saja2 (byte compare) + control bench
    python3 step5_cluster_pi.py kbench             cycles/MAC: FP32 / INT8 / INT4 / INT3 / qh / k16 / k8 (a)(b)(c)
    python3 step5_cluster_pi.py lut                portable Step 0 LUT on the Pi (step0_build_lut.py --compiler gcc)
    python3 step5_cluster_pi.py bench              P1 / P2 artifacts: NEON W-only ms/token (H4), profile split, peak RSS
    python3 step5_cluster_pi.py ppl                P1 / P2 (+ P3) artifacts: 512-window PPL, per-window NLL, greedy tokens
    python3 step5_cluster_pi.py mem                saja2 info of every new file (file, arena, VmHWM after load)
    python3 step5_cluster_pi.py all                hk2, hk1, kbench, lut, bench, ppl, mem (timed work first)

Every timed command runs pinned to core 3 and records the throttle register and temperature before and after, plus
its wall-clock window; the report checks HK5 against thermal.csv. Every stage is resumable (rows already in its JSON
are kept). The published binary ~/saja/step_5/runtime/saja and published results are not touched.
"""
from __future__ import annotations

import concurrent.futures as cf
import filecmp
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.home() / "saja"
S5 = ROOT / "step_5"
OLD = S5 / "runtime" / "saja"                       # published binary (HK1 "old")
NEW = S5 / "runtime_c" / "saja2"                    # this work's binary
SAJB = ROOT / "sajb"                                # published .sajb files
CL = ROOT / "sajb_cluster"                          # new files (Kaggle step5cluster output, <model>/<artifact>.sajb)
DATA = ROOT / "data"
RES = ROOT / "results" / "clustering"
LUTCODE = ROOT / "code_c" / "step_0"                # current Step 0 LUT builder (copied, unchanged)
MODELS = ["tinystories-1m", "tinystories-3m", "tinystories-8m"]
CONTROLS = ["esp32s3", "F15", "F12"]
SHAPES = [(128, 128), (192, 192), (352, 128), (128, 352), (256, 256), (512, 192), (192, 512), (256, 704), (704, 256),
          (128, 2048), (192, 2048), (256, 2048)]     # K x N of the published kbench (STEP5_REPORT.md section 3)
CPU = "3"
WORKERS = int(os.environ.get("SAJA_PPL_WORKERS", 3))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)


def jload(p, default):
    return json.loads(p.read_text()) if p.exists() else default


def thermal_state():
    t = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True).stdout.strip()
    f = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True).stdout.strip()
    return float(t.split("=")[1].rstrip("'C")), f.split("=")[1]


def timed(cmd):
    """Run one timed command; JSON stdout + thermal state and wall-clock window."""
    t_b, f_b = thermal_state()
    t0 = time.time()
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    t1 = time.time()
    t_a, f_a = thermal_state()
    if r.returncode:
        raise RuntimeError(f"{cmd}: exit {r.returncode}: {r.stderr[-500:]}")
    out = json.loads(r.stdout)
    out["_thermal"] = dict(t0=t0, t1=t1, temp_before=t_b, temp_after=t_a, throttled_before=f_b, throttled_after=f_a)
    return out


def artifacts(pairs=("P1", "P2")):
    """(model, artifact name, path) of the new files, P1 / P2 order: model, pair, budget, off, on."""
    out = []
    for m in MODELS:
        for p in pairs:
            for b in (("F15", "F12") if p != "P3" else ("esp32s3",)):
                for side in ("off", "on"):
                    f = CL / m / f"{p}_{b}_{side}.sajb"
                    if f.exists():
                        out.append((m, f.stem, f))
    return out


# ============================================================================== thermal log
def cmd_thermal():
    p = RES / "thermal.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with open(p, "a", buffering=1) as f:
        if new:
            f.write("unix_time,temp_c,throttled_hex,arm_hz\n")
        while True:
            t, fl = thermal_state()
            hz = subprocess.run(["vcgencmd", "measure_clock", "arm"], capture_output=True, text=True).stdout.strip().split("=")[-1]
            f.write(f"{time.time():.2f},{t},{fl},{hz}\n")
            time.sleep(1.0)


# ============================================================================== HK2
def cmd_hk2():
    r = subprocess.run([str(NEW), "ktest", "20", "0"], capture_output=True, text=True)
    out = json.loads(r.stdout)
    out["exit"] = r.returncode
    jdump(RES / "hk2" / "ktest.json", out)
    log(f"HK2: {len(out['tests'])} kernel x shape tests, worst rel err {out['worst_rel_err']:.2e}, fails {out['fails']} "
        f"-> {'PASS' if out['pass'] else 'FAIL'}")
    return out["pass"]


# ============================================================================== HK1
def cmd_hk1():
    path = RES / "hk1" / "hk1.json"
    out = jload(path, {"logits": [], "bench": []})
    done = {(r["model"], r["config"], r["act"]) for r in out["logits"]}
    tmp = RES / "hk1" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for f in sorted(SAJB.glob("tinystories-*/*.sajb")):
        m, c = f.parent.name, f.stem
        info = json.loads(subprocess.run([str(OLD), "info", str(f)], capture_output=True, text=True, check=True).stdout)
        n = 256 if info["model"]["full_cache"] else 512
        for act in ("f32", "a8"):
            if (m, c, act) in done:
                continue
            a, b = tmp / "old.f32", tmp / "new.f32"
            for binp, o in ((OLD, a), (NEW, b)):
                subprocess.run([str(binp), "logits", str(f), str(DATA / "val513.i32"), str(n), str(o), "--act", act],
                               capture_output=True, text=True, check=True)
            same = filecmp.cmp(a, b, shallow=False)
            out["logits"].append(dict(model=m, config=c, act=act, tokens=n, bytes=a.stat().st_size, identical=same))
            jdump(path, out)
        log(f"HK1 logits {m} {c}: " + ", ".join(f"{r['act']} {'identical' if r['identical'] else 'DIFFERENT'}"
                                                 for r in out["logits"] if r["model"] == m and r["config"] == c))
    bdone = {(r["model"], r["config"], r["act"]) for r in out["bench"]}
    for m in MODELS:
        for c in CONTROLS:
            for act in ("f32", "a8"):
                if (m, c, act) in bdone:
                    continue
                r = timed([NEW, "bench", SAJB / m / f"{c}.sajb", 256, 5, "--act", act, "--cpu", CPU, "--spread"])
                r.pop("per_position_ms", None)
                r.update(model=m, config=c)
                out["bench"].append(r)
                jdump(path, out)
                log(f"HK1 bench {m} {c} {act}: {r['ms_per_token_median_run']:.3f} ms/token "
                    f"[{r['ms_per_token_min_run']:.3f}, {r['ms_per_token_max_run']:.3f}] {r['_thermal']['throttled_after']}")
    ok = all(r["identical"] for r in out["logits"])
    log(f"HK1 logits: {sum(r['identical'] for r in out['logits'])}/{len(out['logits'])} identical -> {'PASS' if ok else 'FAIL'}")
    return ok


# ============================================================================== kbench (H1)
KB_ROWS = [("q", 32, "neon", None), ("q", 8, "neon", None), ("q", 4, "neon", None), ("q", 3, "neon", None),
           ("q", 4, "scalar", None), ("q", 3, "scalar", None), ("qh", 4, "neon", None), ("qh", 3, "neon", None),
           ("c", 4, "neon", "tbl"), ("c", 4, "scalar", "gather"), ("c", 4, "scalar", "bucket"),
           ("c", 3, "neon", "tbl"), ("c", 3, "scalar", "gather"), ("c", 3, "scalar", "bucket")]


def cmd_kbench(reps=7):
    path = RES / "kbench" / "kbench.json"
    out = jload(path, [])
    done = {(r["K"], r["N"], r["kind"], r["bits"], r["impl"]) for r in out}
    for K, N in SHAPES:
        for kind, bits, impl, ck in KB_ROWS:
            name = ck or impl
            if (K, N, kind, bits, name) in done:
                continue
            cmd = [NEW, "kbench", K, N, bits, reps, "--impl", impl, "--cpu", CPU, "--spread", "--kind", kind]
            if ck:
                cmd += ["--ckern", ck]
            r = timed(cmd)
            r["kind"] = kind
            out.append(r)
            jdump(path, out)
        log(f"kbench {K}x{N}: " + ", ".join(f"{r['kind']}{r['bits']}/{r['impl']} {r['cycles_per_mac_median']:.3f}"
                                            for r in out if r["K"] == K and r["N"] == N))


# ============================================================================== portable LUT (H2)
def cmd_lut():
    d = RES / "lut"
    if (d / "lut_rpi4_gcc_per_layer.csv").exists():
        log("LUT already built")
        return
    d.mkdir(parents=True, exist_ok=True)
    t_b, f_b = thermal_state()
    t0 = time.time()
    r = subprocess.run(["taskset", "-c", CPU, sys.executable, "step0_build_lut.py", "--compiler", "gcc", "--device", "rpi4_gcc",
                        "--out-dir", str(d)], cwd=LUTCODE, capture_output=True, text=True)
    t1 = time.time()
    t_a, f_a = thermal_state()
    (d / "build_lut.log").write_text(r.stdout + "\n--- stderr\n" + r.stderr)
    jdump(d / "lut_run.json", dict(exit=r.returncode, t0=t0, t1=t1, temp_before=t_b, temp_after=t_a, throttled_before=f_b,
                                   throttled_after=f_a, compiler="gcc", device="rpi4_gcc", cpu=CPU))
    log(f"LUT exit {r.returncode} in {t1 - t0:.0f} s, {f_b} -> {f_a}")
    zig = subprocess.run(["bash", "-lc", "command -v zig || python3 -c 'import ziglang' 2>/dev/null && echo ziglang"],
                         capture_output=True, text=True).stdout.strip()
    jdump(d / "zig.json", dict(available=bool(zig), found=zig or None, note="nothing installed; zig LUT only if already present"))


# ============================================================================== bench (H4)
def cmd_bench():
    path = RES / "bench" / "bench.json"
    out = jload(path, [])
    done = {(r["model"], r["artifact"], r.get("profile", False)) for r in out}
    for m, a, f in artifacts():
        for prof in (False, True):
            if (m, a, prof) in done:
                continue
            cmd = [NEW, "bench", f, 256, 5 if not prof else 1, "--cpu", CPU, "--spread"] + (["--profile"] if prof else [])
            r = timed(cmd)
            r.pop("per_position_ms", None)
            r.update(model=m, artifact=a, profile=prof)
            out.append(r)
            jdump(path, out)
            if not prof:
                log(f"bench {m} {a}: {r['ms_per_token_median_run']:.3f} ms/token [{r['ms_per_token_min_run']:.3f}, "
                    f"{r['ms_per_token_max_run']:.3f}], RSS {r['peak_rss_kb']} KB, {r['_thermal']['throttled_after']}")


# ============================================================================== PPL (HK4, H3, H3b)
def _ppl_job(job):
    m, a, f = job
    d = RES / "ppl" / m
    d.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([str(NEW), "ppl", str(f), str(DATA / "eval_x.i32"), str(DATA / "eval_y.i32"), "512", "256",
                        "--nll-out", str(d / f"{a}.nll.f64"), "--argmax-out", str(d / f"{a}.argmax.u16")],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{a}: {r.stderr[-400:]}")
    return dict(model=m, artifact=a, **json.loads(r.stdout))


def cmd_ppl(pairs=("P1", "P2", "P3")):
    path = RES / "ppl" / "ppl.json"
    out = jload(path, [])
    done = {(r["model"], r["artifact"]) for r in out}
    jobs = [j for j in artifacts(pairs) if (j[0], j[1]) not in done]
    jobs.sort(key=lambda j: -j[2].stat().st_size)
    log(f"PPL: {len(jobs)} runs, {WORKERS} workers")
    with cf.ProcessPoolExecutor(WORKERS) as ex:
        for r in ex.map(_ppl_job, jobs):
            out.append(r)
            jdump(path, out)
            log(f"{r['model']} {r['artifact']}: PPL {r['ppl']:.5f} ({r['seconds']:.0f} s)")


# ============================================================================== memory (H5)
def cmd_mem():
    path = RES / "mem" / "mem.json"
    out = []
    for m, a, f in artifacts(("P1", "P2", "P3")):
        r = json.loads(subprocess.run([str(NEW), "info", str(f)], capture_output=True, text=True, check=True).stdout)
        out.append(dict(model=m, artifact=a, file_bytes=f.stat().st_size, info=r["model"], load_vmhwm_kb=r["peak_rss_kb"]))
    jdump(path, out)
    log(f"mem: {len(out)} files")


def cmd_all():
    if not cmd_hk2():
        sys.exit("HK2 failed - stopping (plan section 5)")
    if not cmd_hk1():
        sys.exit("HK1 failed - stopping (plan section 5)")
    cmd_kbench()
    cmd_lut()
    cmd_bench()
    cmd_ppl()
    cmd_mem()
    log("CLUSTER_PI_DONE")


if __name__ == "__main__":
    {"thermal": cmd_thermal, "hk2": cmd_hk2, "hk1": cmd_hk1, "kbench": cmd_kbench, "lut": cmd_lut, "bench": cmd_bench,
     "ppl": cmd_ppl, "mem": cmd_mem, "all": cmd_all}[sys.argv[1]]()
