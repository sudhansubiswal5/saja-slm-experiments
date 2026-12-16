#!/usr/bin/env python3
"""Read-only progress monitor for the PPL runs on the Raspberry Pi (standard library only).

Runs on the PC. Every 30 s it opens one SSH connection to the Pi, runs only read commands (cat, tail, ps, find,
vcgencmd), and serves a page with the runs done / running / queued, the expected finish time, PPL per file,
temperature with heat-guard pauses, throttle flags and the log tail. It starts, stops and writes nothing on the Pi.

    python run_monitor.py                                  # Step 5 v3 R7 run in ~/saja/step5_v3, port 8090
    python run_monitor.py --plan step5                     # the November phase 3 PPL run in ~/saja/results
    python run_monitor.py --host 10.10.60.98 --log ~/saja/step5_v3/r7.log
    python run_monitor.py --local                          # run the same probe on this machine (on the Pi itself)
    open http://localhost:8090
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import statistics
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--plan", choices=["r7", "step5"], default="r7",
                help="r7: Step 5 v3 R7 (bench + PPL, ~/saja/step5_v3); step5: November PPL run (~/saja/results)")
ap.add_argument("--host", default="", help="Pi address; default: try 10.10.60.98 (last seen, 16 Dec), then rpi.local")
ap.add_argument("--user", default="sudhansu_biswal")
ap.add_argument("--key", default="~/.ssh/id_ed25519_rpi")
ap.add_argument("--alias", default="rpi.local", help="HostKeyAlias, so an IP uses the saved rpi.local host key")
ap.add_argument("--results", default="", help="results folder on the Pi (default by --plan)")
ap.add_argument("--sajb", default="~/saja/sajb", help="step5 plan: folder of .sajb files (defines the job list)")
ap.add_argument("--log", default="", help="log to follow on the Pi; default: newest *.log / *.out of the run")
ap.add_argument("--acts", default="f32,a8", help="activation modes run per file")
ap.add_argument("--every", type=float, default=30.0, help="seconds between reads")
ap.add_argument("--port", type=int, default=8090)
ap.add_argument("--bind", default="127.0.0.1")
ap.add_argument("--local", action="store_true", help="run the probe here with sh instead of over SSH")
A = ap.parse_args()
V3 = "~/saja/step5_v3"
if not A.results:
    A.results = V3 + "/results" if A.plan == "r7" else "~/saja/results"
HOSTS = [A.host] if A.host else ["10.10.60.98", "rpi.local"]   # the IP first: rpi.local often does not resolve on NITD Wi-Fi


def pi_path(p):  # ~ means the Pi's home, expanded by the Pi's shell
    return '"$HOME"' + p[1:] if p.startswith("~") else f'"{p}"'


# Read-only probe. Sent on stdin to `sh -s`, so Windows quoting never touches it.
LOGS = (f'"$R"/*.log "$R"/../*.log "$R"/../*.out "$R"/../logs/*.log "$R"/../pi/*.log "$HOME"/*r7*.log "$HOME"/*step5*.log'
        if A.plan == "r7" else '"$R"/*.log')
PROBE = f"""
R={pi_path(A.results)}; S={pi_path(A.sajb)}; L={pi_path(A.log) if A.log else '""'}
[ -z "$L" ] && L=$(ls -t {LOGS} 2>/dev/null | head -n 1)
echo @@NOW; date +%s
echo @@TEMP; cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null
echo @@THR; vcgencmd get_throttled 2>/dev/null
echo @@LOAD; cat /proc/loadavg
echo @@PS; ps -eo etimes=,args= | grep -E '/saja2? (ppl|bench)|r7_llama (bench|ppl|types)|step5_r7_pi|step5_pi|llama-(quantize|convert)|phase[0-9]' | grep -v -E 'grep|sh -s'
echo @@SAJB
[ {int(A.plan == "step5")} = 1 ] && for f in "$S"/*/*.sajb; do [ -f "$f" ] || continue
  q=0; p="${{f%.sajb}}.plan.json"; [ -f "$p" ] && grep -qE '"bits": ?([0-9]|[12][0-9]|3[01])[,}} ]' "$p" && q=1
  [ -f "$p" ] || q=1
  echo "$(wc -c < "$f") $q $f"; done
echo @@BENCHJ; [ -f "$R/bench.json" ] && cat "$R/bench.json" && echo
echo @@PPLJ; [ -f "$R/ppl.json" ] && cat "$R/ppl.json" && echo
echo @@LOGNAME; echo "$L"
echo @@LOG; [ -n "$L" ] && tail -n 400 "$L" && echo
echo @@END
"""

good = {"host": None}


def ssh_cmd(host, alias):
    c = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-i", os.path.expanduser(A.key)]
    return c + (["-o", f"HostKeyAlias={alias}"] if alias else []) + [f"{A.user}@{host}", "sh", "-s"]


def probe():
    if A.local:
        tries = [("this machine", ["sh", "-s"])]
    else:
        hosts = ([good["host"]] if good["host"] else []) + [h for h in HOSTS if h != good["host"]]
        tries = []
        for h in hosts:   # an IP is tried with the saved rpi.local host key first, then with its own
            tries += [(h, ssh_cmd(h, None))] if h == A.alias else [(h, ssh_cmd(h, A.alias)), (h, ssh_cmd(h, None))]
    errs = []
    for host, cmd in tries:
        try:
            r = subprocess.run(cmd, input=PROBE.encode(), capture_output=True, timeout=40)   # bytes: text mode on Windows sends \r\n
            r.stdout, r.stderr = (x.decode("utf-8", "replace") for x in (r.stdout, r.stderr))
        except subprocess.TimeoutExpired:
            errs.append(f"{host}: timed out")
            continue
        if "@@END" in r.stdout:
            good["host"] = host
            break
        errs.append(f"{host}: " + (r.stderr or r.stdout or f"exit {r.returncode}").strip().splitlines()[-1][:160])
    else:
        good["host"] = None
        raise RuntimeError(" | ".join(errs))
    sec, cur = collections.defaultdict(list), None
    for line in r.stdout.splitlines():
        if line.startswith("@@"):
            cur = line[2:]
        elif cur:
            sec[cur].append(line)
    return sec


RE_PPL = re.compile(r"^(\d\d:\d\d:\d\d) (tinystories-\S+) (\S+) (f32|a8): PPL ([\d.]+) \((\d+) s\)")
RE_R7B = re.compile(r"^(\d\d:\d\d:\d\d) bench (tinystories-\S+) (\S+) (\S+): ([\d.]+) \[")
RE_R7P = re.compile(r"^(\d\d:\d\d:\d\d) ppl (tinystories-\S+) (\S+) (\S+): ([\d.]+) \((\d+) s\)")
RE_HEAT = re.compile(r"^(\d\d:\d\d:\d\d) heat guard: (pause|continue) at ([\d.]+)")
RE_RUN = re.compile(r"runtime/saja ppl \S*/(tinystories-[^/\s]+)/([^/\s]+)\.sajb.*?(?:--act (f32|a8))?$")
RE_R7RUN = re.compile(r"/(saja2?|r7_llama) (bench|ppl) (\S+)")
THROTTLE = [(0, "under-voltage"), (1, "clock capped"), (2, "throttled"), (3, "soft temp limit"),
            (16, "under-voltage occurred"), (18, "throttling occurred"), (19, "soft limit occurred")]
MODELS = ["tinystories-1m", "tinystories-3m", "tinystories-8m"]

hist = collections.deque(maxlen=2880)      # (unix, temp) from our own reads, about a day at 30 s
HOST = "this machine" if A.local else (A.host or "10.10.60.98 / rpi.local")
state = dict(ok=False, error="first read pending", host=HOST)
lock = threading.Lock()


def med(v):
    return statistics.median(v) if v else None


def r7_keys():
    """Same files and order as step5_r7_pi.py files(): (model, name, act); act '-' = llama.cpp."""
    out = []
    for m in MODELS:
        for b, q in ((8, "Q8_0"), (4, "Q4_0")):
            out += [(m, f"U{b}", "f32"), (m, f"U{b}", "a8"), (m, q, "-")]
        out += [(m, "U3", "f32"), (m, "U3", "a8")]
        out += [(m, s, a) for s in ("F15", "F12") for a in ("f32", "a8")]
        out += [(m, "F32", "-")]
    return out


def r7_name(path):
    p = Path(path)
    if p.suffix == ".gguf":                           # models/tinystories-1m.Q8_0.gguf
        m, _, q = p.stem.partition(".")
        return m, q
    n = p.stem
    if n.startswith("P1_") and n.endswith("_off"):    # sajb_cluster/<m>/P1_F15_off.sajb
        n = n[3:-4]
    return p.parent.name, n


def jlist(lines):
    try:
        v = json.loads("\n".join(lines)) if lines else []
        return v if isinstance(v, list) else []
    except ValueError:                                # caught mid-write: use the log lines instead
        return None


def plan_r7(sec, log):
    done = {"bench": {}, "ppl": {}}
    for line in log:                                  # log first, the JSON files (if readable) override
        if m := RE_R7B.match(line):
            done["bench"][(m[2], m[3], m[4])] = dict(t=m[1], value=float(m[5]), s=None)
        elif m := RE_R7P.match(line):
            done["ppl"][(m[2], m[3], m[4])] = dict(t=m[1], value=float(m[5]), s=int(m[6]))
    bj = sorted(jlist(sec.get("BENCHJ")) or [], key=lambda r: (r.get("_thermal") or {}).get("t1", 0))
    prev = None
    for r in bj:
        th = r.get("_thermal") or {}
        # one bench after another, with a cool-down wait before each: the time since the previous one finished
        s = round(th["t1"] - (prev or th["t0"])) if "t1" in th and "t0" in th else None
        prev = th.get("t1", prev)
        t = time.strftime("%H:%M:%S", time.localtime(th["t1"])) if "t1" in th else ""
        done["bench"][(r.get("model"), r.get("name"), r.get("act_mode"))] = dict(
            t=t, value=r.get("ms_per_token_median_run"), s=s)
    for r in jlist(sec.get("PPLJ")) or []:
        done["ppl"][(r.get("model"), r.get("name"), r.get("act_mode"))] = dict(
            t="", value=r.get("ppl"), s=round(r.get("seconds") or 0) or None)
    running = {}
    for line in sec.get("PS", []):
        et, _, args = line.strip().partition(" ")
        if m := RE_R7RUN.search(args):
            mo, n = r7_name(m[3])
            act = "-" if m[1] == "r7_llama" else (re.search(r"--act (\w+)", args) or [None, "f32"])[1]
            running[(m[2], mo, n, act)] = int(et)
    # expected seconds: bench per model (sequential), ppl per model and engine
    exp = {}
    for st in ("bench", "ppl"):
        for k, d in done[st].items():
            if d["s"]:
                for key in ((st, k[0], k[2] == "-"), (st, k[0]), (st,)):
                    exp.setdefault(key, []).append(d["s"])
    exp = {k: med(v) for k, v in exp.items()}
    # PPL seconds per (ms per token) of the file's own speed run. One finished run of a model says little about its
    # other files: the FP32 file runs first and is the slowest, so a per-model median is far too long.
    rate = {}
    for k, d in done["ppl"].items():
        ms = (done["bench"].get(k) or {}).get("value")
        if d["s"] and ms:
            rate.setdefault(k[2] == "-", []).append(d["s"] / ms)
            rate.setdefault("all", []).append(d["s"] / ms)
    rate = {k: med(v) for k, v in rate.items()}
    jobs = []
    for st in ("bench", "ppl"):
        for k in r7_keys():
            e = exp.get((st, k[0], k[2] == "-")) or exp.get((st, k[0])) or exp.get((st,))
            ms = (done["bench"].get(k) or {}).get("value")
            if st == "ppl" and ms and rate:
                e = (rate.get(k[2] == "-") or rate["all"]) * ms
            j = dict(stage=st, model=k[0].replace("tinystories-", ""), config=k[1], act=k[2],
                     expected_s=round(e) if e else None)
            if k in done[st]:
                j.update(status="done", **done[st][k])
            elif (st, *k) in running:
                j.update(status="running", elapsed_s=running[(st, *k)])
            else:
                j.update(status="queued")
            jobs.append(j)
    # finish time: bench runs one at a time, PPL runs 3 at a time
    rem = lambda j: max(0, (j["expected_s"] or 0) - j.get("elapsed_s", 0))
    todo = [j for j in jobs if j["status"] != "done"]
    free = sorted(rem(j) for j in todo if j["stage"] == "ppl" and j["status"] == "running")
    free = [0] * (3 - len(free)) + free               # seconds until each of the 3 PPL workers is free
    for j in todo:                                    # queued files go to the first free worker, in run order
        if j["stage"] == "ppl" and j["status"] == "queued":
            free.sort()
            free[0] += rem(j)
    left = sum(rem(j) for j in todo if j["stage"] == "bench") + max(free)
    unknown = any(j["expected_s"] is None for j in todo)
    return jobs, len([1 for k in running]), left, unknown


def plan_step5(sec, log):
    acts = [a for a in A.acts.split(",") if a]
    files = {}
    for line in sec.get("SAJB", []):
        size, q, path = line.split(" ", 2)
        p = Path(path)
        files[(p.parent.name, p.stem)] = dict(size=int(size), quant=q == "1")
    done = {}
    for line in log:
        if m := RE_PPL.match(line):
            done[(m[2], m[3], m[4])] = dict(t=m[1], value=float(m[5]), s=int(m[6]))
    running = {}
    for line in sec.get("PS", []):
        et, _, args = line.strip().partition(" ")
        if m := RE_RUN.search(args):
            running[(m[1], m[2], m[3] or "f32")] = int(et)
    # seconds per file byte of finished runs, per model and mode when that model has some, else per mode
    rate = {}
    for k, d in done.items():
        if (k[0], k[1]) in files:
            v = d["s"] / files[(k[0], k[1])]["size"]
            rate.setdefault((k[0], k[2]), []).append(v)
            rate.setdefault(k[2], []).append(v)
    rate = {k: med(v) for k, v in rate.items()}
    jobs = []
    keys = [(m, c, a) for (m, c), f in sorted(files.items()) for a in acts if a == "f32" or f["quant"]]
    keys += [k for k in list(done) + list(running) if k not in keys]          # runs whose file we did not see
    for k in keys:
        f = files.get((k[0], k[1]), {})
        r = rate.get((k[0], k[2])) or rate.get(k[2])
        e = round(r * f["size"]) if r and f.get("size") else None
        j = dict(stage="ppl", model=k[0].replace("tinystories-", ""), config=k[1], act=k[2], expected_s=e)
        if k in done:
            j.update(status="done", **done[k])
        elif k in running:
            j.update(status="running", elapsed_s=running[k])
        else:
            j.update(status="queued")
        jobs.append(j)
    todo = [j for j in jobs if j["status"] != "done"]
    left = sum(max(0, (j["expected_s"] or 0) - j.get("elapsed_s", 0)) for j in todo) / max(1, len(running))
    return jobs, len(running), left, any(j["expected_s"] is None for j in todo)


def build(sec):
    now = int(sec["NOW"][0]) if sec.get("NOW") else int(time.time())
    temp = int(sec["TEMP"][0]) / 1000 if sec.get("TEMP") and sec["TEMP"][0].strip().isdigit() else None
    thr = int((sec.get("THR") or ["=0x0"])[0].partition("=")[2] or "0", 16)
    if temp is not None:
        hist.append((now, temp))
    log = sec.get("LOG", [])
    heat = [dict(t=m[1], kind=m[2], temp=float(m[3])) for line in log if (m := RE_HEAT.match(line))]
    jobs, nrun, left, unknown = (plan_r7 if A.plan == "r7" else plan_step5)(sec, log)
    ps = [p.strip() for p in sec.get("PS", [])]
    driver = any(re.search(r"step5_r7_pi|step5_pi|phase[0-9]", p) for p in ps)
    tail = [line[:200] for line in log if line.strip()][-40:]
    last = "\n".join(tail[-5:])
    all_done = all(j["status"] == "done" for j in jobs)
    status = "finished" if all_done or re.search(r"_DONE( all| ppl|$)", last) and not nrun else \
        "stopped" if re.search(r"STOPPED|Traceback|failed|Error", last) and not nrun else \
        "running" if nrun or driver else "not running"
    return dict(ok=True, error=None, host=good["host"] or HOST, plan=A.plan, now=now, read_at=int(time.time()),
                every=A.every, temp=temp, throttled=hex(thr),
                flags=[dict(label=l, on=bool(thr >> b & 1)) for b, l in THROTTLE],
                load=(sec.get("LOAD") or [""])[0].split()[:3], log_name=(sec.get("LOGNAME") or [""])[0],
                tail=tail, heat=heat[-200:], temps=list(hist), jobs=jobs, workers=nrun, status=status,
                eta_s=None if unknown and not left else round(left), eta_partial=unknown,
                other_procs=[p[:160] for p in ps if not (RE_RUN.search(p) or RE_R7RUN.search(p))])


def loop():
    while True:
        try:
            s = build(probe())
        except Exception as e:  # noqa: BLE001 - keep the last good state and show the error
            with lock:
                state.update(ok=False, error=str(e)[:300], read_at=int(time.time()))
        else:
            with lock:
                state.clear()
                state.update(s)
        time.sleep(A.every)


PAGE = (Path(__file__).with_name("run_monitor.html")).read_bytes()


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/state"):
            with lock:
                body, ctype = json.dumps(state).encode(), "application/json"
        elif self.path in ("/", "/index.html"):
            body, ctype = PAGE, "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    threading.Thread(target=loop, daemon=True).start()
    print(f"Pi run monitor on http://localhost:{A.port}  (reading {HOST}, {A.plan} run, "
          f"every {A.every:.0f} s, read-only)")
    ThreadingHTTPServer((A.bind, A.port), H).serve_forever()
