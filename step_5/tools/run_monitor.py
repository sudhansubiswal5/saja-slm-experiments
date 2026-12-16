#!/usr/bin/env python3
"""Read-only progress monitor for the PPL runs on the Raspberry Pi (standard library only).

Runs on the PC. Every 30 s it opens one SSH connection to the Pi, runs only read commands (cat, tail, ps, find,
vcgencmd), and serves a page with the runs done / running / queued, the expected finish time, PPL per file,
temperature with heat-guard pauses, throttle flags and the log tail. It starts, stops and writes nothing on the Pi.

    python run_monitor.py                                  # rpi.local, key ~/.ssh/id_ed25519_rpi, port 8090
    python run_monitor.py --host 10.10.60.132 --log ~/saja/results/phase3.log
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
ap.add_argument("--host", default="rpi.local")
ap.add_argument("--user", default="sudhansu_biswal")
ap.add_argument("--key", default="~/.ssh/id_ed25519_rpi")
ap.add_argument("--alias", default="rpi.local", help="HostKeyAlias, so an IP uses the saved rpi.local host key")
ap.add_argument("--results", default="~/saja/results", help="results folder on the Pi")
ap.add_argument("--sajb", default="~/saja/sajb", help="folder of .sajb files on the Pi (defines the job list)")
ap.add_argument("--log", default="", help="log to follow on the Pi; default: newest *.log in --results")
ap.add_argument("--acts", default="f32,a8", help="activation modes run per file")
ap.add_argument("--every", type=float, default=30.0, help="seconds between reads")
ap.add_argument("--port", type=int, default=8090)
ap.add_argument("--bind", default="127.0.0.1")
ap.add_argument("--local", action="store_true", help="run the probe here with sh instead of over SSH")
A = ap.parse_args()


def pi_path(p):  # ~ means the Pi's home, expanded by the Pi's shell
    return '"$HOME"' + p[1:] if p.startswith("~") else f'"{p}"'


# Read-only probe. Sent on stdin to `sh -s`, so Windows quoting never touches it.
PROBE = f"""
R={pi_path(A.results)}; S={pi_path(A.sajb)}; L={pi_path(A.log) if A.log else '""'}
[ -z "$L" ] && L=$(ls -t "$R"/*.log 2>/dev/null | head -n 1)
echo @@NOW; date +%s
echo @@TEMP; cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null
echo @@THR; vcgencmd get_throttled 2>/dev/null
echo @@LOAD; cat /proc/loadavg
echo @@PS; ps -eo etimes=,args= | grep -E 'runtime/saja (ppl|bench|gen)|step5_pi|step6|phase[0-9]' | grep -v -E 'grep|sh -s'
echo @@SAJB
for f in "$S"/*/*.sajb; do [ -f "$f" ] || continue
  q=0; p="${{f%.sajb}}.plan.json"; [ -f "$p" ] && grep -qE '"bits": ?([0-9]|[12][0-9]|3[01])[,}} ]' "$p" && q=1
  [ -f "$p" ] || q=1
  echo "$(wc -c < "$f") $q $f"; done
echo @@LOGNAME; echo "$L"
echo @@LOG; [ -n "$L" ] && tail -n 400 "$L"
echo @@END
"""


def probe():
    if A.local:
        cmd = ["sh", "-s"]
    else:
        cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", f"HostKeyAlias={A.alias}",
               "-i", os.path.expanduser(A.key), f"{A.user}@{A.host}", "sh", "-s"]
    r = subprocess.run(cmd, input=PROBE, capture_output=True, text=True, timeout=40, errors="replace")
    if "@@END" not in r.stdout:
        raise RuntimeError((r.stderr or r.stdout or f"exit {r.returncode}").strip()[-300:])
    sec, cur = collections.defaultdict(list), None
    for line in r.stdout.splitlines():
        if line.startswith("@@"):
            cur = line[2:]
        elif cur:
            sec[cur].append(line)
    return sec


RE_PPL = re.compile(r"^(\d\d:\d\d:\d\d) (tinystories-\S+) (\S+) (f32|a8): PPL ([\d.]+) \((\d+) s\)")
RE_HEAT = re.compile(r"^(\d\d:\d\d:\d\d) heat guard: (pause|continue) at ([\d.]+)")
RE_RUN = re.compile(r"runtime/saja ppl \S*/(tinystories-[^/\s]+)/([^/\s]+)\.sajb.*?(?:--act (f32|a8))?$")
THROTTLE = [(0, "under-voltage"), (1, "clock capped"), (2, "throttled"), (3, "soft temp limit"),
            (16, "under-voltage occurred"), (18, "throttling occurred"), (19, "soft limit occurred")]

hist = collections.deque(maxlen=2880)      # (unix, temp) from our own reads, about a day at 30 s
HOST = "this machine" if A.local else A.host
state = dict(ok=False, error="first read pending", host=HOST)
lock = threading.Lock()


def build(sec):
    now = int(sec["NOW"][0]) if sec.get("NOW") else int(time.time())
    temp = int(sec["TEMP"][0]) / 1000 if sec.get("TEMP") and sec["TEMP"][0].strip().isdigit() else None
    thr = int((sec.get("THR") or ["=0x0"])[0].partition("=")[2] or "0", 16)
    if temp is not None:
        hist.append((now, temp))
    acts = [a for a in A.acts.split(",") if a]
    files = {}
    for line in sec.get("SAJB", []):
        size, q, path = line.split(" ", 2)
        p = Path(path)
        files[(p.parent.name, p.stem)] = dict(size=int(size), quant=q == "1")
    log = sec.get("LOG", [])
    done, heat = {}, []
    for line in log:
        if m := RE_PPL.match(line):
            done[(m[2], m[3], m[4])] = dict(t=m[1], ppl=float(m[5]), s=int(m[6]))
        elif m := RE_HEAT.match(line):
            heat.append(dict(t=m[1], kind=m[2], temp=float(m[3])))
    running = {}
    for line in sec.get("PS", []):
        et, _, args = line.strip().partition(" ")
        if m := RE_RUN.search(args):
            running[(m[1], m[2], m[3] or "f32")] = int(et)
    # seconds per byte of finished runs, per activation mode -> expected duration of the others
    # (per model and mode when that model has finished runs, else per mode)
    rate = {}
    for k, d in done.items():
        if (k[0], k[1]) in files:
            v = d["s"] / files[(k[0], k[1])]["size"]
            rate.setdefault((k[0], k[2]), []).append(v)
            rate.setdefault(k[2], []).append(v)
    rate = {k: statistics.median(v) for k, v in rate.items()}
    jobs = []
    keys = [(m, c, a) for (m, c), f in sorted(files.items()) for a in acts if a == "f32" or f["quant"]]
    keys += [k for k in list(done) + list(running) if k not in keys]          # runs whose file we did not see
    for k in keys:
        f = files.get((k[0], k[1]), {})
        r = rate.get((k[0], k[2])) or rate.get(k[2])
        exp = round(r * f["size"]) if r and f.get("size") else None
        j = dict(model=k[0].replace("tinystories-", ""), config=k[1], act=k[2], size=f.get("size"), expected_s=exp)
        if k in done:
            j.update(status="done", **done[k])
        elif k in running:
            j.update(status="running", elapsed_s=running[k])
        else:
            j.update(status="queued")
        jobs.append(j)
    workers = max(1, len(running))
    left = sum(max(0, (j["expected_s"] or 0) - j.get("elapsed_s", 0)) for j in jobs if j["status"] != "done")
    unknown = any(j["expected_s"] is None for j in jobs if j["status"] != "done")
    tail = [line[:200] for line in log if line.strip()][-40:]
    last = "\n".join(tail[-5:])
    status = "stopped" if "STOPPED" in last else "finished" if "_DONE" in last and not running else \
        "running" if running else "idle"
    return dict(ok=True, error=None, host=HOST, now=now, read_at=int(time.time()), every=A.every,
                temp=temp, throttled=hex(thr), flags=[dict(label=l, on=bool(thr >> b & 1)) for b, l in THROTTLE],
                load=(sec.get("LOAD") or [""])[0].split()[:3], log_name=(sec.get("LOGNAME") or [""])[0],
                tail=tail, heat=heat[-200:], temps=list(hist), jobs=jobs, workers=len(running), status=status,
                eta_s=None if unknown and not left else round(left / workers), eta_partial=unknown,
                other_procs=[p.strip()[:160] for p in sec.get("PS", []) if not RE_RUN.search(p)])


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
    print(f"Pi run monitor on http://localhost:{A.port}  (reading {'this machine' if A.local else A.host} "
          f"every {A.every:.0f} s, read-only)")
    ThreadingHTTPServer((A.bind, A.port), H).serve_forever()
