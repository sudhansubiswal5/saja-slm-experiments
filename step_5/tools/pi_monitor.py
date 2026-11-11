#!/usr/bin/env python3
"""Live Raspberry Pi thermal / clock monitor (standard library only).

Serves a web page with live charts of SoC temperature, per-core clock, CPU load and the firmware
throttling flags, and appends every sample to a CSV (used by Step 5 to show the benchmarks were not
thermally throttled).

    python3 pi_monitor.py --port 8765 --log ~/saja/results/thermal_log.csv
    open http://<pi-ip>:8765
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

THROTTLE_BITS = {
    0: "under-voltage now", 1: "ARM clock capped now", 2: "throttled now", 3: "soft temp limit now",
    16: "under-voltage occurred", 17: "clock cap occurred", 18: "throttling occurred", 19: "soft temp limit occurred",
}


def read(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def vcgencmd(*args):
    try:
        return subprocess.run(["vcgencmd", *args], capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


# ============================================================================== Step 5 job progress
RES = os.path.expanduser("~/saja/results")


def _count(name, needle):
    try:
        with open(os.path.join(RES, name), errors="replace") as f:
            return sum(1 for line in f if needle in line)
    except OSError:
        return 0


def _jlen(name):
    try:
        with open(os.path.join(RES, name)) as f:
            return len(json.load(f))
    except (OSError, ValueError):
        return 0


# (id, label, done-counter, total) - counted from the files the Step 5 driver writes; nothing is changed
STAGES = [
    ("validate", "Validation vs Step 4", lambda: _count("validate.log", "ref PPL"), 35),
    ("bench", "Latency + PMU per model", lambda: _count("bench.log", " ms/token"), 63),
    ("kbench", "Kernels + SIMD shapes", lambda: _jlen("kbench/kbench.json"), 213),
    ("variants", "Depth vs width", lambda: _jlen("variants/variants.json"), 5),
    ("sample", "Text samples", lambda: int(os.path.exists(os.path.join(RES, "sample", "samples.md"))), 1),
    ("mem", "Peak memory", lambda: _count("phase2.log", "VmHWM"), 21),
    ("baseline", "LiteRT + TFLite Micro", lambda: _jlen("baseline/baseline.json"), 33),
    ("ppl", "Held-out PPL (70 runs)", lambda: _jlen("ppl/ppl.json"), 70),
]
FINISH_LOG, FINISH_MARK = "phase3.log", "PHASE3_DONE"
LOGS = ("phase3.log", "phase2.log", "bench.log", "validate.log")

# Step 6 re-validation of the changed MCU-budget files (SAJA_MON_STEP6=1): ~/saja/results6, step6_pi.sh stages
if os.environ.get("SAJA_MON_STEP6"):
    RES = os.path.expanduser("~/saja/results6")
    STAGES = [
        ("export", "Export .saja -> .sajb (3 files)", lambda: _jlen("export/export.json"), 3),
        ("validate", "Validation vs NumPy reference", lambda: _jlen("validate/validate.json"), 3),
        ("bench", "Latency + PMU (3 modes + 1024-token run)", lambda: _jlen("bench/bench.json"), 11),
        ("mem", "Peak memory", lambda: _jlen("mem/mem.json"), 3),
        ("ppl", "Held-out PPL, 512 windows", lambda: _jlen("ppl/ppl.json"), 6),
    ]
    FINISH_LOG, FINISH_MARK = "step6_pi.log", "STEP6_PI_DONE"
    LOGS = ("step6_pi.log",)


def _procs():
    try:
        out = subprocess.run(["ps", "-eo", "etimes=,args="], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.splitlines():
        et, _, args = line.strip().partition(" ")
        if ("step5_pi.py" in args or "saja/step_5/runtime/saja" in args or "tflm_run" in args or "step5_litert" in args) \
                and not args.startswith(("sh -c", "/bin/sh", "bash -c")):
            rows.append(dict(elapsed_s=int(et), cmd=args[:160]))
    return rows


def progress():
    procs = _procs()
    stages, done_all, tot_all = [], 0, 0
    for sid, label, fn, total in STAGES:
        n = min(fn(), total)
        drv = next((p for p in procs if f"step5_pi.py {sid}" in p["cmd"]), None)
        status = "done" if n >= total else "running" if drv else ("partial" if n else "pending")
        eta = None
        if drv and 0 < n < total:
            eta = round(drv["elapsed_s"] * (total - n) / n)
        stages.append(dict(id=sid, label=label, done=n, total=total, status=status, eta_s=eta,
                           elapsed_s=drv["elapsed_s"] if drv else None))
        done_all += n / total
        tot_all += 1
    logs = [p for p in LOGS if os.path.exists(os.path.join(RES, p))]
    tail, newest = [], None
    if logs:
        newest = max(logs, key=lambda p: os.path.getmtime(os.path.join(RES, p)))
        with open(os.path.join(RES, newest), errors="replace") as f:
            tail = [line.rstrip()[:170] for line in f.readlines()[-10:]]
    finished = FINISH_MARK in (read(os.path.join(RES, FINISH_LOG), "") or "")
    return dict(stages=stages, overall=round(100 * done_all / tot_all, 1), running=procs, log=newest, tail=tail,
                finished=finished)


class Sampler:
    def __init__(self, period, keep, log_path):
        self.period, self.log_path = period, log_path
        self.hist = collections.deque(maxlen=keep)
        self.lock = threading.Lock()
        self.ncpu = os.cpu_count() or 1
        self.prev = self._cpu_times()
        self.t0 = time.time()
        if log_path:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
            new = not os.path.exists(log_path)
            self.log = open(log_path, "a", buffering=1)
            if new:
                self.log.write("unix_time,temp_c,throttled_hex," + ",".join(f"cpu{i}_mhz" for i in range(self.ncpu))
                               + "," + ",".join(f"cpu{i}_util" for i in range(self.ncpu)) + ",load1\n")
        else:
            self.log = None

    def _cpu_times(self):
        out = {}
        for line in (read("/proc/stat", "") or "").splitlines():
            if line.startswith("cpu") and line[3:4].isdigit():
                f = line.split()
                v = list(map(int, f[1:]))
                out[int(f[0][3:])] = (sum(v), v[3] + (v[4] if len(v) > 4 else 0))
        return out

    def sample(self):
        temp = read("/sys/class/thermal/thermal_zone0/temp")
        temp = int(temp) / 1000.0 if temp else None
        thr = vcgencmd("get_throttled").partition("=")[2] or "0x0"
        mhz = [int(read(f"/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_cur_freq", "0")) / 1000.0
               for i in range(self.ncpu)]
        cur = self._cpu_times()
        util = []
        for i in range(self.ncpu):
            (t1, i1), (t0, i0) = cur.get(i, (0, 0)), self.prev.get(i, (0, 0))
            dt = t1 - t0
            util.append(round(100.0 * (1 - (i1 - i0) / dt), 1) if dt > 0 else 0.0)
        self.prev = cur
        load1 = float((read("/proc/loadavg", "0") or "0").split()[0])
        s = dict(t=round(time.time(), 2), temp=temp, throttled=thr, mhz=mhz, util=util, load1=load1)
        with self.lock:
            self.hist.append(s)
        if self.log:
            self.log.write(f"{s['t']},{temp},{thr}," + ",".join(f"{m:.0f}" for m in mhz) + ","
                           + ",".join(map(str, util)) + f",{load1}\n")
        return s

    def run(self):
        while True:
            self.sample()
            time.sleep(self.period)

    def snapshot(self, since=0.0):
        with self.lock:
            pts = [s for s in self.hist if s["t"] > since]
        info = dict(model=read("/proc/device-tree/model", "").rstrip("\x00"),
                    governor=read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", "?"),
                    max_mhz=int(read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", "0")) / 1000.0,
                    throttle_bits={str(k): v for k, v in THROTTLE_BITS.items()}, uptime_s=round(time.time() - self.t0))
        return dict(info=info, points=pts)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pi Thermal Monitor</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--fg:#1d1d1b;--mut:#6b6b66;--line:#e4e4df;--temp:#d9480f;--clk:#1971c2;--util:#2f9e44;
--ok:#2f9e44;--warn:#e8590c;--bad:#c92a2a}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--card:#1e1e1c;--fg:#ececea;--mut:#9a9a94;--line:#2e2e2b;
--temp:#ff8a4c;--clk:#5aa9ff;--util:#5fd27a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1100px;margin:0 auto;padding:20px 16px}
h1{font-size:20px;margin:0 0 2px}.sub{color:var(--mut);margin-bottom:16px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:14px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.tile .k{color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.tile .v{font-size:26px;font-weight:650;font-variant-numeric:tabular-nums;margin-top:2px}
.tile .s{color:var(--mut);font-size:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:12px}
.card h2{font-size:14px;margin:0 0 6px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}
.card h2 span{color:var(--mut);font-weight:400}
canvas{width:100%;height:180px;display:block}
.flags{display:flex;flex-wrap:wrap;gap:6px}.flag{border-radius:999px;padding:2px 10px;font-size:12px;border:1px solid var(--line)}
.flag.on{background:var(--bad);color:#fff;border-color:var(--bad)}.flag.past{background:var(--warn);color:#fff;border-color:var(--warn)}
.ctl{display:flex;gap:8px;align-items:center;color:var(--mut);font-size:13px;margin-bottom:12px;flex-wrap:wrap}
select,button{font:inherit;background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:3px 8px}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--ok);margin-right:6px}
.dot.off{background:var(--bad)}
.stg{display:grid;grid-template-columns:minmax(0,1fr) 150px 70px 86px 84px;gap:10px;align-items:center;padding:6px 0;border-top:1px solid var(--line)}
.stg:first-of-type{border-top:0}.stg .lb{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bar{height:8px;border-radius:99px;background:var(--line);overflow:hidden}.bar i{display:block;height:100%;background:var(--clk)}
.bar.done i{background:var(--ok)}.num{font-variant-numeric:tabular-nums;color:var(--mut);font-size:12px;text-align:right}
.chip{font-size:11px;border-radius:99px;padding:1px 8px;text-align:center;border:1px solid var(--line);color:var(--mut)}
.chip.running{background:var(--clk);border-color:var(--clk);color:#fff}.chip.done{background:var(--ok);border-color:var(--ok);color:#fff}
.chip.partial{border-color:var(--warn);color:var(--warn)}
.big{height:12px;margin:6px 0 10px}.tail{font:12px/1.5 ui-monospace,Consolas,monospace;background:var(--bg);border:1px solid var(--line);
border-radius:8px;padding:8px 10px;white-space:pre-wrap;word-break:break-all;max-height:200px;overflow:auto;margin-top:8px}
.run{font:12px ui-monospace,Consolas,monospace;color:var(--mut);margin-top:6px;word-break:break-all}
@media (max-width:640px){.stg{grid-template-columns:1fr 70px 80px}.stg .bar,.stg .eta{display:none}}
</style></head><body><main>
<h1>Pi Thermal Monitor</h1>
<div class="sub" id="sub">connecting…</div>
<div class="card" id="prog"><h2>Step 5 progress <span id="pOverall">–</span></h2>
 <div class="bar big"><i id="pBar" style="width:0%"></i></div>
 <div id="pStages"></div><div class="run" id="pRun"></div><div class="tail" id="pTail"></div></div>
<div class="ctl"><span><span class="dot" id="dot"></span><span id="status">live</span></span>
 <label>window <select id="win"><option value="60">1 min</option><option value="300" selected>5 min</option>
 <option value="900">15 min</option><option value="3600">60 min</option></select></label>
 <button id="pause">Pause</button></div>
<div class="tiles">
 <div class="tile"><div class="k">SoC temperature</div><div class="v" id="tTemp">–</div><div class="s" id="tTempS">soft limit 80 °C · hard 85 °C</div></div>
 <div class="tile"><div class="k">ARM clock (avg)</div><div class="v" id="tClk">–</div><div class="s" id="tClkS"></div></div>
 <div class="tile"><div class="k">CPU load (avg)</div><div class="v" id="tUtil">–</div><div class="s" id="tUtilS"></div></div>
 <div class="tile"><div class="k">Throttling</div><div class="v" id="tThr">–</div><div class="s" id="tThrS"></div></div>
</div>
<div class="card"><h2>Temperature <span id="tRange"></span></h2><canvas id="cTemp"></canvas></div>
<div class="card"><h2>Clock per core (MHz)</h2><canvas id="cClk"></canvas></div>
<div class="card"><h2>CPU utilisation per core (%)</h2><canvas id="cUtil"></canvas></div>
<div class="card"><h2>Firmware throttle flags</h2><div class="flags" id="flags"></div></div>
</main>
<script>
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
let pts=[],info={},paused=false,last=0;
const $=id=>document.getElementById(id);
$("pause").onclick=()=>{paused=!paused;$("pause").textContent=paused?"Resume":"Pause";};
function draw(id,series,ymin,ymax,unit,refs){
 const c=$(id),dpr=window.devicePixelRatio||1,W=c.clientWidth,H=c.clientHeight;c.width=W*dpr;c.height=H*dpr;
 const g=c.getContext("2d");g.scale(dpr,dpr);g.clearRect(0,0,W,H);
 const L=42,R=8,T=8,B=20,win=+$("win").value,now=pts.length?pts[pts.length-1].t:Date.now()/1000,t0=now-win;
 const X=t=>L+(t-t0)/win*(W-L-R),Y=v=>T+(1-(v-ymin)/(ymax-ymin))*(H-T-B);
 g.strokeStyle=css("--line");g.fillStyle=css("--mut");g.font="11px system-ui";g.lineWidth=1;
 for(let i=0;i<=4;i++){const v=ymin+(ymax-ymin)*i/4,y=Y(v);g.beginPath();g.moveTo(L,y);g.lineTo(W-R,y);g.stroke();g.fillText(Math.round(v)+unit,2,y+4);}
 for(let i=0;i<=4;i++){const t=t0+win*i/4,x=X(t);g.fillText(i==4?"now":"-"+Math.round(win-win*i/4)+"s",x-(i==4?20:12),H-5);}
 (refs||[]).forEach(([v,col])=>{g.setLineDash([4,4]);g.strokeStyle=col;g.beginPath();g.moveTo(L,Y(v));g.lineTo(W-R,Y(v));g.stroke();g.setLineDash([]);});
 const vis=pts.filter(p=>p.t>=t0);
 series.forEach(([get,col,alpha])=>{g.strokeStyle=col;g.globalAlpha=alpha||1;g.lineWidth=2;g.beginPath();let s=false;
  vis.forEach(p=>{const v=get(p);if(v==null)return;const x=X(p.t),y=Y(Math.max(ymin,Math.min(ymax,v)));s?g.lineTo(x,y):g.moveTo(x,y);s=true;});g.stroke();g.globalAlpha=1;});
}
function render(){
 if(!pts.length)return;const p=pts[pts.length-1],win=+$("win").value,vis=pts.filter(q=>q.t>=p.t-win);
 $("sub").textContent=`${info.model||"Raspberry Pi"} · governor ${info.governor} · max ${info.max_mhz} MHz · ${p.mhz.length} cores`;
 const temps=vis.map(q=>q.temp).filter(v=>v!=null),tmin=Math.min(...temps),tmax=Math.max(...temps);
 $("tTemp").textContent=p.temp!=null?p.temp.toFixed(1)+" °C":"n/a";$("tTemp").style.color=p.temp>=80?css("--bad"):p.temp>=70?css("--warn"):"";
 $("tRange").textContent=`min ${tmin.toFixed(1)} · max ${tmax.toFixed(1)} °C in window`;
 const avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
 $("tClk").textContent=Math.round(avg(p.mhz))+" MHz";$("tClkS").textContent=p.mhz.map(Math.round).join(" / ");
 $("tUtil").textContent=avg(p.util).toFixed(0)+" %";$("tUtilS").textContent=p.util.map(v=>Math.round(v)).join(" / ")+" · load "+p.load1;
 const thr=parseInt(p.throttled,16)||0;$("tThr").textContent=(thr&0xF)?"ACTIVE":(thr?"earlier":"none");
 $("tThr").style.color=(thr&0xF)?css("--bad"):thr?css("--warn"):css("--ok");$("tThrS").textContent=p.throttled;
 const lo=Math.floor(Math.min(tmin,40)/5)*5,hi=Math.max(85,Math.ceil(tmax/5)*5);
 draw("cTemp",[[q=>q.temp,css("--temp")]],lo,hi," °",[[80,css("--warn")],[85,css("--bad")]]);
 const cols=[css("--clk"),css("--temp"),css("--util"),css("--mut")];
 draw("cClk",p.mhz.map((_,i)=>[q=>q.mhz[i],cols[i%4],.9]),0,Math.max(info.max_mhz||1800,...p.mhz)," ");
 draw("cUtil",p.util.map((_,i)=>[q=>q.util[i],cols[i%4],.9]),0,100,"%");
 $("flags").innerHTML=Object.entries(info.throttle_bits||{}).map(([b,n])=>`<span class="flag ${thr>>b&1?(b<16?"on":"past"):""}">${n}</span>`).join("");
}
async function tick(){
 try{const r=await fetch("api?since="+last);const d=await r.json();info=d.info;
  if(d.points.length){pts=pts.concat(d.points);last=pts[pts.length-1].t;const cut=last-3700;pts=pts.filter(p=>p.t>cut);}
  $("dot").className="dot";$("status").textContent="live";if(!paused)render();}
 catch(e){$("dot").className="dot off";$("status").textContent="disconnected – retrying";}
}
$("win").onchange=render;window.onresize=render;tick();setInterval(tick,1000);
const fmt=s=>s==null?"":s>=3600?Math.floor(s/3600)+"h "+Math.round(s%3600/60)+"m":s>=60?Math.round(s/60)+" min":s+" s";
const esc=t=>t.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
async function prog(){
 try{const d=await (await fetch("progress")).json();
  $("pOverall").textContent=d.finished?"all runs finished ✓":d.overall+" % overall";
  $("pBar").style.width=d.overall+"%";$("pBar").parentElement.className="bar big"+(d.finished?" done":"");
  $("pStages").innerHTML=d.stages.map(s=>`<div class="stg"><div class="lb" title="${esc(s.label)}">${esc(s.label)}</div>
   <div class="bar ${s.status=="done"?"done":""}"><i style="width:${100*s.done/s.total}%"></i></div>
   <div class="num">${s.done}/${s.total}</div><div class="chip ${s.status}">${s.status}</div>
   <div class="num eta">${s.status=="running"&&s.eta_s!=null?"ETA "+fmt(s.eta_s):s.elapsed_s!=null?fmt(s.elapsed_s):""}</div></div>`).join("");
  $("pRun").textContent=d.running.length?"running: "+d.running.map(p=>p.cmd.replace(/\/home\/[^/]+\/saja\//g,"")+" ("+fmt(p.elapsed_s)+")").join("  ·  "):"no Step 5 process running";
  $("pTail").textContent=(d.log?"— "+d.log+" —\n":"")+d.tail.join("\n");}
 catch(e){$("pOverall").textContent="progress unavailable";}
}
prog();setInterval(prog,5000);
</script></body></html>"""


def make_handler(sampler):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path.startswith("/progress"):
                body, ctype = json.dumps(progress()).encode(), "application/json"
            elif self.path.startswith("/api"):
                since = 0.0
                if "since=" in self.path:
                    try:
                        since = float(self.path.split("since=")[1].split("&")[0])
                    except ValueError:
                        pass
                body, ctype = json.dumps(sampler.snapshot(since)).encode(), "application/json"
            elif self.path in ("/", "/index.html"):
                body, ctype = PAGE.encode(), "text/html; charset=utf-8"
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
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--period", type=float, default=1.0)
    ap.add_argument("--keep", type=int, default=3600, help="samples kept in memory for the page")
    ap.add_argument("--log", default=os.path.expanduser("~/saja/results/thermal_log.csv"))
    a = ap.parse_args()
    s = Sampler(a.period, a.keep, a.log)
    threading.Thread(target=s.run, daemon=True).start()
    print(f"Pi monitor on http://0.0.0.0:{a.port}  (log: {a.log})", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(s)).serve_forever()


if __name__ == "__main__":
    main()
