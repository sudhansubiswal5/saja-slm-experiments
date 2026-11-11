"""Generate a TinyStories story on the Pi with the SAJA C runtime (Step 5).

    python3 story.py                                   8M ESP32-S3 model, random seed
    python3 story.py --model tinystories-1m/F20 --tokens 200 --seed 7 --temp 0.8 --act f32
    python3 story.py --list                            all compressed models on this Pi
"""
import argparse
import json
import random
import subprocess
import sys
import time

sys.argv_backup, sys.argv = sys.argv, ["x"]
import step5_pi as P  # noqa: E402
sys.argv = sys.argv_backup

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="tinystories-8m/esp32s3", help="<model>/<config>, see --list")
ap.add_argument("--tokens", type=int, default=200)
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--temp", type=float, default=0.8)
ap.add_argument("--act", choices=["f32", "a8"], default="a8", help="f32 = W-only, a8 = INT8 activations")
ap.add_argument("--list", action="store_true")
a = ap.parse_args()

if a.list:
    for f in sorted(P.SAJB.glob("tinystories-*/*.sajb")):
        print(f"{f.parent.name}/{f.stem:14s} {f.stat().st_size / 1e6:6.2f} MB")
    sys.exit()

seed = a.seed if a.seed is not None else random.randrange(1, 10**6)
f = P.SAJB / f"{a.model}.sajb"
t0 = time.time()
r = subprocess.run([str(P.BIN), "gen", str(f), str(a.tokens), str(seed), str(a.temp), "--act", a.act],
                   capture_output=True, text=True)
if r.returncode:
    sys.exit(r.stderr)
dt = time.time() - t0
print(P.decode_tokens(json.loads(r.stdout)["tokens"]))
print(f"\n[{a.model}, {f.stat().st_size / 1e6:.2f} MB, seed {seed}, temp {a.temp}, act {a.act}: "
      f"{a.tokens} tokens in {dt:.2f} s = {a.tokens / dt:.0f} tokens/s incl. loading]")
