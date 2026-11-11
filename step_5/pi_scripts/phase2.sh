#!/bin/sh
# runs after the timing chain (bench -> kbench -> variants -> sample)
while pgrep -f "^python3 step5_pi.py (bench|kbench|variants|sample)" >/dev/null || pgrep -f "^sh -c python3 step5_pi.py bench" >/dev/null; do sleep 20; done
cd ~/saja/step_5/runtime && make 2>&1 | tail -2
cd ~/saja/step_5
python3 step5_pi.py mem
python3 step5_pi.py baseline
python3 step5_pi.py ppl
echo PHASE2_DONE
