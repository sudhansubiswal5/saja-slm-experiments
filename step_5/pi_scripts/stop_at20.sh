#!/bin/sh
# Stop the held-out PPL run once 20 runs are saved in ppl.json (user request: heat prevention).
cd ~/saja/results
while true; do
  n=$(python3 -c "import json;print(len(json.load(open(\"ppl/ppl.json\"))))" 2>/dev/null || echo 0)
  if [ "$n" -ge 20 ]; then
    pkill -f "^/bin/sh ./phase3.sh"
    pkill -f "^python3 step5_pi.py ppl"
    pkill -f "^/home/sudhansu_biswal/saja/step_5/runtime/saja ppl"
    echo "$(date +%H:%M:%S) PHASE3_STOPPED_AT_20 ($n runs saved, $(vcgencmd measure_temp), $(vcgencmd get_throttled))" >> phase3.log
    exit 0
  fi
  sleep 30
done
