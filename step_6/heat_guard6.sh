#!/bin/sh
# Step 6 copy of step_5/heat_guard.sh: pause the PPL processes (SIGSTOP) at >= 82 C, continue (SIGCONT) at <= 72 C,
# kill the run at >= 85 C (ppl is resumable). Pausing changes wall time only, never the computed numbers.
LOG=~/saja/results6/step6_pi.log
P="^/home/sudhansu_biswal/saja/step_5/runtime/saja ppl"
paused=0
sleep 20
while pgrep -f "step6_pi.sh" >/dev/null; do
  t=$(vcgencmd measure_temp | sed "s/[^0-9.]//g")
  if awk "BEGIN{exit !($t >= 85.0)}"; then
    pkill -CONT -f "$P"; pkill -f "^bash ./step6_pi.sh"; pkill -f "^python3 step5_pi.py"; pkill -f "$P"
    echo "$(date +%H:%M:%S) STEP6_PI_STOPPED_HEAT (temp=$t C, $(vcgencmd get_throttled))" >> $LOG; exit 0
  fi
  if [ $paused = 0 ] && awk "BEGIN{exit !($t >= 82.0)}"; then
    paused=1; echo "$(date +%H:%M:%S) heat guard: pause at $t C" >> $LOG
  elif [ $paused = 1 ] && awk "BEGIN{exit !($t <= 72.0)}"; then
    paused=0; pkill -CONT -f "$P"; echo "$(date +%H:%M:%S) heat guard: continue at $t C" >> $LOG
  fi
  [ $paused = 1 ] && pkill -STOP -f "$P"
  sleep 10
done
