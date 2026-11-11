#!/bin/sh
# Thermal governor for the PPL run: pause all PPL processes (SIGSTOP) at >= 82 C, continue (SIGCONT) at <= 72 C.
# Pausing changes wall time only, never the computed numbers. Backstop: kill the run at >= 85 C (it is resumable).
LOG=~/saja/results/phase3.log
P="^/home/sudhansu_biswal/saja/step_5/runtime/saja ppl"
paused=0
sleep 20
while pgrep -f "^/bin/sh ./phase3.sh" >/dev/null; do
  t=$(vcgencmd measure_temp | sed "s/[^0-9.]//g")
  if awk "BEGIN{exit !($t >= 85.0)}"; then
    pkill -CONT -f "$P"; pkill -f "^/bin/sh ./phase3.sh"; pkill -f "^python3 step5_pi.py ppl"; pkill -f "$P"
    echo "$(date +%H:%M:%S) PHASE3_STOPPED_HEAT (temp=$t C, $(vcgencmd get_throttled))" >> $LOG; exit 0
  fi
  if [ $paused = 0 ] && awk "BEGIN{exit !($t >= 82.0)}"; then
    paused=1; echo "$(date +%H:%M:%S) heat guard: pause at $t C" >> $LOG
  elif [ $paused = 1 ] && awk "BEGIN{exit !($t <= 72.0)}"; then
    paused=0; pkill -CONT -f "$P"; echo "$(date +%H:%M:%S) heat guard: continue at $t C" >> $LOG
  fi
  [ $paused = 1 ] && pkill -STOP -f "$P"     # also catches a job the pool started meanwhile
  sleep 10
done
