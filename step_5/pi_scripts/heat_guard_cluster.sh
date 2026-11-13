#!/bin/sh
# Clustering validation (STEP5_CLUSTER_PLAN.md): heat_guard.sh with the saja2 patterns. Only the untimed PPL
# processes are paused (SIGSTOP at >= 82 C, SIGCONT at <= 72 C); timed commands are never touched.
# Backstop: at >= 85 C stop the run (every stage is resumable).
LOG=~/saja/results/clustering/run.log
P="^/home/sudhansu_biswal/saja/step_5/runtime_c/saja2 ppl"
paused=0
sleep 20
while pgrep -f "^python3 step5_cluster_pi.py all" >/dev/null; do
  t=$(vcgencmd measure_temp | sed "s/[^0-9.]//g")
  if awk "BEGIN{exit !($t >= 85.0)}"; then
    pkill -CONT -f "$P"; pkill -f "^python3 step5_cluster_pi.py all"; pkill -f "^/home/sudhansu_biswal/saja/step_5/runtime_c/saja2 "
    echo "$(date +%H:%M:%S) CLUSTER_STOPPED_HEAT (temp=$t C, $(vcgencmd get_throttled))" >> $LOG; exit 0
  fi
  if [ $paused = 0 ] && awk "BEGIN{exit !($t >= 82.0)}"; then
    paused=1; echo "$(date +%H:%M:%S) heat guard: pause at $t C" >> $LOG
  elif [ $paused = 1 ] && awk "BEGIN{exit !($t <= 72.0)}"; then
    paused=0; pkill -CONT -f "$P"; echo "$(date +%H:%M:%S) heat guard: continue at $t C" >> $LOG
  fi
  [ $paused = 1 ] && pkill -STOP -f "$P"
  sleep 10
done
