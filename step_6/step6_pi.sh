#!/bin/bash
# Step 6 - re-measure only the MCU-budget files that changed (runs ON the Pi, detached, next to Step 5's runtime).
# Separate folders: Step 5 results in ~/saja/results are never touched.
set -u
cd ~/saja/step_5
export SAJA_ART=~/saja/artifacts6 SAJA_SAJB=~/saja/sajb6 SAJA_RES=~/saja/results6
export SAJA_PPL_WORKERS=${SAJA_PPL_WORKERS:-2}
mkdir -p "$SAJA_RES"
for task in export validate bench mem ppl; do
  echo "=== $(date +%H:%M:%S) $task ($(vcgencmd measure_temp 2>/dev/null) $(vcgencmd get_throttled 2>/dev/null))"
  python3 step5_pi.py "$task" || { echo "STEP6_PI_FAILED $task"; exit 1; }
done
echo "STEP6_PI_DONE $(date +%H:%M:%S) $(vcgencmd measure_temp 2>/dev/null) $(vcgencmd get_throttled 2>/dev/null)"
