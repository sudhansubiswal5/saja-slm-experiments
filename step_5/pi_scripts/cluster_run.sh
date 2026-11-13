#!/bin/sh
# Clustering validation run on the Pi: python3 step5_cluster_pi.py all (hk2, hk1, kbench, lut, bench, ppl, mem).
cd ~/saja/step_5
python3 step5_cluster_pi.py all
echo "$(date +%H:%M:%S) CLUSTER_RUN_END exit $?"
