#!/bin/bash
# wait until the 1M traces exist and their replays have started, then run block-order timing groups
while [ ! -f /root/drnav/results/trace_sift1m_td_s2.npz ] || pgrep -f "^../.venv/bin/python gen_workload" >/dev/null; do sleep 30; done
sleep 120
P=4 JOBS=/root/drnav/exp11_jobs_blk.txt /root/drnav/run_exp11.sh
