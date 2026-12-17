#!/bin/bash
while pgrep -f "run_blk.sh" >/dev/null; do sleep 30; done
P=4 JOBS=/root/drnav/exp11_jobs_pw.txt /root/drnav/run_exp11.sh
