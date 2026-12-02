#!/bin/sh
cd /root/drnav/experiments
export OMP_NUM_THREADS=4
../.venv/bin/python exp7_vacuum_policies.py --n 100000 > ../results/exp7_sift100k_log.txt 2>&1
../.venv/bin/python exp7_vacuum_policies.py --n 1000000 --fracs 0.10 --policies stock,prune,min4 > ../results/exp7_sift1000k_log.txt 2>&1
touch ../results/exp7.done
