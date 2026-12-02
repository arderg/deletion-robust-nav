#!/bin/sh
cd /root/drnav/experiments_v3
export OMP_NUM_THREADS=2
for cfg in "--pattern mapper --frac 0.10" "--pattern cluster --frac 0.20"; do
  /usr/bin/time -f "elapsed %e s" nice ../.venv/bin/python exp9_payg.py --n 50000 --L 16 $cfg
done
touch ../results/exp9.done
