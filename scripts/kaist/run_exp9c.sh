#!/bin/sh
cd /root/drnav/experiments_v3
export OMP_NUM_THREADS=1
for cfg in "--pattern mapper --frac 0.20" "--pattern cluster --frac 0.10"; do
  nice ../.venv/bin/python exp9_payg.py --n 50000 --L 16 --upgrade add --strategies search,cut,borrow_add,payg,payg_rand $cfg
done
touch ../results/exp9c.done
