#!/bin/sh
while [ ! -e /root/drnav/results/exp9.done ]; do sleep 30; done
cd /root/drnav/experiments_v3
export OMP_NUM_THREADS=2
/usr/bin/time -f "elapsed %e s" nice ../.venv/bin/python exp9_payg.py --n 50000 --L 16 --pattern mapper --frac 0.10 --upgrade add && /usr/bin/time -f "elapsed %e s" nice ../.venv/bin/python exp9_payg.py --n 50000 --L 16 --pattern cluster --frac 0.20 --upgrade add
touch ../results/exp9b.done
