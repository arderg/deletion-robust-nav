#!/bin/sh
# waits for run_exp7.sh, then runs the rest one at a time; each step logs and continues on failure
cd /root/drnav/experiments
export OMP_NUM_THREADS=4
R=../results
while [ ! -f $R/exp7.done ]; do sleep 60; done
run() { log=$1; shift; echo "start $(date)" > $R/$log; ../.venv/bin/python "$@" >> $R/$log 2>&1; echo "exit $? $(date)" >> $R/$log; }
run exp8_sift100k_log.txt  exp8_churn_rounds.py --n 100000
run exp7_glove100k_log.txt exp7_vacuum_policies.py --data glove --n 100000
run exp8_glove100k_log.txt exp8_churn_rounds.py --data glove --n 100000
run exp7_gist100k_log.txt  exp7_vacuum_policies.py --data gist --n 100000 --queries 500 --policies stock,prune,min4
run exp8_sift100k_f02_log.txt exp8_churn_rounds.py --n 100000 --frac 0.02 --rounds 25 --policies stock,prune,min8 --dbname postgres
touch $R/queue2.done
