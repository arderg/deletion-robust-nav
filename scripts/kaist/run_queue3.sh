#!/bin/sh
# repair-primitive sweep (patched pgvector with drnav_repair 3/4, repair_ef, backlinks); one job at a time
cd /root/drnav/experiments
export OMP_NUM_THREADS=4
R=../results
run() { log=$1; shift; echo "start $(date)" > $R/$log; ../.venv/bin/python "$@" >> $R/$log 2>&1; echo "exit $? $(date)" >> $R/$log; }
P1=stock,prune,patch,min2patch,min4patch,min8patch,ef16,ef32,nobl
run exp7v2_sift100k_log.txt  exp7_vacuum_policies.py --n 100000 --suffix _v2 --policies $P1
run exp8v2_sift100k_log.txt  exp8_churn_rounds.py --n 100000 --suffix _v2 --policies stock,patch,min4patch,min8patch
run exp7v2_glove100k_log.txt exp7_vacuum_policies.py --data glove --n 100000 --suffix _v2 --policies $P1
run exp8v2_glove100k_log.txt exp8_churn_rounds.py --data glove --n 100000 --suffix _v2 --policies stock,patch,min4patch,min8patch
run exp7v2_sift1000k_log.txt exp7_vacuum_policies.py --n 1000000 --fracs 0.01,0.10 --suffix _v2 --policies stock,patch,min4patch,min8patch,ef32
run exp7v2_gist100k_log.txt  exp7_vacuum_policies.py --data gist --n 100000 --queries 500 --fracs 0.10,0.20 --suffix _v2 --policies stock,patch,min4patch,min8patch
touch $R/queue3.done
