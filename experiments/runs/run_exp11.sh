#!/bin/bash
# exp11: real PostgreSQL trace replays, 4 at a time (one table each)
cd /root/drnav/experiments_v3
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
P=${P:-4}
JOBS=${JOBS:-/root/drnav/exp11_jobs.txt}
grep -v '^#' $JOBS | xargs -P $P -L1 sh -c 'f=../results/exp11_$0_$1$2.log; [ -f ../results/exp11_$0_ef20_$1$2.done ] && exit 0; ../.venv/bin/python exp11_pg_replay.py --trace ../results/trace_$0.npz --strategy $1 ${2:+--tag $2} $3 > $f 2>&1 && touch ../results/exp11_$0_ef20_$1$2.done'
touch ../results/exp11_$(basename $JOBS .txt).done
