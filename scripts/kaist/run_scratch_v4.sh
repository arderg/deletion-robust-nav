#!/bin/sh
# scratch PG (port 5440): after the SIFT dial run, the repair-policy grid on osu! 100K
while kill -0 161029 2>/dev/null; do sleep 30; done
cd /root/drnav/experiments_v3
export PGPORT=5440
# reference points: stock (+ back-link / bounded-search variants), cut, patch, FreshDiskANN, Greator
G=stock,r1b2,r1b0,r1e16,r1e16b0,prune,patch,fresh,greator
# back-links (none / new only / all) x trigger (always local / cut below 2 / patch below 2 or 4)
G=$G,r5b0,r5b2,r5b1,r6m2b0,r6m2b2,r6m2b1,r7m2b0,r7m2b2,r7m2b1,r7m4b0,r7m4b2,r7m4b1
# candidate pool size, then the search-fallback threshold
G=$G,r5x0b2,r5x2b2,r5b2l25,r5b2l50,r5b2l75,r5b2l90,r7m2b2l50,r7m2b2l90
nice ../.venv/bin/python exp7_vacuum_policies.py --data osu --n 100000 --queries 5000 --fracs 0.10 \
  --patterns random,mapper,cluster --host /tmp/pg2run --suffix _grid --policies $G \
  > ../results/exp7grid_osu100k_log.txt 2>&1
touch ../results/scratch_v4.done
