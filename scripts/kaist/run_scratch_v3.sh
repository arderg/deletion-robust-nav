#!/bin/sh
# scratch PG (port 5440, /tmp/pg2): wait for the v3scratch test, install the min_live/policy-7
# build, smoke test it, then the relatedness dial on SIFT and the osu! mapper/artist deletes
while kill -0 158865 2>/dev/null; do sleep 30; done
cd /tmp/pgv-new && PG_CONFIG=/tmp/pg2/bin/pg_config make install >/root/drnav/results/pg2-install.log 2>&1 || exit 1
su drnavpg -c "/tmp/pg2/bin/pg_ctl -D /tmp/pg2data -o \"-p 5440 -k /tmp/pg2run\" -l /tmp/pg2.log restart" || exit 1
sleep 5
cd /root/drnav/experiments_v3
export PGPORT=5440
P=stock,prune,patch,fresh,greator,local,local_bl2,local_live50,local_bl2_live50,min2local_live50
nice ../.venv/bin/python exp7_vacuum_policies.py --n 20000 --fracs 0.10 --patterns cluster --host /tmp/pg2run \
  --suffix _smoke7 --policies stock,fresh,greator,local_live50,local_bl2_live50,min2local_live50 \
  > ../results/exp7smoke7_log.txt 2>&1 || exit 1
nice ../.venv/bin/python exp7_vacuum_policies.py --n 100000 --fracs 0.10 \
  --patterns random,mix0.25,mix0.5,mix0.75,cluster --host /tmp/pg2run --suffix _dial --policies $P \
  > ../results/exp7dial_sift100k_log.txt 2>&1
nice ../.venv/bin/python exp7_vacuum_policies.py --data osu --n 100000 --fracs 0.10,0.20 \
  --patterns random,mapper,artist,cluster --host /tmp/pg2run --suffix _v3 --policies $P \
  > ../results/exp7v3_osu100k_log.txt 2>&1
touch ../results/scratch_v3.done
