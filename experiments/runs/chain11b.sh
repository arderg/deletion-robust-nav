#!/bin/bash
cd /root/drnav
while [ ! -f results/chain11.done ]; do sleep 60; done
JOBS=/root/drnav/exp11_jobs3.txt ./run_exp11.sh
touch results/chain11b.done
