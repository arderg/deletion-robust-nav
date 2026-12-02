cd ~/drnav/experiments
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=../.venv/bin/python
( nice -n 10 $PY ../tests/test_certificate.py > ../results/tests_log.txt 2>&1; echo "tests exit $?" >> ../results/tests_log.txt
  nice -n 10 $PY exp3_retrieval.py > ../results/exp3_log.txt 2>&1; echo "EXIT $?" >> ../results/exp3_log.txt ) &
( nice -n 10 $PY exp1_problem_size.py sift > ../results/exp1_sift_log.txt 2>&1; echo "EXIT $?" >> ../results/exp1_sift_log.txt ) &
( nice -n 10 $PY exp3_retrieval.py --data sift --n 100000 > ../results/exp3_sift100k_log.txt 2>&1; echo "EXIT $?" >> ../results/exp3_sift100k_log.txt ) &
wait
echo BATCH1_DONE > ../results/batch1.done
