set -e
cd ~/drnav
/snap/bin/uv venv --python /usr/bin/python3.10 .venv
/snap/bin/uv pip install --python .venv/bin/python numpy scipy faiss-cpu matplotlib h5py
.venv/bin/python -c "import numpy, scipy, faiss, h5py; print(\"deps ok\", numpy.__version__, scipy.__version__, faiss.__version__)"
mkdir -p data/ann
for f in sift-128-euclidean glove-100-angular gist-960-euclidean; do
  curl -sS -L -C - -o data/ann/$f.hdf5 http://ann-benchmarks.com/$f.hdf5 && echo "downloaded $f"
done
ls -la data/ann
echo SETUP_DONE
