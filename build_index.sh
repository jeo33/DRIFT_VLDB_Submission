#!/bin/bash
set -e
if [ $# -lt 2 ]; then
    echo "usage: $0 <dataset> <nlist> [K]"
    exit 1
fi
DS=$1
NLIST=$2
K=${3:-100}
PY=${PYTHON:-python}
cd "$(dirname "$0")"
D=data/$DS
INDEX=$D/${DS}_drift_${NLIST}.index

if [ ! -x src/index_drift ] || [ src/index_drift.cpp -nt src/index_drift ] || [ src/drift/drift.h -nt src/index_drift ]; then
    g++ -O3 -mpopcnt -fopenmp -I src -o src/index_drift src/index_drift.cpp
fi

DATASETS=$DS $PY data/getGT.py
if [ ! -f $D/DRIFT_P_full.fvecs ]; then
    $PY data/train_drift_fast.py --dataset $DS --nlist $NLIST --pca_dims 64
fi
if [ ! -f $D/DRIFT_E/0.10.fvecs ]; then
    NLIST=$NLIST $PY data/getEpsilon_pool_fast.py $DS
fi
DATASETS=$DS $PY data/gen_gate_basis.py
if [ ! -f $INDEX ]; then
    ./src/index_drift -d $D/${DS}_base.fvecs -c $D/${DS}_centroid_${NLIST}.fvecs \
        -p $D/RAND_PD.fvecs -l $D/RAND_LMDD.fvecs \
        -P $D/DRIFT_P_full.fvecs -L $D/DRIFT_LMD_full.fvecs \
        -i $INDEX
fi
if [ ! -s $D/sigma_K$K.txt ]; then
    DATASET=$DS M=300 K=$K RECALL=99.9 PFILE=$D/RAND_PD.fvecs OUT_DIR=$D $PY data/calibrate_sigma_fast.py | tee $D/calibrate_K$K.log
    grep 'sigma >=' $D/calibrate_K$K.log | awk '{print $NF}' > $D/sigma_K$K.txt
fi
echo "index: $INDEX"
echo "slack for K=$K: $(cat $D/sigma_K$K.txt)"
