#!/bin/bash
set -e
if [ $# -lt 2 ]; then
    echo "usage: [SIMD=1] $0 <dataset> <nlist> [K]"
    exit 1
fi
DS=$1
NLIST=$2
K=${3:-100}
cd "$(dirname "$0")"
D=data/$DS
INDEX=$D/${DS}_drift_${NLIST}.index
if [ ! -f $INDEX ] || [ ! -s $D/sigma_K$K.txt ]; then
    echo "run ./build_index.sh $DS $NLIST $K first"
    exit 1
fi

if [ "${SIMD:-0}" = 1 ]; then
    BIN=src/search_ivf_simd
    OUT=$D/drift_simd_K$K.log
    export DRIFT_SIMD=1
    if [ ! -x $BIN ] || [ src/search_ivf.cpp -nt $BIN ] || [ src/drift/drift.h -nt $BIN ]; then
        g++ -O3 -march=native -mpopcnt -fopenmp -ffp-contract=off -DDRIFT_BLAS -I src -o $BIN src/search_ivf.cpp -lopenblas
    fi
else
    BIN=src/search_ivf
    OUT=$D/drift_K$K.log
    if [ ! -x $BIN ] || [ src/search_ivf.cpp -nt $BIN ] || [ src/drift/drift.h -nt $BIN ]; then
        g++ -O3 -mpopcnt -fopenmp -I src -o $BIN src/search_ivf.cpp
    fi
fi

OMP_NUM_THREADS=1 QPS_WARMUP=${QPS_WARMUP:-90} NPROBE_LIST=${NPROBE_LIST:-10,20,40,80,160} \
    ./$BIN -d 5 -n $DS -i $INDEX \
    -q $D/${DS}_query.fvecs -g $D/${DS}_groundtruth.ivecs \
    -s $D/DRIFT_E/0.10.fvecs -S $(cat $D/sigma_K$K.txt) -k $K -r $OUT
cat $OUT
