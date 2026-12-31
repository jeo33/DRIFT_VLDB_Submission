# DRIFT: Directional Residual IVF Filter

This repository contains the implementation of DRIFT and HNSW-DRIFT, together
with the source code of the baselines measured in the paper. This README
explains how to build and run DRIFT and HNSW-DRIFT.

## Layout

```text
.
├── src/            DRIFT: index builders and the query driver
├── data/           Index construction in Python: k-means, rotations, tolerance tables, slack calibration
├── hnsw_drift/     HNSW-DRIFT
├── TRIM/           baseline (the authors' release)
├── Tribase/        baseline (the authors' release)
└── baselines/      the other baselines
```

## Requirements

* A C++17 compiler with OpenMP (the paper uses g++ 13.3.0 on Ubuntu 24.04)
* Python 3.8 or newer with `numpy`, `faiss` and `tqdm`
* OpenBLAS, for the SIMD build of DRIFT and for `index_rtiva_blas`

## Build settings

The paper reports two settings. Both run one query at a time on one thread
unless stated otherwise.

**Without SIMD** (the main experiments). Every program is compiled with

```text
-O3 -mpopcnt -fopenmp
```

and without `-march=native`.

**With SIMD.** The same sources are compiled with `-march=native` on a CPU
with AVX-512, and DRIFT switches to its AVX-512 scan.

## Data files

All programs read `.fvecs` (vectors) and `.ivecs` (ground truth). The commands
below assume a folder `data/<ds>/` that holds

```text
<ds>_base.fvecs   <ds>_query.fvecs   <ds>_groundtruth.ivecs
```

`<nlist>` is the number of IVF clusters and `<K>` the number of neighbors
(100 or 20 in the paper).

## DRIFT: `src/`, `data/`

### Programs

```bash
g++ -O3 -mpopcnt -fopenmp -I src -o src/index_rtiva src/index_rtiva.cpp
g++ -O3 -mpopcnt -fopenmp -I src -o src/search_ivf  src/search_ivf.cpp
```

`src/rtiva/rtiva.h` is DRIFT: the index layout, the triangle-inequality
window, the directional residual gate and the early-exit DCO.

### Index construction

Run the steps in order. Each step writes its output into `data/<ds>/`.

```bash
# 1. ground truth, if the dataset has none
DATASETS=<ds> python data/getGT.py

# 2. k-means partition and pooled-residual PCA basis
python data/train_rtiva_fast.py --dataset <ds> --nlist <nlist> --pca_dims 64

# 3. early-exit tolerance table in the pooled-residual basis
NLIST=<nlist> python data/getEpsilon_pool_fast.py <ds>

# 4. random orthogonal rotation for the residual signatures (seed 1234)
DATASETS=<ds> python data/gen_gate_basis.py

# 5. DRIFT index
./src/index_rtiva -d data/<ds>/<ds>_base.fvecs -c data/<ds>/<ds>_centroid_<nlist>.fvecs \
    -p data/<ds>/RAND_PD.fvecs      -l data/<ds>/RAND_LMDD.fvecs \
    -P data/<ds>/RTIVA_P_full.fvecs -L data/<ds>/RTIVA_LMD_full.fvecs \
    -i data/<ds>/<ds>_rtiva_<nlist>_rrD.index

# 6. DRG slack, one value per K (target retention 99.9 %, M = 300 sampled queries)
DATASET=<ds> M=300 K=<K> RECALL=99.9 PFILE=data/<ds>/RAND_PD.fvecs OUT_DIR=data/<ds> python data/calibrate_sigma_fast.py
```

Step 2 runs k-means when `data/<ds>/<ds>_centroid_<nlist>.fvecs` does not
exist and reuses the file when it does. In the paper, DRIFT and the IVF
baselines share one partition, which `data/ivf_fast.py` writes to that file
before step 2. Step 6 prints a line
`99.90 -> sigma >= <value>`. That value is the slack passed to the query
program with `-S`.

`src/index_rtiva_blas.cpp` builds the same index layout as `index_rtiva`. It
computes the two D x D transformations with OpenBLAS over blocks of vectors
and can reuse the cluster assignment saved in step 2 (`-A <assign.npy>`). The
construction times in the paper are measured with this builder.

```bash
g++ -O3 -std=c++17 -mpopcnt -fopenmp -I src -o src/index_rtiva_blas src/index_rtiva_blas.cpp -lopenblas
```

### Queries

`search_ivf -d 5` runs DRIFT and prints one line per `nprobe` value with
recall, QPS and the pruning counters. `NPROBE_LIST` sets the sweep and
`QPS_WARMUP` the warm-up time in seconds (90 in the paper).

```bash
OMP_NUM_THREADS=1 RTIVA_USE_MASK=0 RTIVA_USE_PEFF=0 RTIVA_USE_X0=0 QPS_WARMUP=90 NPROBE_LIST="10,20,40,80,160" \
  ./src/search_ivf -d 5 -n <ds> -i data/<ds>/<ds>_rtiva_<nlist>_rrD.index \
    -q data/<ds>/<ds>_query.fvecs -g data/<ds>/<ds>_groundtruth.ivecs \
    -s data/<ds>/RTIVA_E/0.10.fvecs -S <sigma> -k <K> -r <out.log>
```

### SIMD build

```bash
g++ -O3 -march=native -mpopcnt -fopenmp -ffp-contract=off -DDRIFT_BLAS -I src -o src/search_ivf_simd src/search_ivf.cpp -lopenblas
```

The AVX-512 scan is selected at run time with `DRIFT_SIMD=1`. The command is
the query command above with `DRIFT_SIMD=1` added to the environment and
`search_ivf_simd` as the program. It reads the same index file. It tests
candidates in blocks of 16 and passes the survivors of a window of blocks to
the DCO. `DRIFT_SIMD_WIN` sets the window (32 blocks by default),
`DRIFT_QMASK` the fraction of signature bits left out per query and
`DRIFT_PROG_SIGMA_ADD` the extra slack on the intermediate signature
checkpoints.

### Multiple threads

`baselines/ivf_mt/search_ivf_mt_a.cpp` runs the single-thread search over the
queries in parallel, one query per thread. `MT_THREADS` sets the number of
threads and `MT_REPEAT` the number of passes over the queries. The
command-line options are those of `search_ivf`, and the sweep is set by
`MAX_NPROBE` and `NPROBE_POINTS`.

```bash
g++ -O3 -mpopcnt -fopenmp -DMT_QPS -I baselines/ivf_mt/inc -I src -o baselines/ivf_mt/search_ivf_mt baselines/ivf_mt/search_ivf_mt_a.cpp
```

## HNSW-DRIFT: `hnsw_drift/`

DRIFT's gate and early-exit DCO on the HNSW search. Each vertex stores the
signature of its residual, and a gated neighbor still enters the candidate
queue with its estimated distance.

### Programs

```bash
cd hnsw_drift
g++ -O3 -mpopcnt -fopenmp -I. -I../src build_hnsw_par.cpp -o build_hnsw_par
g++ -O3 -mpopcnt -fopenmp -I. -I../src bench_hnsw_drift_pcaplus2.cpp -o bench_hnsw_drift
cd ..
```

### Input files

The query program loads the following files from `data/<ds>/`, in addition to
the query and ground-truth files:

```text
O.fvecs                        random orthogonal transformation
P.fvecs   LMD.fvecs            PCA transformation and eigenvalues
E/0.10.fvecs                   tolerance table for the PCA order
<ds>_centroid_1000.fvecs       1,000 reference centroids
RTIVA_P_full.fvecs   RTIVA_LMD_full.fvecs   RTIVA_E/0.10.fvecs   (DRIFT steps 2 and 3 above)
```

The first four lines are produced by

```bash
DATASETS=<ds> python data/randomized_fast.py
DATASETS=<ds> python data/pca_fast.py
DATASETS=<ds> python data/getEpsilon_fast.py
DATASETS=<ds> NLIST=1000 python data/ivf_fast.py
```

### Graph construction

The graph is built over the PCA-rotated vectors (M 16, efConstruction 500).
The query program expects it at `<graph dir>/P<ds>_ef500_M16.index`.

```bash
./hnsw_drift/build_hnsw_par data/<ds>/<ds>_base.fvecs <graph dir>/P<ds>_ef500_M16.index 500 16 data/<ds>/P.fvecs
```

### Queries

`bench_hnsw_drift` runs its methods by number, and 6 is HNSW-DRIFT with the
environment below. It prints one line per `ef` value and slack value.

```bash
WORK_DIR=<graph dir> DRIFT_RECSLOT=1 DRIFT_TWOPASS=1 DRIFT_PLUS=1 DRIFT_UPPER_EE=1 DRIFT_SLOTFRONT=1 QPS_WARMUP=90 \
  ./hnsw_drift/bench_hnsw_drift data/<ds> <ds> <K> <nq|0> "<ef list>" "<slack list>" <signature bits> "6"
```

## Datasets

| Dataset | Vectors | Dimensions | Queries | nlist |
|---|---:|---:|---:|---:|
| DEEP100M | 100,000,000 | 96 | 1,000 | 10,000 |
| SIFT | 1,000,000 | 128 | 10,000 | 1,000 |
| Tiny5M | 5,000,000 | 384 | 1,000 | 2,048 |
| MSong | 994,185 | 420 | 1,000 | 1,000 |
| Cohere-10M | 10,000,000 | 768 | 1,000 | 3,162 |
| GIST | 1,000,000 | 960 | 1,000 | 1,000 |
| MS MARCO-1M | 1,000,000 | 1,024 | 1,677 | 1,000 |
| BookCorpus | 9,250,529 | 1,024 | 1,000 | 3,041 |
| OpenAI-1536 | 990,000 | 1,536 | 1,000 | 995 |
| OpenAI-C4 | 5,000,000 | 1,536 | 1,000 | 2,236 |
| OpenAI-3072 | 990,000 | 3,072 | 1,000 | 995 |
| FANNS-4096 | 2,735,264 | 4,096 | 1,000 | 1,654 |
| HotpotQA | 5,233,329 | 1,024 | 1,000 | 2,288 |
| MS MARCO-8.8M | 8,841,823 | 1,024 | 1,000 | 2,974 |

Ground truth is the exact Euclidean top-100 of each query.
