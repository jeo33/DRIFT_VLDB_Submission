# DRIFT: Directional Residual IVF Filter

This repository contains the implementation of DRIFT and HNSW-DRIFT, together
with the source code of the baselines measured in the paper *DRIFT: An
Efficient Direction-Aware IVF Query Engine for Approximate Nearest Neighbor
Search*.

## Layout

```text
.
├── src/             DRIFT: index builders and the query driver
├── data/            Index construction in Python: k-means, rotations, tolerance tables, slack calibration
├── hnsw_drift/      HNSW-DRIFT
├── TRIM/            baseline (the authors' release)
├── Tribase/         baseline (the authors' release)
├── baselines/       the other baselines
├── build_index.sh   builds a DRIFT index for one dataset
├── query.sh         runs the DRIFT queries on a built index
└── Appendix.pdf     appendix of the paper
```

`src/drift/drift.h` is DRIFT itself: the index layout, the triangle-inequality
window, the directional residual gate and the early-exit DCO.

## Run IVF-DRIFT

DRIFT needs g++ with C++17 and OpenMP, and Python 3.8 or newer with `numpy`,
`faiss` and `tqdm`. The SIMD build also needs OpenBLAS.

Put the dataset into `data/<ds>/` as `<ds>_base.fvecs` and `<ds>_query.fvecs`.
Then build the index and run the queries, where `<nlist>` is the number of IVF
clusters and `<K>` the number of neighbors:

```bash
./build_index.sh <ds> <nlist> <K>
./query.sh <ds> <nlist> <K>
```

`build_index.sh` compiles the index builder, computes the ground truth if the
dataset has none, builds the index and calibrates the slack for `<K>`.
`query.sh` compiles the query program and prints one line per `nprobe` value,
with recall and QPS. This is the setting without SIMD, used in the main
experiments of the paper.

For the AVX-512 setting, run the queries with `SIMD=1`. It uses the same index:

```bash
SIMD=1 ./query.sh <ds> <nlist> <K>
```

## Acknowledgement

The DRIFT implementation is based on the open-source code of
[ADSampling](https://github.com/gaoj0017/ADSampling) and
[DADE](https://github.com/Ur-Eine/DADE). We thank their authors for releasing
it.
