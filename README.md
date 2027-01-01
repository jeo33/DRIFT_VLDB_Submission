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
└── Appendix.pdf     appendix of the paper
```

`src/rtiva/rtiva.h` is DRIFT itself: the index layout, the triangle-inequality
window, the directional residual gate and the early-exit DCO.
