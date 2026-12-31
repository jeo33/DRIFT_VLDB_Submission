#!/usr/bin/env python3

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = os.environ.get('DATASETS', 'sift').split(',')
SEED = int(os.environ.get('GATE_SEED', '1234'))

def read_dim(path):
    return int(np.fromfile(path, dtype=np.int32, count=1)[0])

def write_fvecs(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    n, d = arr.shape
    out = np.empty((n, d + 1), dtype=np.float32)
    out.view(np.int32)[:, 0] = d
    out[:, 1:] = arr
    out.tofile(path)

for ds in DATASETS:
    ddir = os.path.join(HERE, ds)
    base = next((p for p in (os.path.join(ddir, f'{ds}_base.fvecs'),
                             os.path.join(ddir, 'base.fvecs'))
                 if os.path.exists(p)), None)
    if base is None:
        print(f'[skip] {ds}: no base.fvecs under {ddir}')
        continue
    D = read_dim(base)
    w_path = os.path.join(ddir, 'RAND_PD.fvecs')
    l_path = os.path.join(ddir, 'RAND_LMDD.fvecs')
    if os.path.exists(w_path) and os.path.exists(l_path):
        if read_dim(w_path) == D:
            print(f'[keep] {ds}: RAND_PD.fvecs exists (D={D})')
            continue
        print(f'[redo] {ds}: RAND_PD dim {read_dim(w_path)} != D={D}')
    Q, _ = np.linalg.qr(np.random.default_rng(SEED).standard_normal((D, D)))
    write_fvecs(w_path, np.ascontiguousarray(Q.T))
    write_fvecs(l_path, np.ones((1, D), dtype=np.float32))
    print(f'[done] {ds}: RAND_PD.fvecs + RAND_LMDD.fvecs (D={D}, seed={SEED})')
