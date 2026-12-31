#!/usr/bin/env python3
import sys, numpy as np, faiss
def read_fvecs(p):
    a = np.fromfile(p, dtype=np.float32); d = int(a.view(np.int32)[0]); return np.ascontiguousarray(a.reshape(-1, d + 1)[:, 1:])
base, cent, out = sys.argv[1:4]
C = read_fvecs(cent); idx = faiss.IndexFlatL2(C.shape[1]); idx.add(C)
X = read_fvecs(base); ids = np.empty(len(X), dtype=np.int32)
for s in range(0, len(X), 1_000_000):
    _, I = idx.search(X[s:s + 1_000_000], 1); ids[s:s + 1_000_000] = I[:, 0]
rows = np.empty((len(ids), 2), dtype=np.int32); rows[:, 0] = 1; rows[:, 1] = ids; rows.tofile(out)
cnt = np.bincount(ids, minlength=len(C)); print(f'N={len(X)} D={X.shape[1]} K={len(C)} list sizes min/mean/max = {cnt.min()}/{cnt.mean():.0f}/{cnt.max()} empty={int((cnt==0).sum())}')
