#!/usr/bin/env python3

import os
import numpy as np

DATASET = os.environ.get('DATASET', 'sift')
M       = int(os.environ.get('M', '500'))
K       = int(os.environ.get('K', '20'))
SEED    = int(os.environ.get('SEED', '42'))
TARGETS = [float(x) for x in os.environ.get('RECALL', '95,99,99.5').split(',') if x.strip()]
HERE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA    = os.path.join(HERE, 'data', DATASET)
OUT_DIR = os.environ.get('OUT_DIR', os.path.join(HERE, 'results'))

def read_fvecs(path):
    fv = np.fromfile(path, dtype=np.float32)
    dim = fv.view(np.int32)[0]
    return np.ascontiguousarray(fv.reshape(-1, 1 + dim)[:, 1:])

def first_existing(*ps):
    for p in ps:
        if os.path.exists(p):
            return p
    raise SystemExit(f'missing: {ps}')

print(f'[load] {DATASET}')
base = read_fvecs(first_existing(f'{DATA}/base.fvecs', f'{DATA}/{DATASET}_base.fvecs'))
N, D = base.shape
import glob
cen_f = sorted(glob.glob(f'{DATA}/{DATASET}_centroid_*.fvecs'))[0]
C = read_fvecs(cen_f)
Phi = read_fvecs(first_existing(os.environ.get('PFILE') or f'{DATA}/RTIVA_P.fvecs'))
P = Phi.shape[0]
print(f'[load] N={N} D={D} nlist={len(C)} P={P}')

cn = (C * C).sum(1)
assign = np.empty(N, dtype=np.int32)
for i in range(0, N, 8192):
    x = base[i:i+8192]
    assign[i:i+8192] = ((x*x).sum(1, keepdims=True) + cn[None, :] - 2*(x @ C.T)).argmin(1)

rng = np.random.default_rng(SEED)
qids = np.sort(rng.choice(N, size=min(M, N), replace=False))
Q = base[qids]

import faiss
faiss.omp_set_num_threads(faiss.omp_get_max_threads())
index = faiss.IndexFlatL2(D)
index.add(base)
D2, I = index.search(Q, K + 1)

self_at = (I == qids[:, None])
first_self = np.where(self_at.any(1), self_at.argmax(1), K)
keepmask = np.ones_like(I, dtype=bool)
keepmask[np.arange(len(Q)), first_self] = False
I  = I[keepmask].reshape(len(Q), K)
D2 = D2[keepmask].reshape(len(Q), K)
tau2 = D2[:, K-1]

print(f'[calc] sigma* for {len(Q)}x{K} pairs (vectorized)')
xi     = I.ravel()
x_all  = base[xi]
c_all  = C[assign[xi]]
if os.environ.get('RAWFRAME','') == '1':
    rq = np.repeat(Q, K, axis=0)
    rx = x_all
else:
    rq = np.repeat(Q, K, axis=0) - c_all
    rx = x_all - c_all
pq     = rq @ Phi.T
px     = rx @ Phi.T
a      = np.linalg.norm(pq, axis=1)
b      = np.linalg.norm(px, axis=1)
H      = np.count_nonzero((pq >= 0) != (px >= 0), axis=1)
theta  = np.pi * H / P
t2     = np.repeat(tau2, K)
nd     = (a >= 1e-12) & (b >= 1e-12)
with np.errstate(invalid='ignore', divide='ignore'):
    arg = (a*a + b*b - t2) / (2.0*a*b)
always_safe = nd & (arg <= -1.0)
never       = nd & (arg >=  1.0)
valid       = nd & (arg > -1.0) & (arg < 1.0)
delta       = theta - np.arccos(np.clip(arg, -1.0, 1.0))
sigv        = np.maximum(0.0, delta * 2.0*np.sqrt(P)/np.pi)
sig_star    = np.concatenate([np.zeros(int(always_safe.sum())), sigv[valid]])
never_safe  = int(never.sum())
n_pairs = len(sig_star) + never_safe
print(f'[calc] {n_pairs} pairs; never-safe (pruned at any sigma): '
      f'{never_safe} ({100.0*never_safe/n_pairs:.3f}%) -> recall ceiling '
      f'{100.0*(1-never_safe/n_pairs):.3f}%')

os.makedirs(OUT_DIR, exist_ok=True)
csv = os.path.join(OUT_DIR, f'{DATASET}_sigma_direct_K{K}.csv')
np.savetxt(csv, np.sort(sig_star), fmt='%.5f', header='sigma_star', comments='')
print(f'[out ] {csv}')

print(f'\n  recall(%)  ->  sigma (direct, conservative)   [{DATASET} K={K}, P={P}, no mask]')
for t in TARGETS:

    q_needed = (t/100.0 * n_pairs - never_safe*0) / n_pairs
    max_reach = 1.0 - never_safe / n_pairs
    if t/100.0 > max_reach:
        print(f'  {t:>7.2f}    ->   unreachable (ceiling {100*max_reach:.3f}%)')
        continue
    qq = (t/100.0) / max_reach if max_reach < 1 else t/100.0
    sig = float(np.quantile(sig_star, min(qq, 1.0)))
    print(f'  {t:>7.2f}    ->   sigma >= {sig:.3f}')

print('\n  loss-curve sample (gate-only, tau = final top-K distance):')
for s in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
    loss = 100.0 * (np.count_nonzero(sig_star > s) + never_safe) / n_pairs
    print(f'    sigma={s:3.1f}  predicted recall = {100.0-loss:7.3f}%')
