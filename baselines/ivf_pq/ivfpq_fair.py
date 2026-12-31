#!/usr/bin/env python3
import os, sys, time, csv
os.environ.setdefault('FAISS_OPT_LEVEL', 'generic')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import faiss

DS, BASE, QUERY, GT, NLIST, CAP, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
K, K_FACTOR, NBITS = int(os.environ.get('IVFPQ_K', '100')), 10.0, 8
WARMUP = float(os.environ.get('QPS_WARMUP', '0'))

opts = faiss.get_compile_options()
assert 'GENERIC' in opts, f'faiss is not the generic build: {opts}'
faiss.omp_set_num_threads(1)
print(f'faiss {faiss.__version__} compile={opts.strip()} threads={faiss.omp_get_max_threads()}', flush=True)


def read_fvecs(p):
    a = np.fromfile(p, dtype=np.float32); d = a.view(np.int32)[0]
    return np.ascontiguousarray(a.reshape(-1, 1 + d)[:, 1:])

def read_ivecs(p):
    a = np.fromfile(p, dtype=np.int32); d = a[0]
    return np.ascontiguousarray(a.reshape(-1, 1 + d)[:, 1:])

def nprobe_grid(C, cap, n=int(os.environ.get('NPROBE_POINTS', '36'))):
    if cap and cap < C: C = cap
    last, out = -1, []
    for i in range(n):
        v = int(0.5 + C ** (i / (n - 1)))
        if v > last: out.append(v); last = v
    return out


X = read_fvecs(BASE); Q = read_fvecs(QUERY); G = read_ivecs(GT)
MAXQ = int(os.environ.get('MAXQ', '0'))
if MAXQ > 0: Q, G = Q[:MAXQ], G[:MAXQ]
N, D = X.shape; M = D // 2
assert G.shape[1] >= K
GT_sets = [set(r[:K].tolist()) for r in G]
print(f'{DS}: N={N} D={D} nq={len(Q)} nlist={NLIST} m={M} nbits={NBITS} k_factor={K_FACTOR}', flush=True)

idx_path = os.path.join(os.path.dirname(OUT), f'{DS}_ivfpq_C{NLIST}_m{M}_nb{NBITS}.index')
if os.path.exists(idx_path):
    index = faiss.read_index(idx_path); print(f'loaded {idx_path}', flush=True)
else:
    t0 = time.time()
    quantizer = faiss.IndexFlatL2(D)
    index = faiss.IndexIVFPQ(quantizer, D, NLIST, M, NBITS)
    index.train(X); index.add(X)
    faiss.write_index(index, idx_path)
    print(f'built+saved {idx_path} in {time.time()-t0:.0f}s', flush=True)
assert index.ntotal == N

if WARMUP > 0:
    t0 = time.perf_counter(); s = 0.0
    while time.perf_counter() - t0 < WARMUP: s += 1e-9
    print(f'[warmup] {WARMUP:.0f}s (steady-turbo ramp)', flush=True)

can_size = max(K, int(K * K_FACTOR))
rows = []
NPROBE_LIST = [int(t) for t in os.environ.get('NPROBE_LIST', '').replace(',', ' ').split() if t.isdigit()]
for nprobe in (NPROBE_LIST or nprobe_grid(NLIST, CAP)):
    index.nprobe = nprobe
    times, hits = [], 0
    for i in range(len(Q)):
        q = Q[i:i + 1]
        t0 = time.perf_counter()
        _, I = index.search(q, can_size)
        ids = I[0]; ids = ids[ids >= 0]
        d = ((X[ids] - q[0]) ** 2).sum(1)
        kk = min(K, len(ids))
        top = ids[np.argpartition(d, kk - 1)[:kk]] if kk < len(ids) else ids
        times.append(time.perf_counter() - t0)
        hits += len(GT_sets[i].intersection(top.tolist()))
    recall = 100.0 * hits / (len(Q) * K); qps = 1.0 / float(np.median(times))
    rows.append((nprobe, recall, qps))
    print(f'  nprobe={nprobe:>5}  recall={recall:7.3f}%  QPS={qps:9.2f}', flush=True)

with open(OUT, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['nprobe', 'Recall', 'QPS']); w.writerows(rows)
print(f'saved {OUT}')
