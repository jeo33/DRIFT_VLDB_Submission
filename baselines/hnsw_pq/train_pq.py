#!/usr/bin/env python3
import sys, struct, numpy as np, faiss, time

base = sys.argv[1]
out_prefix = sys.argv[2]
m = int(sys.argv[3]) if len(sys.argv) > 3 else 0
nbits = int(sys.argv[4]) if len(sys.argv) > 4 else 8
ntrain = int(sys.argv[5]) if len(sys.argv) > 5 else 200000

def read_fvecs(p):
    a = np.fromfile(p, dtype=np.int32)
    d = a[0]
    return a.reshape(-1, d + 1)[:, 1:].view(np.float32).copy(), int(d)

t0 = time.time()
X, D = read_fvecs(base)
N = X.shape[0]
if m == 0: m = D // 2
print(f"N={N} D={D} m={m} nbits={nbits} (dsub={D//m}, {m*nbits//8} bytes/vector)", flush=True)

pq = faiss.ProductQuantizer(D, m, nbits)
rs = np.random.RandomState(1234)
idx = rs.choice(N, min(ntrain, N), replace=False)
pq.train(np.ascontiguousarray(X[idx]))
print(f"[pq] trained in {time.time()-t0:.0f}s", flush=True)

codes = pq.compute_codes(X)
print(f"[pq] codes {codes.shape} {codes.dtype} in {time.time()-t0:.0f}s", flush=True)
cent = faiss.vector_to_array(pq.centroids).reshape(m, 1 << nbits, D // m).astype(np.float32)

with open(out_prefix + "_pq_centroids.bin", "wb") as f:
    f.write(struct.pack("iii", m, 1 << nbits, D // m))
    cent.tofile(f)
with open(out_prefix + "_pq_codes.bin", "wb") as f:
    f.write(struct.pack("qi", N, m))
    codes.astype(np.uint8).tofile(f)
print(f"[pq] wrote {out_prefix}_pq_{{centroids,codes}}.bin  total {time.time()-t0:.0f}s", flush=True)


sel = rs.choice(N, 1000, replace=False)
rec = pq.decode(codes[sel])
err = np.linalg.norm(rec - X[sel], axis=1) / (np.linalg.norm(X[sel], axis=1) + 1e-9)
print(f"[pq] relative reconstruction error: mean {err.mean():.4f} p95 {np.percentile(err,95):.4f}")
