import os
import sys
import numpy as np
import faiss
from scipy.interpolate import interp1d

DATA = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')), 'data')

def read_fvecs(path, maxn=None):
    a = np.fromfile(path, dtype=np.float32)
    d = int(a.view(np.int32)[0])
    a = a.reshape(-1, d + 1)[:, 1:]
    return np.ascontiguousarray(a[:maxn] if maxn else a)

def gamma_for_p(p, sampled, landmarks, queries):

    XL = sampled - landmarks
    nXL = np.linalg.norm(XL, axis=1)
    N = len(sampled)
    out = []
    for Q in queries:
        QL = Q[None, :] - landmarks
        nQL = np.linalg.norm(QL, axis=1)
        denom = nXL * nQL
        denom[denom < 1e-10] = 1e-10
        cos = np.sum(XL * QL, axis=1) / denom
        vals = np.sort(1.0 - cos)

        cdf = (N - np.searchsorted(vals, vals, side='left')) / N

        seen, uc, ug = set(), [], []
        for g, c in zip(vals[::-1], cdf[::-1]):
            if c not in seen:
                seen.add(c); uc.append(c); ug.append(g)
        uc = np.array(uc[::-1]); ug = np.array(ug[::-1])
        o = np.argsort(uc); uc, ug = uc[o], ug[o]
        if len(uc) < 4:
            out.append(float(ug[-1])); continue
        f = interp1d(uc, ug, kind='cubic', fill_value=(vals[0], vals[-1]), bounds_error=False)
        out.append(float(f(p)))
    return float(np.min(out))

def main():
    ds, p, idx_path = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    base = read_fvecs(f'{DATA}/{ds}/{ds}_base.fvecs')
    query = read_fvecs(f'{DATA}/{ds}/{ds}_query.fvecs', 1000)
    index = faiss.read_index(idx_path)
    index.make_direct_map()
    n = index.ntotal
    np.random.seed(0)
    ss = min(1000, n)
    si = np.random.choice(n, ss, replace=False)
    sampled = base[si].astype(np.float32)
    landmarks = np.vstack([index.reconstruct(int(i)) for i in si]).astype(np.float32)
    g = gamma_for_p(p, sampled, landmarks, query)

    print(f'{max(0.0, g):.4f}')

if __name__ == '__main__':
    main()
