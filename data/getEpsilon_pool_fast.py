#!/usr/bin/env python3

import os, struct, sys, copy, glob
import numpy as np
from tqdm import tqdm
import faiss

N_s = 100000

significances = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09,
                 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTIVA_DATA = os.path.join(ROOT, 'data')
DADE_DATA  = os.path.normpath(os.path.join(ROOT, '..', 'DADE', 'data'))
DEFAULT_DATASETS = ['sift']

def read_fvecs(filename):
    fv = np.fromfile(filename, dtype=np.float32)
    if fv.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    dim = fv.view(np.int32)[0]
    assert dim > 0
    fv = fv.reshape(-1, 1 + dim)
    if not np.all(fv.view(np.int32)[:, 0] == dim):
        raise IOError("Non-uniform vector sizes in " + filename)
    return fv[:, 1:].copy()

def to_fvecs(filename, data):

    import numpy as _np
    a = _np.ascontiguousarray(_np.asarray(data, dtype=_np.float32))
    if a.ndim == 1:
        a = a.reshape(1, -1)
    n, d = a.shape
    out = _np.empty((n, d + 1), dtype=_np.float32)
    out[:, 1:] = a
    out.view(_np.int32)[:, 0] = d
    out.tofile(filename)

def find_centroid_file(rtiva_path, dataset):

    nlist_env = os.environ.get('NLIST')
    if nlist_env:
        cand = os.path.join(rtiva_path, f'{dataset}_centroid_{nlist_env}.fvecs')
        if os.path.exists(cand):
            return cand
        print(f'[warn] $NLIST={nlist_env} but {cand} missing — globbing instead')
    matches = sorted(glob.glob(os.path.join(rtiva_path, f'{dataset}_centroid_*.fvecs')))
    return matches[0] if matches else None

def main(datasets, intra_cluster=False):
    for dataset in datasets:
        np.random.seed(0)

        rtiva_path  = os.path.join(RTIVA_DATA, dataset)

        base_path = None
        for cand in (os.path.join(rtiva_path, f'{dataset}_base.fvecs'),
                     os.path.join(DADE_DATA,  dataset, f'{dataset}_base.fvecs')):
            if os.path.exists(cand):
                base_path = cand; break
        P_path        = os.path.join(rtiva_path, 'RTIVA_P_full.fvecs')
        LMD_path      = os.path.join(rtiva_path, 'RTIVA_LMD_full.fvecs')
        centroid_path = find_centroid_file(rtiva_path, dataset)
        out_dir       = os.path.join(rtiva_path,
                                     'RTIVA_E_intra' if intra_cluster else 'RTIVA_E')
        os.makedirs(out_dir, exist_ok=True)

        for p in (base_path, P_path, LMD_path, centroid_path):
            if p is None or not os.path.exists(p):
                print(f'[skip {dataset}] missing input: base={base_path} '
                      f'P={P_path} LMD={LMD_path} centroid={centroid_path}')
                break
        else:
            print(f"Reading {dataset} from {base_path}")
            X   = read_fvecs(base_path)
            P   = read_fvecs(P_path)
            LMD = read_fvecs(LMD_path)
            C   = read_fvecs(centroid_path)
            N, D = X.shape
            K = C.shape[0]

            _asgf = os.path.join(rtiva_path, f'{dataset}_assign.npy')
            if os.path.exists(_asgf):
                print(f"Reusing shared assignment {_asgf}")
                assign = np.load(_asgf).ravel()
            else:
                print(f"Assigning {N} base vectors to {K} centroids (faiss flat L2)")
                idx = faiss.IndexFlatL2(D)
                idx.add(np.ascontiguousarray(C, dtype=np.float32))
                _, assign = idx.search(np.ascontiguousarray(X, dtype=np.float32), 1)
                assign = assign.ravel()
            R = X - C[assign]

            print(f"Projecting residuals onto pool basis & compute CDF of eigenvalues.")
            RP = np.dot(R, P)
            CDF_LMD = np.cumsum(LMD)

            if intra_cluster:

                print(f"Sampling {N_s} intra-cluster pairs (cluster-conditional)")
                sorted_idx     = np.argsort(assign, kind='stable')
                sa             = assign[sorted_idx]
                cluster_starts = np.searchsorted(sa, np.arange(K))
                cluster_ends   = np.searchsorted(sa, np.arange(K), side='right')
                cluster_sizes  = cluster_ends - cluster_starts
                valid_mask     = cluster_sizes >= 2
                n_singleton    = int((~valid_mask).sum())
                if n_singleton:
                    print(f"  skipping {n_singleton}/{K} clusters with <2 members")
                valid_c   = np.where(valid_mask)[0]
                valid_sz  = cluster_sizes[valid_mask].astype(np.float64)
                weights   = valid_sz / valid_sz.sum()
                chosen    = np.random.choice(valid_c, size=N_s, p=weights)
                cs        = cluster_starts[chosen]
                cz        = cluster_sizes[chosen]
                off0 = (np.random.rand(N_s) * cz).astype(np.int64)
                off1 = (np.random.rand(N_s) * (cz - 1)).astype(np.int64)
                off1 = off1 + (off1 >= off0).astype(np.int64)
                pairs = np.vstack([sorted_idx[cs + off0],
                                   sorted_idx[cs + off1]])
            else:
                print(f"Uniformly sample {N_s} int pairs with range from 0 to {N-1}")
                pairs = np.random.randint(0, N, (2, N_s))
            RP0 = RP[pairs[0]]
            RP1 = RP[pairs[1]]

            print(f"compute dis and dis' about d, d from 1 to {D}")
            DP_SQR = np.zeros((N_s, D), dtype=np.float32)
            sumP = np.zeros((N_s,), dtype=np.float32)
            for d in tqdm(range(D)):
                sumP += (RP0[:, d] - RP1[:, d]) ** 2
                DP_SQR[:, d] = sumP * CDF_LMD[D-1] / CDF_LMD[d]

            DT_SQR = DP_SQR[:, D-1]
            for sig in significances:
                print(f"compute epsilons (sig={sig:.2f})")
                DP_SQR_DIF = np.sort(DP_SQR / DT_SQR[:, np.newaxis] - 1, axis=0)[::-1]
                EP = DP_SQR_DIF[int(N_s * sig), :][np.newaxis, :]
                eps_path = os.path.join(out_dir, "{:.2f}".format(sig) + '.fvecs')
                to_fvecs(eps_path, EP)

if __name__ == "__main__":
    args = sys.argv[1:]
    intra_cluster = '--intra-cluster' in args
    if intra_cluster:
        args.remove('--intra-cluster')
    ds = args if args else DEFAULT_DATASETS
    main(ds, intra_cluster=intra_cluster)
