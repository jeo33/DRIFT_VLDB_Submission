import os
import argparse
import numpy as np
import struct
import faiss

def read_fvecs(filename):
    fv = np.fromfile(filename, dtype=np.float32)
    if fv.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    dim = fv.view(np.int32)[0]
    assert dim > 0
    fv = fv.reshape(-1, 1 + dim)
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

def main():
    parser = argparse.ArgumentParser(description='DRIFT Phase 1 training: IVF k-means + global residual PCA')
    parser.add_argument('--source',   default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data') + '/')
    parser.add_argument('--dataset',  default='sift')
    parser.add_argument('--nlist',    type=int, default=1000, help='number of IVF clusters')
    parser.add_argument('--pca_dims', type=int, default=64,   help='number of PCA dimensions to retain')
    parser.add_argument('--pca_dims_list', default=None,
        help='comma-separated PCA dims to emit as suffixed variants '
             '(e.g. "64,96,128"). When set, also writes DRIFT_P_pca{X}.fvecs / DRIFT_LMD_pca{X}.fvecs. '
             'The unsuffixed files are written using the first value in the list.')
    args = parser.parse_args()

    if args.pca_dims_list:
        pca_dims_list = [int(x) for x in args.pca_dims_list.split(',') if x.strip()]
        args.pca_dims = pca_dims_list[0]
    else:
        pca_dims_list = [args.pca_dims]

    path      = os.path.join(args.source, args.dataset)
    data_path = os.path.join(path, f'{args.dataset}_base.fvecs')
    if not os.path.exists(data_path):
        raise FileNotFoundError(data_path)

    print(f'Loading {args.dataset} from {data_path}')
    X = read_fvecs(data_path)
    N, D = X.shape
    print(f'  N={N}  D={D}')

    cent_path = os.path.join(path, f'{args.dataset}_centroid_{args.nlist}.fvecs')
    if os.path.exists(cent_path):
        print(f'Reusing existing centroids: {cent_path}')
        centroids = read_fvecs(cent_path).astype(np.float32)
        if centroids.shape != (args.nlist, D):
            raise ValueError(
                f'centroid file shape {centroids.shape} != ({args.nlist}, {D}) '
                f'— delete the file if you want to rerun k-means at this nlist')
    else:
        print(f'Running k-means  nlist={args.nlist}')
        kmeans = faiss.Kmeans(D, args.nlist, niter=20, verbose=True, gpu=False)
        kmeans.train(X)
        centroids = kmeans.centroids.astype(np.float32)
        to_fvecs(cent_path, centroids)

    cn = (centroids * centroids).sum(1)
    assign = np.empty(N, dtype=np.int64)
    _B = 200000
    for _s in range(0, N, _B):
        _dd = cn[None, :] - 2.0 * (X[_s:_s+_B] @ centroids.T)
        assign[_s:_s+_B] = _dd.argmin(1)

    np.save(os.path.join(path, f'{args.dataset}_assign.npy'), assign.astype(np.int64))

    print('Computing global residual covariance matrix')
    residuals = X - centroids[assign]

    C_mat = (residuals.T @ residuals) / N

    print(f'Eigen-decomposing covariance  ({D}x{D})')
    lmd, W = np.linalg.eigh(C_mat)
    desc = np.argsort(lmd)[::-1]
    lmd  = lmd[desc].astype(np.float32)
    W    = W[:, desc].astype(np.float32)

    print(f'Emitting variants for pca_dims = {pca_dims_list}')
    for i, pcd in enumerate(pca_dims_list):
        if pcd > D:
            print(f'  [skip] pca_dims={pcd} > D={D}')
            continue
        P_mat       = W[:, :pcd]
        eigenvalues = lmd[:pcd]

        s1 = float(eigenvalues.sum())
        s2 = float((eigenvalues ** 2).sum())
        global_peff = (s1 * s1) / s2 if s2 > 0 else float(pcd)
        print(f'  pca_dims={pcd}: P_eff={global_peff:.3f}')

        to_fvecs(os.path.join(path, f'DRIFT_P_pca{pcd}.fvecs'),   P_mat.T)
        to_fvecs(os.path.join(path, f'DRIFT_LMD_pca{pcd}.fvecs'), eigenvalues[np.newaxis, :])

        if i == 0:
            to_fvecs(os.path.join(path, 'DRIFT_P.fvecs'),   P_mat.T)
            to_fvecs(os.path.join(path, 'DRIFT_LMD.fvecs'), eigenvalues[np.newaxis, :])

    to_fvecs(os.path.join(path, 'DRIFT_P_full.fvecs'),   W)
    to_fvecs(os.path.join(path, 'DRIFT_LMD_full.fvecs'), lmd[np.newaxis, :])

    print('Phase 1 training complete.')

if __name__ == '__main__':
    main()
