
import numpy as np
import faiss
import struct
import os

source = os.path.join(os.path.dirname(os.path.abspath(__file__)), '')
datasets = os.environ.get('DATASETS', 'sift').split(',')

K = int(os.environ.get('NLIST', 1000))

def read_fvecs(filename, c_contiguous=True):
    fv = np.fromfile(filename, dtype=np.float32)
    if fv.size == 0:
        return np.zeros((0, 0))
    dim = fv.view(np.int32)[0]
    assert dim > 0
    fv = fv.reshape(-1, 1 + dim)
    if not all(fv.view(np.int32)[:, 0] == dim):
        raise IOError("Non-uniform vector sizes in " + filename)
    fv = fv[:, 1:]
    if c_contiguous:
        fv = fv.copy()
    return fv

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

if __name__ == '__main__':

    for dataset in datasets:
        print(f"Clustering - {dataset}")

        path = os.path.join(source, dataset)
        data_path = os.path.join(path, f'{dataset}_base.fvecs')
        centroids_path = os.path.join(path, f'{dataset}_centroid_{K}.fvecs')
        randomzized_cluster_path = os.path.join(path, f"O{dataset}_centroid_{K}.fvecs")
        transformation_O_path = os.path.join(path, 'O.fvecs')
        pca_cluster_path = os.path.join(path, f"P{dataset}_centroid_{K}.fvecs")
        transformation_P_path = os.path.join(path, 'P.fvecs')

        if not os.path.exists(data_path):
            print(f'{dataset} does not exist.')
            continue

        X = read_fvecs(data_path)
        O = read_fvecs(transformation_O_path)
        P = read_fvecs(transformation_P_path)

        D = X.shape[1]

        if os.path.exists(centroids_path):
            print(f"Reusing existing centroids: {centroids_path}")
            centroids = read_fvecs(centroids_path).astype(np.float32)
            if centroids.shape != (K, D):
                raise ValueError(
                    f"centroid file shape {centroids.shape} != ({K}, {D}) — "
                    f"delete it to rerun k-means at this nlist")
        else:
            print(f"Running k-means  nlist={K}")
            index = faiss.index_factory(D, f"IVF{K},Flat")
            index.verbose = True
            index.train(X)
            centroids = index.quantizer.reconstruct_n(0, index.nlist)
            to_fvecs(centroids_path, centroids)

        centroids_O = np.dot(centroids, O)
        to_fvecs(randomzized_cluster_path, centroids_O)

        centroids_P = np.dot(centroids, P)
        to_fvecs(pca_cluster_path, centroids_P)
