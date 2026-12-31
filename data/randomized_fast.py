import os
import numpy as np
import struct

source = os.path.join(os.path.dirname(os.path.abspath(__file__)), '')
datasets = os.environ.get('DATASETS', 'sift').split(',')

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

def Orthogonal(D):
    G = np.random.randn(D, D).astype('float32')
    Q, _ = np.linalg.qr(G)
    return Q

if __name__ == "__main__":

    for dataset in datasets:
        np.random.seed(0)

        path = os.path.join(source, dataset)
        data_path = os.path.join(path, f'{dataset}_base.fvecs')

        if not os.path.exists(data_path):
            print(f'{dataset} does not exist.')
            continue

        print(f"Reading {dataset} from {data_path}.")
        X = read_fvecs(data_path)
        D = X.shape[1]

        print(f"Randomizing {dataset} of dimensionality {D}.")
        P = Orthogonal(D)
        XP = np.dot(X, P)

        projection_path = os.path.join(path, 'O.fvecs')
        transformed_path = os.path.join(path, f'O{dataset}_base.fvecs')

        to_fvecs(projection_path, P)
        to_fvecs(transformed_path, XP)
