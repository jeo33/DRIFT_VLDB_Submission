import time
from typing import List

import numpy as np


class Timer:
    def __enter__(self):
        self.start_time = time.time()
        self.end_time = self.start_time
        self.elapsed_time = 0
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        self.elapsed_time = self.end_time - self.start_time


def format_dict(d: dict) -> str:
    return '_'.join(f'{key}-{value}' for key, value in d.items())


def cos_normalize(x: np.ndarray, min_value: float, max_value: float) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    zero_mask = (norm == 0)
    norm[zero_mask] = 1
    normalized_x = x / norm
    normalized_x[zero_mask.squeeze()] = np.max(normalized_x[~zero_mask.squeeze()])
    
    return normalized_x


def read_hdf5_dataset(filepath, keys: List[str]):
    import h5py
    with h5py.File(filepath, "r") as f:
        ret = []
        for k in keys:
            ret.append(f[k][:])
    return ret











def _read_xvecs(path: str, dtype):
    a = np.fromfile(path, dtype=dtype)
    d = int(a.view(np.int32)[0])
    return a.reshape(-1, d + 1)[:, 1:].copy()
def read_fvecs(path: str) -> np.ndarray:
    return _read_xvecs(path, np.float32)

def read_ivecs(path: str) -> np.ndarray:
    return _read_xvecs(path, np.int32)


def read_prims_dataset(dir_path: str):

    import os
    base = read_fvecs(os.path.join(dir_path, "base.fvecs"))
    query = read_fvecs(os.path.join(dir_path, "query.fvecs"))
    gt = read_ivecs(os.path.join(dir_path, "groundtruth.ivecs"))
    empty = np.zeros((0,), dtype=np.float32)
    return base, query, empty, gt, empty, empty


def write_hdf5_dataset(output_path, data_dict: dict):
    import h5py
    with h5py.File(output_path, "w") as f:
        for k, v in data_dict.items():
            f.create_dataset(k, data=v, compression="lzf")


def write_build_time(index_path: str, seconds: int):
    with open(f"{index_path}.build.seconds.txt", "w") as f:
        f.write(f"{seconds}")
