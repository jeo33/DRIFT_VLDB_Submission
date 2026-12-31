
import numpy as np
import pytest


DIM = 64
N_VECTORS = 500
N_QUERIES = 20
N_CLUSTERS = 5




@pytest.fixture(scope="session")
def base_data() -> np.ndarray:

    rng = np.random.default_rng(42)
    return rng.standard_normal((N_VECTORS, DIM)).astype(np.float32)

@pytest.fixture(scope="session")
def query_data() -> np.ndarray:

    rng = np.random.default_rng(99)
    return rng.standard_normal((N_QUERIES, DIM)).astype(np.float32)

@pytest.fixture(scope="session")
def clusters(base_data: np.ndarray):

    cluster_ids = (np.arange(N_VECTORS) % N_CLUSTERS).astype(np.uint32)
    centroids = np.stack(
        [base_data[cluster_ids == c].mean(axis=0) for c in range(N_CLUSTERS)]
    ).astype(np.float32)
    return centroids, cluster_ids





def brute_force_knn(data: np.ndarray, queries: np.ndarray, k: int):

    diffs = queries[:, np.newaxis, :] - data[np.newaxis, :, :]
    sq_dists = np.einsum("ijk,ijk->ij", diffs, diffs)
    ids = np.argsort(sq_dists, axis=1)[:, :k]
    dists = np.take_along_axis(sq_dists, ids, axis=1)
    return ids, dists


def recall_at_k(approx_ids: np.ndarray, exact_ids: np.ndarray, k: int) -> float:

    nq = approx_ids.shape[0]
    hits = sum(len(set(approx_ids[i, :k]) & set(exact_ids[i, :k])) for i in range(nq))
    return hits / (nq * k)
