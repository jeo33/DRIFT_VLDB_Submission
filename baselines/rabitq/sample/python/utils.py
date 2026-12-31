from time import time

import faiss
import numpy as np



def read_ivecs(filename: str) -> np.ndarray:
    print(f"Reading File - {filename}")
    a = np.fromfile(filename, dtype="int32")
    d = a[0]
    print(f"\t{filename} read, dim={d}")
    return a.reshape(-1, d + 1)[:, 1:]


def read_fvecs(filename: str) -> np.ndarray:
    return read_ivecs(filename).view("float32")




def compute_recall(ids: np.ndarray, gt: np.ndarray, topk: int) -> float:
    nq = ids.shape[0]
    total_correct = 0
    for i in range(nq):
        gt_set = set(gt[i, :topk].tolist())
        for j in range(topk):
            if ids[i, j] in gt_set:
                total_correct += 1
    return total_correct / (nq * topk)




def cluster_data(
    X: np.ndarray,
    K: int,
    metric_str: str = "l2",
    num_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if num_threads > 0:
        faiss.omp_set_num_threads(num_threads)

    dim = X.shape[1]

    if metric_str == "ip":
        metric = faiss.METRIC_INNER_PRODUCT
        print("Clustering metric: InnerProduct")
    else:
        metric = faiss.METRIC_L2
        print("Clustering metric: L2")

    index = faiss.index_factory(dim, f"IVF{K},Flat", metric)
    index.verbose = True

    t0 = time()
    index.train(X)
    print(f"IVF training time: {time() - t0:.2f}s")

    centroids = index.quantizer.reconstruct_n(0, index.nlist)
    _, cluster_ids_2d = index.quantizer.search(X, 1)
    cluster_ids = cluster_ids_2d.flatten().astype(np.uint32)

    return centroids, cluster_ids
