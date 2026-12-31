import numpy as np
import faiss

def load_fvecs(file_path):
    with open(file_path, 'rb') as f:
        d = np.fromfile(f, dtype=np.int32, count=1)[0]
        f.seek(0, 2)
        count = f.tell() // (4 + d * 4)
        f.seek(0)

        vectors = np.zeros((count, d), dtype='float32')
        for i in range(count):
            f.read(4)
            vectors[i] = np.fromfile(f, dtype=np.float32, count=d)
    return vectors

xb = load_fvecs('/home/xuqian/Triangle/Tribase/src/tests/iris.fvecs')

d = xb.shape[1]
k = 3

quantizer = faiss.IndexFlatL2(d)
index = faiss.IndexIVFFlat(quantizer, d, k, faiss.METRIC_L2)

clustering = faiss.Clustering(d, k)
clustering.niter = 0


clustering.train(xb, index)

centroids = faiss.vector_float_to_array(clustering.centroids)
centroids = centroids.reshape(k, d)

print("聚类中心：")
print(centroids)