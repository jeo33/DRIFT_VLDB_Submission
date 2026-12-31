import hnswlib
import numpy as np



dim = 16
num_elements = 1_000
max_num_elements = 2 * num_elements


labels1 = np.arange(0, num_elements)
data1 = np.float32(np.random.random((num_elements, dim)))
labels2 = np.arange(num_elements, 2 * num_elements)
data2 = np.float32(np.random.random((num_elements, dim)))
labels3 = np.arange(2 * num_elements, 3 * num_elements)
data3 = np.float32(np.random.random((num_elements, dim)))

hnsw_index = hnswlib.Index(space='l2', dim=dim)


hnsw_index.init_index(max_elements=max_num_elements, ef_construction=200, M=16, allow_replace_deleted=True)


hnsw_index.set_ef(10)


hnsw_index.set_num_threads(4)

hnsw_index.add_items(data1, labels1)
hnsw_index.add_items(data2, labels2)

for label in labels2:
    hnsw_index.mark_deleted(label)



hnsw_index.add_items(data3, labels3, replace_deleted=True)
