import hnswlib
import numpy as np



dim = 16
num_elements = 10000


data = np.float32(np.random.random((num_elements, dim)))

hnsw_index = hnswlib.Index(space='l2', dim=dim)

hnsw_index.init_index(max_elements=num_elements, ef_construction=100, M=16)



hnsw_index.set_ef(10)


hnsw_index.set_num_threads(4)
print("Adding %d elements" % (len(data)))

hnsw_index.add_items(data, ids=np.arange(num_elements))
print("Querying only even elements")

filter_function = lambda idx: idx%2 == 0

labels, distances = hnsw_index.knn_query(data, k=1, num_threads=1, filter=filter_function)
