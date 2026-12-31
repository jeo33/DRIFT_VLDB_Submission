import hnswlib
import numpy as np
import pickle



dim = 128
num_elements = 10000


data = np.float32(np.random.random((num_elements, dim)))
ids = np.arange(num_elements)


p = hnswlib.Index(space='l2', dim=dim)
p.init_index(max_elements=num_elements, ef_construction=200, M=16)

p.add_items(data, ids)

p.set_ef(50)
labels, distances = p.knn_query(data, k=1)


p_copy = pickle.loads(pickle.dumps(p))
print(f"Parameters passed to constructor:  space={p_copy.space}, dim={p_copy.dim}")
print(f"Index construction: M={p_copy.M}, ef_construction={p_copy.ef_construction}")
print(f"Index size is {p_copy.element_count} and index capacity is {p_copy.max_elements}")
print(f"Search speed/quality trade-off parameter: ef={p_copy.ef}")
