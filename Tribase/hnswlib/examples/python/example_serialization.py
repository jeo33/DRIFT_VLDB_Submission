import os

import hnswlib
import numpy as np



dim = 16
num_elements = 10000


data = np.float32(np.random.random((num_elements, dim)))

data1 = data[:num_elements // 2]
data2 = data[num_elements // 2:]


p = hnswlib.Index(space='l2', dim=dim)

p.init_index(max_elements=num_elements//2, ef_construction=100, M=16)



p.set_ef(10)


p.set_num_threads(4)
print("Adding first batch of %d elements" % (len(data1)))
p.add_items(data1)


labels, distances = p.knn_query(data1, k=1)
print("Recall for the first batch:", np.mean(labels.reshape(-1) == np.arange(len(data1))), "\n")


index_path='first_half.bin'
print("Saving index to '%s'" % index_path)
p.save_index("first_half.bin")
del p


p = hnswlib.Index(space='l2', dim=dim)
print("\nLoading index from 'first_half.bin'\n")


p.load_index("first_half.bin", max_elements = num_elements)
print("Adding the second batch of %d elements" % (len(data2)))
p.add_items(data2)


labels, distances = p.knn_query(data, k=1)
print("Recall for two batches:", np.mean(labels.reshape(-1) == np.arange(len(data))), "\n")

os.remove("first_half.bin")
