import os
import unittest

import numpy as np

import hnswlib


class RandomSelfTestCase(unittest.TestCase):
    def testRandomSelf(self):

        dim = 16
        num_elements = 10000

        data = np.float32(np.random.random((num_elements, dim)))

        hnsw_index = hnswlib.Index(space='l2', dim=dim)
        bf_index = hnswlib.BFIndex(space='l2', dim=dim)


        hnsw_index.init_index(max_elements=num_elements, ef_construction=100, M=16)
        bf_index.init_index(max_elements=num_elements)

        hnsw_index.set_ef(10)

        hnsw_index.set_num_threads(4)

        print("Adding %d elements" % (len(data)))
        hnsw_index.add_items(data)
        bf_index.add_items(data)

        labels, distances = hnsw_index.knn_query(data, k=1)
        self.assertAlmostEqual(np.mean(labels.reshape(-1) == np.arange(len(data))), 1.0, 3)

        print("Querying only even elements")
        filter_function = lambda id: id%2 == 0
        labels, distances = hnsw_index.knn_query(data, k=1, num_threads=1, filter=filter_function)
        self.assertAlmostEqual(np.mean(labels.reshape(-1) == np.arange(len(data))), .5, 3)
        self.assertTrue(np.max(np.mod(labels, 2)) == 0)

        labels, distances = bf_index.knn_query(data, k=1, filter=filter_function)
        self.assertEqual(np.mean(labels.reshape(-1) == np.arange(len(data))), .5)
