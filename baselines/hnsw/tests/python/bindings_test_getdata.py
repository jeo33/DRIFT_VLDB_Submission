import unittest

import numpy as np

import hnswlib


class RandomSelfTestCase(unittest.TestCase):
    def testGettingItems(self):
        print("\n**** Getting the data by label test ****\n")

        dim = 16
        num_elements = 10000

        data = np.float32(np.random.random((num_elements, dim)))
        labels = np.arange(0, num_elements)

        p = hnswlib.Index(space='l2', dim=dim)


        p.init_index(max_elements=num_elements, ef_construction=100, M=16)

        p.set_ef(100)

        p.set_num_threads(4)

        self.assertRaises(Exception, lambda: p.get_items(labels))

        print("Adding all elements (%d)" % (len(data)))
        p.add_items(data, labels)

        self.assertRaises(ValueError, lambda: p.get_items(labels[0]))

        returned_items_np = p.get_items(labels)
        self.assertTrue((data == returned_items_np).all())

        self.assertTrue(isinstance(returned_items_np, np.ndarray))
        returned_items_list = p.get_items(labels, return_type="list")
        self.assertTrue(isinstance(returned_items_list, list))
        self.assertTrue(isinstance(returned_items_list[0], list))
