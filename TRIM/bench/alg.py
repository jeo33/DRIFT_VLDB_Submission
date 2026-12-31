from typing import Any, Dict

import numpy


class BaseANN(object):

    def fit(self, X: numpy.array) -> None:
        pass

    def ann_query(self, q: numpy.array, n: int) -> numpy.array:

        return []
    
    def range_query(self, q: numpy.array, r: float) -> numpy.array:

        return []
    def get_additional(self) -> Dict[str, Any]:

        return {}
    
    def get_M():
        pass
    
    def get_pruning_ratio():
        pass

    def get_actual_distance_computation():
        pass

    def get_total_distance_computation():
        pass
    
    def set_query_arguments(self, **kwargs):
        pass

    def set_data(self, base_data):
        pass

    def save_index(self, index_path: str) -> None:
        pass

    def load_index(self, index_path: str) -> None:
        pass

    def __str__(self) -> str:
        return self.name
