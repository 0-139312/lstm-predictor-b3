import numpy as np
import joblib

class MinMaxScalerNP:
    def __init__(self):
        self.min_ = None
        self.max_ = None

    def fit(self, data: np.ndarray):
        self.min_ = np.min(data, axis=0)
        self.max_ = np.max(data, axis=0)

    def transform(self, data: np.ndarray):
        return (data - self.min_) / (self.max_ - self.min_ + 1e-8)

    def inverse_transform(self, data: np.ndarray):
        return data * (self.max_ - self.min_ + 1e-8) + self.min_

    def fit_transform(self, data: np.ndarray):
        self.fit(data)
        return self.transform(data)

    def save(self, path: str):
        joblib.dump(self, path)

    @staticmethod
    def load(path: str):
        return joblib.load(path)
