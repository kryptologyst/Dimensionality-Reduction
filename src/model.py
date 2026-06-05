import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from loguru import logger


class DimReduction:
    def __init__(self, n_components: int = 2, method: str = "pca"):
        self.n_components = n_components
        self.method = method
        self.scaler = StandardScaler()
        self.model = PCA(n_components=n_components)
        self.explained_variance_: np.ndarray = None

    def fit_transform(self, X):
        X_scaled = self.scaler.fit_transform(X)
        X_reduced = self.model.fit_transform(X_scaled)
        self.explained_variance_ = self.model.explained_variance_ratio_
        total = self.explained_variance_.sum()
        logger.info(f"PCA: {X.shape[1]} → {self.n_components} dims, explained={total:.2%}")
        return X_reduced

    def get_explained_variance(self):
        return self.explained_variance_.tolist()
