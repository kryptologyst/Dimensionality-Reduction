import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import DimReduction
from src.data import load_data


class TestDimReduction:
    def test_fit_transform(self):
        X, y, fn = load_data("wine")
        dr = DimReduction(n_components=2)
        X_red = dr.fit_transform(X)
        assert X_red.shape == (len(X), 2)

    def test_explained_variance(self):
        X, y, fn = load_data("wine")
        dr = DimReduction(n_components=3)
        dr.fit_transform(X)
        ev = dr.get_explained_variance()
        assert len(ev) == 3
        assert 0 < sum(ev) <= 1
