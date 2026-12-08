"""Lightweight tests for feature preprocessing and model tensor contracts."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from numerical_feature_fusion.data import expand_numerical_features
from numerical_feature_fusion.model import build_model


def test_expand_numerical_features_shape():
    values = np.zeros((5, 12), dtype=np.float32)
    expanded = expand_numerical_features(values, grid_size=16)
    assert expanded.shape == (5, 16, 16, 12)


def test_model_output_shape():
    model = build_model(base_filters=4)
    assert model.output_shape == (None, 256, 256, 1)
    assert model.input_shape[0] == (None, 256, 256, 3)
    assert model.input_shape[1] == (None, 16, 16, 12)
