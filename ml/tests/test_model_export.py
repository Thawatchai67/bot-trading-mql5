import numpy as np
import onnx
import pytest

from srea_ml.dataset import build_dataset
from srea_ml.features import N_FEATURES
from srea_ml.model import candidates, onnx_predict_proba, to_onnx_bytes


@pytest.mark.parametrize("name", ["logistic_regression", "gradient_boosting"])
def test_onnx_matches_sklearn(bars, name):
    ds = build_dataset(bars, horizon=16)
    model = candidates()[name].fit(ds.X, ds.y)
    data = to_onnx_bytes(model)
    p_onnx = onnx_predict_proba(data, ds.X[:300])
    p_sk = model.predict_proba(ds.X[:300])[:, 1]
    assert np.max(np.abs(p_onnx - p_sk)) < 1e-4


def test_onnx_has_single_float_probability_output(bars):
    ds = build_dataset(bars, horizon=16)
    model = candidates()["logistic_regression"].fit(ds.X, ds.y)
    m = onnx.load_from_string(to_onnx_bytes(model))
    assert [i.name for i in m.graph.input] == ["input"]
    assert m.graph.input[0].type.tensor_type.shape.dim[1].dim_value == N_FEATURES
    assert [o.name for o in m.graph.output] == ["probabilities"]
    assert m.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
