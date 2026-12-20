"""Model candidates, ONNX export and ONNX inference helpers."""

from __future__ import annotations

import numpy as np
import onnx
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from .features import N_FEATURES

TARGET_OPSET = {"": 15, "ai.onnx.ml": 3}


def candidates(random_state=42):
    return {
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000)),
        ]),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05,
            subsample=0.8, random_state=random_state,
        ),
    }


def _classifier(model):
    return model.steps[-1][1] if isinstance(model, Pipeline) else model


def to_onnx_bytes(model):
    """Convert to ONNX with a single float output 'probabilities' [N, 2].

    The int64 'label' output is removed so MQL5 only has to read one
    float matrix (matrixf with ONNX_NO_CONVERSION).
    """
    onx = convert_sklearn(
        model,
        initial_types=[("input", FloatTensorType([None, N_FEATURES]))],
        options={id(_classifier(model)): {"zipmap": False}},
        target_opset=TARGET_OPSET,
    )
    keep = [o for o in onx.graph.output if o.name == "probabilities"]
    if len(keep) != 1:
        raise RuntimeError("converted model has no 'probabilities' output")
    del onx.graph.output[:]
    onx.graph.output.extend(keep)
    onnx.checker.check_model(onx)
    return onx.SerializeToString()


def onnx_predict_proba(model_bytes, X):
    import onnxruntime as ort

    sess = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input": np.asarray(X, dtype=np.float32)})
    if len(out) != 1:
        raise RuntimeError(f"expected 1 output, got {len(out)}")
    return out[0][:, 1]
