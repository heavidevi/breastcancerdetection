"""
Builds a tiny ONNX model that mimics the interface of an image classifier
(input [N,224,224,3] float32 -> sigmoid probability [N,1]).
It scores brighter images as more 'malignant'. It exists ONLY so the Stage 1.5 route,
preprocessing and error handling can be tested without the real EfficientNet.
"""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build(path, h=224, w=224):
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", h, w, 3])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, ["N", 1])
    axes = numpy_helper.from_array(np.array([1, 2], dtype=np.int64), "axes")
    W = numpy_helper.from_array(np.full((3, 1), 0.01, dtype=np.float32), "W")
    B = numpy_helper.from_array(np.array([-1.5], dtype=np.float32), "B")
    nodes = [
        helper.make_node("ReduceMean", ["input", "axes"], ["m"], keepdims=0),
        helper.make_node("MatMul", ["m", "W"], ["z"]),
        helper.make_node("Add", ["z", "B"], ["z2"]),
        helper.make_node("Sigmoid", ["z2"], ["output"]),
    ]
    graph = helper.make_graph(nodes, "dummy_classifier", [X], [Y], [axes, W, B])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
