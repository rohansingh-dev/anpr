"""Two plate readers as one model: only what both see counts as sure.   python training/join_ocr.py A.onnx B.onnx OUT.onnx [--limit 0.75]

The probabilities are multiplied (geometric mean). `--limit` is the certainty the weakest character needs: exactly that much
comes out as 0.65, the server's min_char_prob, so that no setting changes.
"""
import argparse
import math

import numpy as np
import onnx
from onnx import TensorProto as T, compose, helper as h, numpy_helper as nh

AT = 0.65


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"), ap.add_argument("b"), ap.add_argument("out")
    ap.add_argument("--limit", type=float, default=0.75)
    o = ap.parse_args()
    a, b = onnx.load(o.a), onnx.load(o.b)
    meta = {p.key: p.value for p in a.metadata_props}
    x, y = a.graph.input[0], a.graph.output[0]
    assert x.name == b.graph.input[0].name and y.name == b.graph.output[0].name and a.opset_import[0].version == b.opset_import[0].version
    pa, pb = compose.add_prefix(a, "a_").graph, compose.add_prefix(b, "b_").graph
    more = math.log(o.limit / (1 - o.limit)) - math.log(AT / (1 - AT))  # taken off the best character's lead
    nodes = [h.make_node("Identity", [x.name], [g.input[0].name]) for g in (pa, pb)] + [*pa.node, *pb.node] + [
        h.make_node("Mul", [pa.output[0].name, pb.output[0].name], ["mul"]), h.make_node("Max", ["mul", "tiny"], ["safe"]),
        h.make_node("Log", ["safe"], ["log2"]), h.make_node("Mul", ["log2", "half"], ["z"]),
        h.make_node("ReduceMax", ["z"], ["top"], axes=[-1], keepdims=1), h.make_node("Less", ["z", "top"], ["below"]),
        h.make_node("Add", ["z", "more"], ["raised"]), h.make_node("Sub", ["top", "gap"], ["cap"]), h.make_node("Min", ["raised", "cap"], ["low"]),
        h.make_node("Where", ["below", "low", "z"], ["lz"]), h.make_node("Softmax", ["lz"], [y.name], axis=-1)]
    const = lambda n, v: nh.from_array(np.array(v, np.float32), n)
    g = h.make_graph(nodes, "plate_reader", [h.make_tensor_value_info(x.name, T.FLOAT, ["n", 3, 96, 192])], [h.make_tensor_value_info(y.name, T.FLOAT, ["n", 14, 37])],
                     [*pa.initializer, *pb.initializer, const("tiny", 1e-12), const("half", .5), const("more", more), const("gap", .01)])
    m = h.make_model(g, opset_imports=a.opset_import, ir_version=a.ir_version)
    for k, v in {**meta, "readers": "2, geometric mean", "limit": str(o.limit)}.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.checker.check_model(m)
    onnx.save(m, o.out)
    print("wrote", o.out)


if __name__ == "__main__":
    main()
