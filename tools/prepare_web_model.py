"""Adapts the paddle2onnx output of PP-DocLayout-S for ONNX Runtime Web.

1. Cuts the graph before NonMaxSuppression and exposes the decoded boxes and per-class scores as
   outputs "boxes" [1, A, 4] and "scores" [1, C, A]. The post-NMS gather chain mixes int64 tensors
   on CPU with float tensors on GPU, and the WebGPU EP returns all-zero scores from it.
   NMS and top-k selection are done in JavaScript instead (src/nms.ts).
2. Rewrites MatMul([N, 8], [8]) (the GFL distribution integral) as MatMul([N, 8], [8, 1]) + Reshape.
   The WebGPU MatMul kernel rejects a 1-D second operand with "shared dimension does not match".
3. Changes the "image" input from NCHW [1, 3, H, W] to NHWC [1, H, W, 3] followed by a Transpose to NCHW.
   The WebGPU EP runs Conv in NHWC and inserts an NCHW->NHWC Transpose before the first Conv; the
   layout optimizer cancels it against this Transpose, so the full-resolution input is never transposed.

The script prints the NMS parameters found in the graph; src/nms.ts must use the same values.

Usage: python prepare_web_model.py <in.onnx> <out.onnx>
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1:3]
model = onnx.load(src)
graph = model.graph

initializers = {i.name: i for i in graph.initializer}
constants = {n.output[0]: n for n in graph.node if n.op_type == "Constant"}


def const_value(name):
    if name in initializers:
        return numpy_helper.to_array(initializers[name])
    if name in constants:
        return numpy_helper.to_array(constants[name].attribute[0].t)
    return None


nms_nodes = [n for n in graph.node if n.op_type == "NonMaxSuppression"]
if len(nms_nodes) != 1:
    sys.exit(f"Expected exactly one NonMaxSuppression node, found {len(nms_nodes)}")
nms = nms_nodes[0]
boxes_name, scores_name = nms.input[0], nms.input[1]
print(
    "NMS parameters:",
    f"max_output_boxes_per_class={const_value(nms.input[2]).tolist()}",
    f"iou_threshold={const_value(nms.input[3]).tolist()}",
    f"score_threshold={const_value(nms.input[4]).tolist()}",
)

# Keep only the nodes the two new outputs depend on.
producer = {o: n for n in graph.node for o in n.output}
needed, stack = set(), [boxes_name, scores_name]
while stack:
    name = stack.pop()
    node = producer.get(name)
    if node is None or id(node) in needed:
        continue
    needed.add(id(node))
    stack.extend(i for i in node.input if i)
kept = [n for n in graph.node if id(n) in needed]

shape_name = "web.reshape_to_1d"
column_names = {}
new_nodes = []
rewritten = 0
for node in kept:
    b = const_value(node.input[1]) if node.op_type == "MatMul" else None
    if b is None or b.ndim != 1:
        new_nodes.append(node)
        continue
    if node.input[1] not in column_names:
        column_names[node.input[1]] = f"{node.input[1]}.as_column"
        graph.initializer.append(numpy_helper.from_array(b.reshape(-1, 1), column_names[node.input[1]]))
    matmul_out = f"{node.output[0]}.as_column"
    new_nodes.append(helper.make_node("MatMul", [node.input[0], column_names[node.input[1]]], [matmul_out], name=node.name))
    new_nodes.append(helper.make_node("Reshape", [matmul_out, shape_name], [node.output[0]], name=f"{node.name}.reshape"))
    rewritten += 1
if not rewritten:
    sys.exit("No MatMul with a 1-D constant second input was found; the model layout differs from what this script expects")
graph.initializer.append(numpy_helper.from_array(np.array([-1], dtype=np.int64), shape_name))

new_nodes.append(helper.make_node("Identity", [boxes_name], ["boxes"], name="web.boxes"))
new_nodes.append(helper.make_node("Identity", [scores_name], ["scores"], name="web.scores"))
image_inputs = [i for i in graph.input if i.name == "image"]
if len(image_inputs) != 1:
    sys.exit("Input 'image' not found")
nchw = [d.dim_value for d in image_inputs[0].type.tensor_type.shape.dim]
if len(nchw) != 4 or nchw[1] != 3 or not nchw[2] or not nchw[3]:
    sys.exit(f"Expected a static NCHW image input [N, 3, H, W], got {nchw}")
for node in new_nodes:
    for k, name in enumerate(node.input):
        if name == "image":
            node.input[k] = "web.image_nchw"
new_nodes.insert(0, helper.make_node("Transpose", ["image"], ["web.image_nchw"], perm=[0, 3, 1, 2], name="web.nhwc_to_nchw"))
graph.input.remove(image_inputs[0])
graph.input.insert(0, helper.make_tensor_value_info("image", onnx.TensorProto.FLOAT, [1, nchw[2], nchw[3], 3]))

del graph.node[:]
graph.node.extend(new_nodes)

del graph.output[:]
graph.output.extend([
    helper.make_tensor_value_info("boxes", onnx.TensorProto.FLOAT, [1, "anchors", 4]),
    helper.make_tensor_value_info("scores", onnx.TensorProto.FLOAT, [1, "classes", "anchors"]),
])

used = {i for n in graph.node for i in n.input}
for init in list(graph.initializer):
    if init.name not in used:
        graph.initializer.remove(init)
del graph.value_info[:]

onnx.checker.check_model(model)
onnx.save(model, dst)
print(f"Rewrote {rewritten} MatMul nodes, saved {dst}")
