"""Gelu-tanh graph surgery for Unity Sentis. RUN THIS, don't reimplement.

    python3 surgery_gelu.py <model.onnx>        # edits the graph in place

WHY: Sentis routes ONNX Gelu(approximate='tanh') to its GeluFast kernel, which is NOT numerically
equal to PyTorch gelu_pytorch_tanh -> Gemma-family generation diverges (garbage repeating tokens,
verified). FIX = decompose every Gelu into primitives Sentis computes identically to ORT:
    y = 0.5 * x * (1 + tanh( 0.7978845608 * (x + 0.044715 * x^3) ))
Operates on the graph proto only; external weights (*.onnx.data) are untouched (loaded with
load_external_data=False). Idempotent-ish: re-running finds 0 Gelu after the first pass.
"""
import sys, collections
import onnx
from onnx import helper, TensorProto

P = sys.argv[1] if len(sys.argv) > 1 else "model.onnx"
m = onnx.load(P, load_external_data=False)
g = m.graph

consts = {"gelu_c044715": 0.044715, "gelu_csqrt2pi": 0.7978845608, "gelu_c1": 1.0, "gelu_c05": 0.5}
existing = {i.name for i in g.initializer}
for n, v in consts.items():
    if n not in existing:
        g.initializer.append(helper.make_tensor(n, TensorProto.FLOAT, [], [v]))

out_nodes, k = [], 0
for node in g.node:
    if node.op_type != "Gelu":
        out_nodes.append(node); continue
    x, y, pfx = node.input[0], node.output[0], f"gelu{k}_"
    out_nodes += [
        helper.make_node("Mul", [x, x], [pfx+"x2"], pfx+"mul1"),
        helper.make_node("Mul", [pfx+"x2", x], [pfx+"x3"], pfx+"mul2"),
        helper.make_node("Mul", [pfx+"x3", "gelu_c044715"], [pfx+"cx3"], pfx+"mul3"),
        helper.make_node("Add", [x, pfx+"cx3"], [pfx+"inner"], pfx+"add1"),
        helper.make_node("Mul", [pfx+"inner", "gelu_csqrt2pi"], [pfx+"scaled"], pfx+"mul4"),
        helper.make_node("Tanh", [pfx+"scaled"], [pfx+"tanh"], pfx+"tanh"),
        helper.make_node("Add", [pfx+"tanh", "gelu_c1"], [pfx+"1pt"], pfx+"add2"),
        helper.make_node("Mul", [x, pfx+"1pt"], [pfx+"xt"], pfx+"mul5"),
        helper.make_node("Mul", [pfx+"xt", "gelu_c05"], [y], pfx+"mul6"),
    ]
    k += 1

del g.node[:]
g.node.extend(out_nodes)
onnx.save(m, P)   # checker skipped: it resolves external data vs cwd, not the model dir
ops = collections.Counter(n.op_type for n in onnx.load(P, load_external_data=False).graph.node)
print(f"replaced {k} Gelu -> primitives | post: Gelu={ops.get('Gelu',0)} Tanh={ops.get('Tanh',0)} | SAVED {P}")
