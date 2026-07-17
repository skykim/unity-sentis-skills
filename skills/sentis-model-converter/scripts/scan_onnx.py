#!/usr/bin/env python3
"""Scan ONNX model(s) for Unity Sentis 2.6 import compatibility — WITHOUT loading weights.

TWIN COPY: identical copies live in sentis-model-scout/scripts/ and
sentis-model-converter/scripts/ — any update must be applied to BOTH.

Usage:
  python scan_onnx.py model.onnx [more.onnx ...]     # local file(s)
  python scan_onnx.py Sky-Kim/some-repo              # HF repo id: fetches only *.onnx graphs
  python scan_onnx.py --dir path/to/folder           # scan every .onnx under a folder

Checks (sentis-model-scout skill §2.4):
  - op domains: flags com.microsoft / any non-default domain (ORT-only, Sentis-impossible)
  - unsupported control-flow ops: If, Loop, Scan, Sequence*
  - opset: must be 7..25
  - external data initializers (*.onnx.data sidecar -> Sentis silently mis-reads; must inline)
  - tensors with >8 dims, sparse initializers, string/complex dtypes
  - file size vs the 2 GB single-file inline cap (protobuf)

NOTE: passing this scan != working import. Attribute-level traps (e.g. Gelu approximate='tanh')
pass any op scan — the real gate is ORT parity (sentis-model-converter §7).
"""
import argparse, os, sys, glob

try:
    import onnx
except ImportError:
    sys.exit("pip install onnx  (graph-only scan; weights are never loaded)")

# Official Sentis 2.6.1 lists (reference/sentis_supported_ops.md snapshot — re-sync on package upgrade)
UNSUPPORTED_OPS = {
    "AffineGrid","Attention","BitShift","CenterCropPad","Col2Im","ConcatFromSequence",
    "ConvInteger","DeformConv","DequantizeLinear","Det","DynamicQuantizeLinear","EyeLike",
    "GlobalLpPool","GroupNormalization","GRU","If","ImageDecoder","Loop","LpNormalization",
    "LpPool","MatMulInteger","MaxRoiPool","MaxUnpool","MeanVarianceNormalization",
    "NegativeLogLikelihoodLoss","Optional","OptionalGetElement","OptionalHasElement",
    "QLinearConv","QLinearMatMul","QuantizeLinear","RegexFullMatch","ReverseSequence","RNN",
    "RotaryEmbedding","Scan","SequenceAt","SequenceConstruct","SequenceEmpty","SequenceErase",
    "SequenceInsert","SequenceLength","SequenceMap","SoftmaxCrossEntropyLoss","SplitToSequence",
    "StringConcat","StringNormalizer","StringSplit","TensorScatter","TfIdfVectorizer","Unique",
}
SUPPORTED_OPS = {
    "Abs","Acos","Acosh","Add","And","ArgMax","ArgMin","Asin","Asinh","Atan","Atanh",
    "AveragePool","BatchNormalization","Bernoulli","BitwiseAnd","BitwiseNot","BitwiseOr",
    "BitwiseXor","BlackmanWindow","Cast","CastLike","Ceil","Celu","Clip","Compress","Concat",
    "Constant","ConstantOfShape","Conv","ConvTranspose","Cos","Cosh","CumSum","DepthToSpace",
    "DFT","Div","Dropout","Einsum","Elu","Equal","Erf","Exp","Expand","Flatten","Floor",
    "Gather","GatherElements","GatherND","Gemm","GlobalAveragePool","GlobalMaxPool","Greater",
    "GreaterOrEqual","GridSample","HammingWindow","HannWindow","Hardmax","HardSigmoid",
    "HardSwish","Identity","InstanceNormalization","IsInf","IsNaN","LayerNormalization",
    "LeakyRelu","Less","LessOrEqual","Log","LogSoftmax","LRN","LSTM","MatMul","Max","MaxPool",
    "Mean","MelWeightMatrix","Min","Mod","Mish","Mul","Multinomial","Neg","NonMaxSuppression",
    "NonZero","Not","OneHot","Or","Pad","Pow","PRelu","RandomNormal","RandomNormalLike",
    "RandomUniform","RandomUniformLike","Range","Reciprocal","ReduceL1","ReduceL2",
    "ReduceLogSum","ReduceLogSumExp","ReduceMax","ReduceMean","ReduceMin","ReduceProd",
    "ReduceSum","ReduceSumSquare","Relu","Reshape","Resize","RMSNormalization","RoiAlign",
    "Round","Scatter","ScatterElements","ScatterND","Selu","Shape","Shrink","Sigmoid","Sign",
    "Sin","Sinh","Size","Slice","Softmax","Softplus","Softsign","SpaceToDepth","Split","Sqrt",
    "Squeeze","STFT","Sub","Sum","Swish","Tan","Tanh","ThresholdedRelu","Tile","TopK",
    "Transpose","Trilu","Unsqueeze","Upsample","Where","Xor",
}
CONVERTIBLE_CONTRIB = {"SimplifiedLayerNormalization", "SkipSimplifiedLayerNormalization",
                       "RotaryEmbedding", "GroupQueryAttention"}  # custom-converter path exists
BAD_DTYPES = {8: "string", 14: "complex64", 15: "complex128"}  # onnx.TensorProto enums
INLINE_CAP = 2 * 1024**3

def scan(path):
    issues, notes, notes_extra = [], [], []
    size = os.path.getsize(path)
    if size > INLINE_CAP:
        issues.append(f"file {size/1024**3:.2f} GB > 2 GB inline cap -> quantize upstream (f16) first")
    m = onnx.load(path, load_external_data=False)

    opsets = {(imp.domain or "ai.onnx"): imp.version for imp in m.opset_import}
    v = opsets.get("ai.onnx")
    if v is None or not (7 <= v <= 25):
        issues.append(f"opset {v} outside 7-25")
    else:
        notes.append(f"opset {v}")

    ops, ext_data = {}, False
    graphs = [m.graph]
    while graphs:                       # include subgraphs (If/Loop bodies)
        g = graphs.pop()
        for init in g.initializer:
            if init.data_location == onnx.TensorProto.EXTERNAL:
                ext_data = True
            if init.data_type in BAD_DTYPES:
                issues.append(f"initializer '{init.name}': {BAD_DTYPES[init.data_type]} tensor")
            if len(init.dims) > 8:
                issues.append(f"initializer '{init.name}': {len(init.dims)} dims > 8")
        for sp in g.sparse_initializer:
            issues.append(f"sparse initializer '{sp.values.name}'")
        for vi in list(g.input) + list(g.output) + list(g.value_info):
            tt = vi.type.tensor_type
            if tt.elem_type in BAD_DTYPES:
                issues.append(f"tensor '{vi.name}': {BAD_DTYPES[tt.elem_type]}")
            if len(tt.shape.dim) > 8:
                issues.append(f"tensor '{vi.name}': >8 dims")
        for n in g.node:
            key = (n.domain or "ai.onnx", n.op_type)
            ops[key] = ops.get(key, 0) + 1
            for attr in n.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    graphs.append(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    graphs.extend(attr.graphs)

    if ext_data:
        issues.append("EXTERNAL DATA (.onnx.data sidecar) -> Sentis mis-reads silently; "
                      "inline first (sentis-model-converter scripts/inline_onnx.py)")
    for (dom, op), cnt in sorted(ops.items()):
        if dom not in ("", "ai.onnx"):
            if op in CONVERTIBLE_CONTRIB:
                issues.append(f"{dom}::{op} x{cnt} -> contrib op; FIXABLE: unfused re-export "
                              "(optimum-cli/torch, skill \u00a74\u00bd) OR extend "
                              "ONNXModelConverter.cs in an embedded package (skill \u00a72.6)")
            else:
                issues.append(f"{dom}::{op} x{cnt} -> non-default domain, Sentis-impossible as-is "
                              "(fix: unfused re-export -- optimum-cli or torch eager; skill \u00a74\u00bd)")
        elif op in UNSUPPORTED_OPS or op.startswith("Sequence"):
            issues.append(f"{op} x{cnt} -> in the OFFICIAL unsupported list "
                          "(fixes: unmerged export / constant-fold / decompose; "
                          "fixability triage skill \u00a74\u00bd)")
        elif op not in SUPPORTED_OPS:
            notes_extra.append(f"{op} x{cnt}: not in the official supported table -- may still map "
                               "via the importer (e.g. Gelu) or fail; verify "
                               "(reference/sentis_supported_ops.md) + import test")
    return size, notes + notes_extra, ops, issues

def resolve_targets(args):
    targets = []
    for a in args.paths:
        if os.path.isfile(a):
            targets.append(a)
        elif "/" in a and not os.path.exists(a):     # treat as HF repo id
            from huggingface_hub import HfApi, hf_hub_download
            api = HfApi()
            files = [f for f in api.list_repo_files(a) if f.endswith(".onnx")]
            if not files:
                print(f"[{a}] no .onnx files in repo (LiteRT/.pt2 need a different scan)")
            for f in files:
                targets.append(hf_hub_download(a, f))   # graph file only, never *.onnx.data
    if args.dir:
        targets += glob.glob(os.path.join(args.dir, "**", "*.onnx"), recursive=True)
    return targets

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", help="local .onnx file(s) or HF repo id(s)")
    ap.add_argument("--dir", help="scan every .onnx under a folder")
    ap.add_argument("--ops", action="store_true", help="also print the full op histogram")
    args = ap.parse_args()
    targets = resolve_targets(args)
    if not targets:
        ap.error("nothing to scan")
    fails = 0
    for t in targets:
        size, notes, ops, issues = scan(t)
        verdict = "PASS(scan)" if not issues else "FAIL"
        fails += bool(issues)
        print(f"\n=== {t}  [{size/1024**2:.1f} MB]  ->  {verdict}  ({', '.join(notes)})")
        for i in issues:
            print(f"  ✗ {i}")
        if args.ops:
            for (dom, op), cnt in sorted(ops.items(), key=lambda x: -x[1]):
                print(f"    {dom+'::' if dom not in ('','ai.onnx') else ''}{op} x{cnt}")
    print("\nREMINDER: PASS(scan) != working import. Final gate = ORT parity "
          "(sentis-model-converter §7).")
    sys.exit(1 if fails else 0)

if __name__ == "__main__":
    main()
