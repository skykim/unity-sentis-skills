#!/usr/bin/env python3
"""onnx-graphsurgeon topology toolkit for Sentis conversions. RUN THIS, don't reimplement.

  pip install onnx_graphsurgeon --extra-index-url https://pypi.ngc.nvidia.com   (also on PyPI)

Subcommands:
  info      model.onnx
      List inputs/outputs (name/dtype/shape), op histogram, non-default domains.
  extract   model.onnx --inputs t1,t2 --outputs t3 [-o out.onnx]
      Cut a subgraph between existing tensor names (pre/post-processing split §4d/§4e:
      make the listed tensors the new graph I/O, drop everything else).
  fix-shape model.onnx --set input_name=1x480000 [--set ...] [--simplify] [-o out.onnx]
      Pin static input shapes; --simplify runs onnxsim to constant-fold the dynamic-shape
      branches (accidental `If` from reflect-Pad / torch.stft — trap B).
  rename-io model.onnx --map old=new [--map ...] [-o out.onnx]
      Rename graph inputs/outputs to match the C#-side tensor-name contract.

Default output = in-place overwrite. After ANY edit: scan_onnx.py → ort_parity.py (skill §6.4).
NOTE: run on models with INLINE weights (inline_onnx.py first) — gs re-serializes the whole
model, so a stale external-data reference would be baked in or lost.
"""
import argparse, sys
from collections import Counter

try:
    import onnx
    import onnx_graphsurgeon as gs
except ImportError:
    sys.exit("pip install onnx onnx_graphsurgeon --extra-index-url https://pypi.ngc.nvidia.com")


def load(path):
    return gs.import_onnx(onnx.load(path))

def save(graph, path):
    graph.cleanup().toposort()
    onnx.save(gs.export_onnx(graph), path)
    print(f"SAVED {path}  (now run scan_onnx.py + ort_parity.py)")

def fmt(t):
    return f"{t.name}: {getattr(t, 'dtype', '?')} {list(t.shape) if t.shape is not None else '?'}"


def cmd_info(a):
    g = load(a.model)
    print("INPUTS:");  [print("  ", fmt(t)) for t in g.inputs]
    print("OUTPUTS:"); [print("  ", fmt(t)) for t in g.outputs]
    ops = Counter((n.domain or "ai.onnx", n.op) for n in g.nodes)
    print(f"NODES: {len(g.nodes)}")
    for (dom, op), c in ops.most_common():
        flag = "  ⚠ non-default domain" if dom not in ("", "ai.onnx") else ""
        print(f"   {op} x{c}{flag}")

def cmd_extract(a):
    g = load(a.model)
    ts = g.tensors()
    def pick(names):
        missing = [n for n in names if n not in ts]
        if missing:
            sys.exit(f"tensor(s) not found: {missing}\n(hint: gs_surgery.py info, or Netron)")
        return [ts[n] for n in names]
    g.inputs, g.outputs = pick(a.inputs.split(",")), pick(a.outputs.split(","))
    for t in g.inputs:   # break upstream links so cleanup() drops the rest
        t.inputs.clear()
    save(g, a.out or a.model)

def cmd_fix_shape(a):
    g = load(a.model)
    byname = {t.name: t for t in g.inputs}
    for spec in a.set:
        name, _, dims = spec.partition("=")
        if name not in byname:
            sys.exit(f"'{name}' is not a graph input ({list(byname)})")
        byname[name].shape = [int(d) for d in dims.lower().split("x")]
    out = a.out or a.model
    save(g, out)
    if a.simplify:
        try:
            import onnxsim
        except ImportError:
            sys.exit("pip install onnxsim   (needed for --simplify)")
        m, ok = onnxsim.simplify(onnx.load(out))
        onnx.save(m, out)
        print(f"onnxsim: {'OK' if ok else 'CHECK FAILED — inspect'} → {out}")

def cmd_rename_io(a):
    g = load(a.model)
    mapping = dict(m.split("=", 1) for m in a.map)
    hit = 0
    for t in list(g.inputs) + list(g.outputs):
        if t.name in mapping:
            t.name = mapping.pop(t.name); hit += 1
    if mapping:
        sys.exit(f"not graph I/O: {list(mapping)}")
    print(f"renamed {hit} tensors")
    save(g, a.out or a.model)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("info");      p.add_argument("model"); p.set_defaults(f=cmd_info)
    p = sub.add_parser("extract");   p.add_argument("model"); p.add_argument("--inputs", required=True)
    p.add_argument("--outputs", required=True); p.add_argument("-o", "--out"); p.set_defaults(f=cmd_extract)
    p = sub.add_parser("fix-shape"); p.add_argument("model"); p.add_argument("--set", action="append", required=True)
    p.add_argument("--simplify", action="store_true"); p.add_argument("-o", "--out"); p.set_defaults(f=cmd_fix_shape)
    p = sub.add_parser("rename-io"); p.add_argument("model"); p.add_argument("--map", action="append", required=True)
    p.add_argument("-o", "--out"); p.set_defaults(f=cmd_rename_io)
    a = ap.parse_args()
    a.f(a)

if __name__ == "__main__":
    main()
