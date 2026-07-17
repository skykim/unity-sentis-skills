#!/usr/bin/env python3
"""ORT numerical parity — the acceptance gate for every conversion/surgery step.

Modes:
  python ort_parity.py a.onnx b.onnx                  # same random inputs into both, diff outputs
  python ort_parity.py model.onnx --fixture f.npz     # dump inputs+ORT outputs fixture (pre-edit / for Unity)
  python ort_parity.py new.onnx --load-fixture f.npz  # run new model on fixture inputs, diff vs saved outputs

Options:
  --tol 1e-4      max |diff| allowed (use ~1e-2..1e-1 after f16 downcast)
  --dyn 8         value substituted for dynamic/unknown dims
  --int-max 100   upper bound for random int inputs (token ids); use vocab size for LLMs
  --seed 0

Notes:
- CPU provider. 🔴 The GROUND TRUTH is the ORIGINAL framework output (torch/HF), NOT ORT
  (sentis-model-converter §7, Edge A). ORT only reproduces whatever graph you exported, so
  anchor the fixture on the original model: in your export script, alongside the torch/HF
  forward, save an npz with keys `in::<input_name>` and `out::<output_name>` holding the
  ORIGINAL input+output arrays, then `--load-fixture` diffs ORT(model) vs the original output
  (and Unity feeds the SAME raw bytes for Sentis==ORT==original). `--fixture` (ORT-generated)
  is the fallback only when you cannot run the original model.
- a-vs-b mode feeds identical inputs to both (matched by input NAME) and diffs outputs
  present in BOTH models (matched by output NAME). Renamed tensors won't be compared — use
  gs_surgery.py rename-io first if needed.
- Bit-exactness is the goal for pure graph surgery (same dtype); report exact-match too.
"""
import argparse, sys
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    sys.exit("pip install onnxruntime")

DT = {"tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(double)": np.float64,
      "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(int8)": np.int8,
      "tensor(uint8)": np.uint8, "tensor(bool)": np.bool_}

def make_feed(sess, rng, dyn, int_max):
    feed = {}
    for i in sess.get_inputs():
        shape = [d if isinstance(d, int) else dyn for d in i.shape] or [1]
        dt = DT.get(i.type)
        if dt is None:
            sys.exit(f"input '{i.name}': unhandled type {i.type}")
        if dt == np.bool_:
            feed[i.name] = np.ones(shape, dtype=dt)
        elif np.issubdtype(dt, np.integer):
            feed[i.name] = rng.integers(0, int_max, size=shape).astype(dt)
        else:
            feed[i.name] = rng.standard_normal(shape).astype(dt)
    return feed

def run(path, feed=None, rng=None, dyn=8, int_max=100):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    if feed is None:
        feed = make_feed(sess, rng, dyn, int_max)
    else:  # keep only inputs this model actually has
        names = {i.name for i in sess.get_inputs()}
        missing = names - set(feed)
        if missing:
            sys.exit(f"{path}: fixture/feed missing inputs {sorted(missing)}")
        feed = {k: v for k, v in feed.items() if k in names}
    outs = sess.run(None, feed)
    return feed, dict(zip([o.name for o in sess.get_outputs()], outs))

def diff(ref, new, tol):
    common = [k for k in ref if k in new]
    if not common:
        sys.exit(f"no common output names: {sorted(ref)} vs {sorted(new)}")
    worst = 0.0
    for k in common:
        a, b = np.asarray(ref[k], dtype=np.float64), np.asarray(new[k], dtype=np.float64)
        if a.shape != b.shape:
            print(f"  ✗ {k}: shape {a.shape} vs {b.shape}"); worst = np.inf; continue
        d = np.abs(a - b)
        exact = "bit-exact" if np.array_equal(np.asarray(ref[k]), np.asarray(new[k])) else ""
        print(f"  {'✓' if d.max() <= tol else '✗'} {k}: maxAbsDiff={d.max():.3e} "
              f"mean={d.mean():.3e} {exact}")
        worst = max(worst, float(d.max()))
    skipped = (set(ref) | set(new)) - set(common)
    if skipped:
        print(f"  (not compared — name mismatch: {sorted(skipped)})")
    return worst

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="one model (+fixture flags) or two models a.onnx b.onnx")
    ap.add_argument("--fixture", help="save inputs+outputs of MODEL to this .npz")
    ap.add_argument("--load-fixture", help="run MODEL on fixture inputs, diff vs fixture outputs")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--dyn", type=int, default=8)
    ap.add_argument("--int-max", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    if args.fixture:
        feed, outs = run(args.models[0], rng=rng, dyn=args.dyn, int_max=args.int_max)
        np.savez(args.fixture, **{f"in::{k}": v for k, v in feed.items()},
                 **{f"out::{k}": v for k, v in outs.items()})
        print(f"fixture saved: {args.fixture} ({len(feed)} inputs, {len(outs)} outputs)")
        return
    if args.load_fixture:
        z = np.load(args.load_fixture)
        feed = {k[4:]: z[k] for k in z.files if k.startswith("in::")}
        ref = {k[5:]: z[k] for k in z.files if k.startswith("out::")}
        _, new = run(args.models[0], feed=feed)
        worst = diff(ref, new, args.tol)
    else:
        if len(args.models) != 2:
            ap.error("need two models, or --fixture / --load-fixture with one")
        feed, ref = run(args.models[0], rng=rng, dyn=args.dyn, int_max=args.int_max)
        _, new = run(args.models[1], feed=feed)
        worst = diff(ref, new, args.tol)
    ok = worst <= args.tol
    print(f"{'PASS' if ok else 'FAIL'} (worst {worst:.3e}, tol {args.tol:g})")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
