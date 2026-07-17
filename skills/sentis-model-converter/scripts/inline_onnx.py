"""Inline an ONNX model's external weights. RUN THIS, don't reimplement.

    python3 inline_onnx.py <in.onnx> [out.onnx]     # default: overwrite in place

WHY: Unity Sentis 2.6 can mis-read external-data (*.onnx.data) side files -> weights load corrupt
-> the model runs but produces garbage (looks like a "core op divergence" but is NOT). Verified fix
for FunctionGemma/Gemma: save with all tensors INLINE (save_as_external_data=False) so Sentis reads
weights straight from the single .onnx. Produces one self-contained file (larger on disk, correct).
Pair with surgery_gelu.py AFTER this if the model has Gelu(tanh). Big models (>2GB fp32) should be
quantized to Float16 (Unity ModelQuantizer or onnxconverter-common) rather than shipped inline fp32.
"""
import sys, os
import onnx

src = sys.argv[1]
dst = sys.argv[2] if len(sys.argv) > 2 else src
m = onnx.load(src, load_external_data=True)   # pull the *.onnx.data into memory
onnx.save(m, dst, save_as_external_data=False)  # write every tensor inline
print(f"inlined {src} -> {dst} ({os.path.getsize(dst)/1e6:.0f} MB, self-contained)")
