# Case file: gemma-3-270m(-it) → Sentis 2.6 — end-to-end gen PASS

VERIFIED recognition + full path in this project. FunctionGemma (a gemma-3-270m derivative) inherits
everything here — see `functiongemma.md` for the fine-tune on top.

**STATUS: deployed AS-IS (base weights; no fine-tune of gemma-3-270m itself in this project).** This file
is the conversion/deploy dossier; the would-be recipe + the verified fine-tune on this arch = `functiongemma.md`.

## 1. Model / arch
- **18 layers, num_kv_heads=1 (MQA), head_dim 256, vocab 262144.** KV cache carried as I/O
  (`past_key_values.{0..17}.{key,value}` in, `present.*` out — NO `If`, good for manual KV).
- fp32 single file fits the 2 GB inline cap as-is (262k-vocab embedding dominates). If a
  model exceeds the cap, cast to Float16 at export (SKILL.md §4's ONE upstream exception). All other
  memory reduction happens in Sentis (`ModelQuantizer` Float16/Uint8) — do NOT ship q4/int8 ONNX
  (they carry ORT-only ops, trap A).

## 2. Recipe source
- Re-export from PyTorch/transformers (NOT optimum — no gemma3 ONNX config). Uses
  `gelu_pytorch_tanh` activation (→ trap C below).

## 3. Traps hit (by taxonomy class)

### Class A — prebuilt ONNX uses fused/contrib ops (WILL NOT import)
Op-scan of `onnx-community/gemma-3-270m(-it)-ONNX` (transformers.js / ORT-optimized) model.onnx:
- `com.microsoft::GroupQueryAttention` ×18 (fuses RoPE + SDPA + causal mask + KV-append) — unsupported.
- `SimplifiedLayerNormalization` ×109 (fused RMSNorm) — unsupported.
- (`Gelu`, `MatMul`, `Add`, `Reshape` fine.) Confirmed NOT in Sentis package source:
  GroupQueryAttention / SimplifiedLayerNormalization / RotaryEmbedding / MultiHeadAttention / RMSNorm.
- **FIX = re-export with `attn_implementation="eager"`**: attention→MatMul/Div/Add/Softmax/MatMul,
  RoPE→Sin/Cos/Mul/Add/Concat, RMSNorm→Pow/ReduceMean/Add/Sqrt/Div/Mul — all supported (verified
  present: LayerNormalization/Softmax/MatMul/Sin/Cos/ReduceMean/Sqrt/Where/Gather). Export with
  past_key_values as inputs+outputs (dynamic seq axes), opset ≤25, manual KV loop in C#.
- Advanced alternative: embed `com.unity.ai.inference` locally, extend
  `Editor/ONNX/ONNXModelConverter.cs` to map the contrib ops (see `sentis-model-scout` §2.6).

### Verified export incantation (eager re-export → 0 unsupported ops, Worker on GPUCompute)
- Legacy TorchScript exporter (`dynamo=False`) **crashes on transformers 4.5x vmap mask creation**
  (`functorch ... unordered_map::at`) → use **`dynamo=True`** + **`dynamic_shapes`** (NOT
  `dynamic_axes`).
- With a `*past_flat` varargs wrapper, torch.export sees **3 logical inputs** → `dynamic_shapes` =
  `( {0:DYN,1:DYN}, {0:DYN,1:DYN}, tuple-of-2N {0:DYN,2:DYN} )`
  (`from torch.export import Dim; DYN=Dim.DYNAMIC`).
- Feed explicit 4D masks (`mask_full`/`mask_sliding`) via a wrapper so the fragile in-graph mask
  subgraph never enters ONNX.

### Class D — external `.onnx.data` sidecar (⚠ do NOT ship to Sentis)
- dynamo export outputs `model.onnx` + `model.onnx.data`, referenced by literal name in
  `external_data`. Sentis 2.6.1 imports 0-error but **reads the sidecar corruptly** → embedding
  `Gather` and every layer garbage (degenerate repeated tokens) while ORT is bit-exact on the same
  files. Presents exactly like a core-op divergence — rule it out FIRST. **Fix: inline
  (`sentis-model-converter/scripts/inline_onnx.py`), delete `.onnx.data` + stale `.meta`.** (Why the over-cap fp32 Qwen
  "diverged": it *couldn't* be inlined; its f16 can — the §4 cap exception.)
- ⚠ **Evidence grade — well-isolated**: same graph A/B'd sidecar vs inline (only weight storage
  changed → garbage vs bit-exact), and a forced `AssetDatabase.ImportAsset(ForceUpdate)` with the
  sidecar still present reproduced the garbage — rules out a stale-import/cache artifact.
  Pinned to Sentis **2.6.1** — re-verify on package bump.

### Class C — THE KILLER TRAP: `Gelu(approximate='tanh')` attribute silently dropped
- Gemma uses `gelu_pytorch_tanh`; eager export emits ONNX `Gelu` with `approximate='tanh'`. **Sentis
  maps ONNX `Gelu` to its EXACT erf kernel and IGNORES the attribute** → every MLP subtly wrong,
  compounds over 18 layers → garbage (even single-token at pos 0 wrong; giveaway: logit magnitude
  off ~2×). Sentis HAS an internal `GeluFast` (tanh) kernel but the importer doesn't route to it.
- **Fix = `sentis-model-converter/scripts/surgery_gelu.py`**: decompose the 18 `Gelu` nodes into
  `0.5*x*(1+tanh(0.7978845608*(x+0.044715*x^3)))` (Pow/Mul/Add/Tanh — computed identically to ORT).
- After surgery: Sentis argmax/logits match ORT **bit-for-bit**.

## 4. Verified full order
export (eager, dynamo, opset 20) → `inline_onnx.py` → `surgery_gelu.py` → ORT parity → Sentis import
→ (runtime) in-Sentis quantization if needed.
