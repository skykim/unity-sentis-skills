# VERIFIED: Gemma-3-270m (SLM text-gen) — Sentis end-to-end PASS

> Part of the `sentis-inference` skill. Read together with the core SKILL.md facts.

Self re-exported (eager) + Gelu-tanh graph surgery (see `sentis-model-converter`). Imports with 0
unsupported ops; greedy generation in Sentis matches onnxruntime **bit-for-bit**
("The capital of France is" → " Paris. It is the most visited city in the world...").
- 18 layers, **MQA (num_kv_heads=1)**, head_dim 256, vocab **262144**. Inputs (38): `input_ids`,
  `attention_mask`, `past_key_values.{0..17}.{key,value}`. Outputs (37): `logits` + `present.{0..17}.{key,value}`.
- **Manual KV cache**: prefill with **zero-length past** `new Tensor<float>(new TensorShape(1,1,0,256))`
  (Sentis allows 0-length dims — verified); each step `ReadbackAndClone()` the 36 `present.*` into the next
  `past.*`, dispose old. `input_ids`+`attention_mask` as `Tensor<int>` (int32 ok); attention_mask = all-ones
  of length `total` (= past+seq). Greedy = argmax of `logits[0, seq-1, :]` (read the last row of 262144).
- Built-in tokenizer parses gemma's `tokenizer.json` → ids match Python incl. BOS (id 2). Stop on EOS(1)/`<end_of_turn>`(106).
- **The fix that mattered**: ONNX `Gelu(approximate='tanh')` is silently run as erf-Gelu by Sentis → garbage;
  decompose to primitives upstream (`sentis-model-converter` §6, `scripts/surgery_gelu.py`). Warm per-token cost is
  **compute-dominated** — logits readback + KV-clone are minor slices (measured evidence: `sentis-profiling`
  `reference/measurements.md` §2 + this skill's `reference/optimization-rules.md` §5.
  An unwarmed/naive-cache run can look an order of magnitude slower — warm up and measure before quoting). Fine for turn-based;
  quantize (Float16/Uint8 — the only Sentis types) for mobile. Base model (not -it) — swap weights for instruct use.
- 🔴 **WEIGHTS MUST BE INLINE.** If the exported `.onnx` keeps weights in a separate `model.onnx.data`
  sidecar, Sentis 2.6.1 imports 0-error but **reads them corruptly** → the model emits garbage even though
  the Gelu surgery is correct (ORT on the same files is fine). This is the real reason gemma/Qwen decoders
  "diverged". **Inline the weights into a single `.onnx`** (`sentis-model-converter` §5, `scripts/inline_onnx.py`) — then Sentis
  matches ORT bit-exact. Verify with an **ORT-parity greedy test** on fixed token ids before trusting any decoder.
  (⚠ pinned to 2.6.1 — re-verify on package bump; mechanism isolated via same-graph sidecar-vs-inline A/B
  + a forced-reimport control that ruled out a stale-import artifact: `sentis-model-converter` §5.)
- **Further optimization — A/B VERIFIED on FunctionGemma (same arch)**: the per-step
  `ReadbackAndClone()` of the 36 `present.*` above is fine for a first bring-up but is the anti-pattern the
  core SKILL.md flags (🔴 keep KV ON-GPU). Replacing it with `worker.CopyOutput("present.N.key", ref dst)`
  (null ref → exact-shape on-backend copy, no CPU sync) + a GPU-side ArgMax head (read back 1 int, not the
  262144-row) made the same-arch FunctionGemma **decisively faster per command, token-exact parity**
  (`sentis-profiling` `reference/measurements.md` §9b/§9c). Prefer that recipe (core SKILL.md "LLM /
  transformer decoders" + `reference/external-patterns.md` §1–2) for anything beyond bring-up; the
  two-worker `PeekOutput`→`SetInput` handoff (RunWhisper.cs pattern) is the split-prefill alternative.
  Verify ORT-parity after switching.
