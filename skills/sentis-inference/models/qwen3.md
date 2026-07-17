# VERIFIED: Qwen3-0.6B (decoder-only chat SLM) — Sentis triple-parity PASS (CPU)

> Part of the `sentis-inference` skill. Read together with the core SKILL.md facts (esp. "LLM / transformer
> decoders" and "CHAT SLM prompt formatting"). Stateful decode → verify on SEQUENCES, not one frame.

`Qwen/Qwen3-0.6B` (`Qwen3ForCausalLM`, 28 layers, GQA 16/8, head_dim 128, RoPE θ=1e6, RMSNorm, tied
embeds, **Apache-2.0 — commercial-shippable**). Converted to Sentis-importable **uniform-f16 ONNX**,
triple-parity verified, greedy generation shipped end-to-end.

## I/O contract (drives the C# KV loop)
- 59 inputs / 57 outputs. `input_ids` / `attention_mask` / **`position_ids`** = Int (int32) `[1,S]`.
- `past_key_values.{0..27}.{key,value}` = Float `[1,8,past,128]`; outputs `logits [1,S,151936]` +
  `present.{0..27}.{key,value}`.
- 🔴 **`position_ids` IS an input** (unlike Gemma): prefill = `0..S-1`; decode = single `[pos]`.
  `attention_mask` length = `past+cur`, all-ones. Prefill past = zero-length `[1,8,0,128]` (works on CPU).

## Runtime recipe
- **Chat template built HOST-SIDE** then encoded (SKILL.md "CHAT SLM prompt formatting"):
  `<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n` —
  **byte-identical** to Python `apply_chat_template(add_generation_prompt=True, enable_thinking=False)`.
  Special tokens `<|im_start|>`=151644 / `<|im_end|>`=151645 tokenize even with `addSpecialTokens=false`.
- 🔴 **Thinking model**: Qwen3 emits `<think>…</think>` by default. For a short-answer demo prime the
  non-thinking block (`<|im_start|>assistant\n<think>\n\n</think>\n\n`) so it answers directly; else strip.
- **Stop on the chat EOS `<|im_end|>` (151645)**, not just `<|endoftext|>`.
- Tokenizer = built-in `Unity.InferenceEngine.Tokenization` (Qwen ByteLevel BPE ids MATCH Python).
- Manual KV via `CopyOutput(ref null)` double-buffer + in-graph ArgMax head (SKILL.md recipes, run on
  the decoder's backend — CPU here, see Backend below). Greedy
  verified: "The capital of France is" → " Paris. …"; Korean prompt works.
- 🔴 **Name trap**: `Qwen3-0.6B` IS the chat model; `-Base` is completion-only. Check for `chat_template.jinja`.

## Backend / memory (⚠ fragility)
- **CPU backend VERIFIED working.** 🔴 `new Worker(model, GPUCompute)` **CRASHED the editor** (Metal, f16) — hard restart. GPUCompute needs investigation before shipping (memory / Metal fp16).
- **Serialized `.sentis` roughly doubles vs the f16 ONNX**: Sentis **upcasts the f16 ONNX weights to fp32 on import** (also why CPU
  parity was so tight, 0.0042). Runtime `ModelQuantizer.QuantizeWeights(Float16)` would halve it but **CRASHED
  the editor** on this model — do the Float16 quant on a build machine, not at runtime.

## Export (full recipe in `sentis-model-converter`)
- optimum `main_export(task="text-generation-with-past", opset=18, monolith=False, no_post_process=True)`
  → single clean `model.onnx`, all default-domain ops (fp32 = 3 GB, over the 2 GB cap).
- 🔴 **onnxconverter-common `convert_float_to_float16` FAILS** (RMSNorm's internal `.to(float32)` leaves
  fp32 Cast islands → mixed-type Adds even ORT rejects). FIX = **manual uniform fp16 downcast** (every float
  initializer/Constant → fp16, every `Cast to=fp32` → fp16, all value_info → fp16) → single inline file < 2 GB.
- Triple-parity: Edge A torch↔ORT 1.1e-4 (next-token " Paris" + top-5 match); Edge B torch↔Sentis-f16
  (CPU) 4.2e-3, token+top5 identical. ⚠ ORT-CPU can't run the uniform-f16 graph → **Sentis is the f16 executor**.
