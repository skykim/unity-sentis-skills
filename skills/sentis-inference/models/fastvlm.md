# VERIFIED: FastVLM-0.5B (image-captioning / VLM) — Sentis triple-parity PASS

> Part of the `sentis-inference` skill. Read together with core SKILL.md (per-graph backend split, LLM decode).
> Stateful decode → verify on SEQUENCES (24/24 tokens), not one frame.

Apple `ml-fastvlm` 0.5B reproduced from scratch on 2.6.1 and triple-parity verified; runtime + demo scene
shipped end-to-end.
🔴 **License = SHIP BLOCKER**: Qwen2 weights `apple-amlr` (non-commercial research only). Demo/research OK, ship NO.

## Arch & source
- FastViTHD (mobileclip_l_1024, 1024² → **256 image tokens**) + Qwen2-0.5B (hidden 896, 14 q / 2 kv heads,
  24 layers, GQA 7). LlavaQwen2, `image_token_index`=151646, vocab 151936.
- Source ONNX = `onnx-community/FastVLM-0.5B-ONNX` (transformers.js). Use **fp32**: vision_encoder +
  embed_tokens + decoder_model_merged (just under the 2 GB cap). All quantized variants
  (int8/q4/bnb4/uint8) UNIMPORTABLE (Sentis rejects quantized ONNX ops). Only 0.5B fits the inline cap.

## 3 graphs & pipeline
1. **vision_encoder**: image (1024², /255, mean0/std1, RGB) → `[1,256,896]`.
2. **embed_tokens**: prompt split on `<image>` (id 151646, never embedded) → embed each text side.
3. **decoder_model_merged**: splice `[text, img, text]` embeds → KV greedy loop. ChatML, eos `<|im_end|>` 151645.
   🔴 **NO `If`** — GQA's optional past inputs handle first-step-vs-with-past (empty past = zero-length
   `[1,2,0,64]` works in ORT AND Sentis).
- Tokenizer = built-in `Unity.InferenceEngine.Tokenization` (Qwen2 byte-level BPE on `tokenizer.json`, no hand-roll).
- Vision preproc = RenderTexture aspect-fill center-crop to 1024² + TextureConverter [0,1] (slightly ≠ PIL
  bicubic → live caption differs from the fixture but stays accurate; bit-exact parity is the Edge-B fixture path).

## Backends (🔴 per-graph split — SHIPPED, M1 editor warm)
- **vision → GPUCompute** (clear win over CPU); **embed+decoder → CPU** (decode clearly faster per token than GPU —
  the GPU path pays a per-step 48-KV GPU→CPU sync that dwarfs the seq=1 compute).
- Shipped split beats all-CPU and all-GPU on a 32-token generation (measured evidence: `sentis-profiling`
  measurements §14). Prefill stays on CPU (shares the decoder
  Worker; prefill-on-GPU would need a 2nd full-size decoder Worker for a small one-time win — rejected). Selectable
  `visionBackend`/`decoderBackend` fields, gated on `supportsComputeShaders`. Decode = one-token/frame coroutine.
- 🔴 Custom GQA/RoPE cases **run correctly on GPUCompute** (no crash, no CPU-fallback — contradicts the Qwen3
  GPU-crash prior; primitive-decomposition cases are GPU-safe), just slower for the seq=1 decode loop.

## Conversion (custom-converter path — full detail in `sentis-model-converter`)
- Contrib ops (GroupQueryAttention×24, RotaryEmbedding×48, SkipSimplifiedLayerNormalization×48,
  SimplifiedLayerNormalization×1) → embedded-fork converter cases.
  🔴 **2.6.1 needs TWO edits**: (1) `OnNode` string-dispatch block before the enum switch; (2) whitelist the
  4 op strings in `ValidateOnnxGraph`'s pre-validation pass (else import fails at validation).
- Triple-parity: Edge A coherent ORT caption; Edge B (ORT↔Sentis CPU) vision ~1e-6, decoder last-row 5.6e-5,
  argmax match; generation smoke **24/24 tokens identical** ("Two cats…pink couch…").

## Gotchas
- 🔴 Editor play-mode: a per-frame decode coroutine driven via MCP with the Game view unfocused stalls after
  the first `yield` → set `Application.runInBackground = true` (or focus Game view). Sync RunCommand is unaffected.
- 🔴 Measurement trap: sync-RunCommand CPU timing uses the managed path (Burst not yet compiled → inflated
  by over an order of magnitude) → bench BOTH backends the same way, play-mode + warm.
