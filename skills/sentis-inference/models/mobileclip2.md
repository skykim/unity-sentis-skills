# VERIFIED: MobileCLIP2-S0 (two-tower CLIP embedding) — Sentis parity PASS

> Part of the `sentis-inference` skill. Read together with the core SKILL.md facts (esp. Tokenization).

Apple `ml-mobileclip` / MobileCLIP2 — two-tower CLIP, **encoder-only embedding family (Sentis ✅)**. S0
(vision + text) converted & parity-verified.
🔴 **License = SHIP BLOCKER**: code MIT but **WEIGHTS = Apple ML Research Model TOU (research-only, NO
commercial)**; data CC-BY-NC-ND. Commercial ship → use permissive CLIP (OpenCLIP ViT-B/32 Apache-2.0, or SigLIP).

## Source & import
- Source ONNX = HF `plhery/mobileclip2-onnx`, `onnx/s0/{vision,text}_model.onnx` — **already clean** (opset 18,
  single-file inline, no com.microsoft/If/Loop). **GELU exported as explicit Erf decomposition** → the
  Gelu-tanh trap is ABSENT. **No conversion / surgery needed — just import.**
- Larger variants (s2/b/l14) share the architecture; l14 vision (1.22 GB fp32) still under the 2 GB cap.

## I/O contract (drives the C#)
- **Vision**: `pixel_values [B,3,256,256]` f32 → `image_embeds [B,512]`. Preproc: resize shortest-edge 256
  bicubic → center-crop 256 → **/255 ONLY** (mean=0, std=1 — NOT the usual CLIP mean/std).
- **Text**: `input_ids [B,77]` int → `text_embeds [B,512]`. Tokenizer = standard OpenAI CLIP BPE
  (built-in `Unity.InferenceEngine.Tokenization`; bos 49406 / eos 49407, lowercase).
- Post: L2-normalize both, cosine, `softmax(sim * logit_scale)`.
- 🔴 **CRITICAL: text must be ZERO-PADDED** `[bos, toks, eos, 0, 0, …]` (open_clip style), NOT eos-padded
  (the transformers `CLIPTokenizer` default). The MCt text tower has 1-D conv token mixers that mix across
  padding → eos-padding gives a DIFFERENT (wrong) embedding → flat/garbage zero-shot. (Functional test caught
  this; a single-tensor scan/import did not — same class-G trap as EfficientSAM3's text path.)

## Parity & perf
- Edge A: ORT zero-shot correct (classes cleanly separated). Edge B (ORT↔Sentis CPU) bit-exact:
  vision maxAbs 4.3e-7, text 2.7e-6, cosine 1.0. LayerNorm `axis` import warning is benign (graph axis=-1 == default).
- Perf (M1 editor, warm, blocking readback): **GPU clearly faster on both towers**
  → no CPU-fallback ping-pong, GPUCompute correct (measured evidence: `sentis-profiling` measurements §21).
- Real-time/per-frame: **async readback** on the vision runner (`ScheduleImage` + `TryGetImageEmbedding`) →
  per-frame main-thread cost dropped to near zero, cosine-1.0 parity (measurements §21b). On-demand path (text once at
  setup, vision per click well under one frame) stays sync. Editor bench: GPUCompute delayed-dispose reaper NREs
  in a sync RunCommand loop → bench in Play with `Application.runInBackground=true`.
