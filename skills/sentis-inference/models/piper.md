# VERIFIED: Piper (VITS TTS, Korean/KSS) — Sentis triple-parity PASS

> Part of the `sentis-inference` skill. Read together with the core SKILL.md facts.
> Fine-tuning Piper on a voice = `sentis-training-pipeline`; export/noise-baking = `sentis-model-converter`.

Piper = **VITS** acoustic model (`piper1-gpl`, PyTorch-Lightning; **GPL**). Korean = a full fine-tune from a
Piper checkpoint on the KSS dataset (22.05 kHz). Text → espeak-ko G2P phonemes → phoneme ids → VITS
(posterior encoder + flow + HiFi-GAN decoder) → 22050 Hz waveform. Triple-parity verified, shipped end-to-end.

## I/O contract (static-length "unite" variant)
- `input [1,128]` int (ONNX int64 → Sentis int) = phoneme ids, **zero-padded to the static 128 seq length**.
- `input_lengths [1]` int = the **REAL** id count (NOT the padded length).
- `scales [3]` f32 = `[noise_scale, length_scale, noise_scale_w]` — must match the values baked at export
  (0.667 / 1.0 / 0.8). ⚠ `noise_scale_w` has **no effect** once noise is baked (below).
- Output `[1,1,1,time]` f32 waveform @ 22050. 819 nodes, all Sentis-safe (0 unsupported).
- 🔴 **Detect the static seq dim off `model.inputs`** and zero-pad ids to it; a dynamic-axis export variant
  also exists (feed real length only). Don't hard-code 128 without inspecting.

## Runtime recipe
- **Tokenization is OFFLINE** — there is no in-Unity G2P. Precompute phoneme ids host-side via espeak-ko G2P +
  `phonemes_to_ids` (BOS, PAD, phoneme+PAD interspersed, EOS) using the trained `config.json` `phoneme_id_map`,
  and ship them as a TextAsset (`{sample_rate, phrases[]{text, ids}}`). Runtime just pads + feeds ids.
- `SetInput` × 3 (`input`, `input_lengths`, `scales`) → `Schedule()` → `PeekOutput() as Tensor<float>`
  `(1,1,1,time)` → `ReadbackAndClone().DownloadToArray()`. `Warmup()` = one dummy synth.
- **Backend CPU** — VITS has CPU-fallback-prone ops; CPU matched ORT parity 1.27e-5. GPUCompute gated on
  `SystemInfo.supportsComputeShaders`. Benign Burst warning "not a known entry point" (generic CopyJob) — runs fine.
- 🔴 **G2P↔TTS phoneme inventories are NOT interchangeable**: an espeak-trained TTS needs espeak G2P at
  inference; a Charsiu narrow-IPA G2P needs a Charsiu-retrained TTS. Use the same G2P the model was trained on.

## Perf (M1 Pro editor, warm, CPU)
- **Far faster than real-time (large headroom)** on a test phrase — readback-dominated, no bottleneck on
  desktop (measured evidence: `sentis-profiling` measurements §15; measure the actual RTF on your target).
- **f16 A/B**: ~53% smaller but slightly SLOWER → quant = memory lever, not speed. f16 accuracy
  maxAbsDiff 3.5e-2 (near-inaudible). Ship **fp32 + CPU**; keep the f16 `.sentis` as a mobile memory option.

## Export — 🔴 the trap that matters (full recipe in `sentis-model-converter`)
- VITS's stochastic duration predictor emits `RandomNormalLike` (×2). **BAKE the noise, do NOT zero it** —
  zeroing gives `Sub(X,X)=0` → buzzy/robotic audio. Fix: monkeypatch `torch.randn`/`torch.randn_like` during
  BOTH the fixture forward AND `torch.onnx.export` to return slices of ONE fixed pool (`randn(1,256,4096)`,
  fixed seed) → baked as a graph constant + Slice to dynamic T. Same pool both sides ⇒ parity holds.
- `remove_weight_norm()` before export; **opset 15**; single fp32 file (no sidecar), 0 import errors.
- Triple-parity ("안녕하세요 반갑습니다", 69 ids): Edge A torch↔ORT 6.03e-5; Edge B ORT↔Sentis(CPU) 1.27e-5;
  ~2.27 s non-silent audio, Whisper round-trip perfect.

## Training gotchas (detail in `sentis-training-pipeline`)
- 🔴🔴 **Pick the base voice by gender/pitch FIRST** — a cross-gender fine-tune (female→male) stays robotic and
  is NOT fixed by more steps (verified to 30k); a gender-matched base converges in ~2000–3000 steps.
- 🔴 **torch 2.12 MPS is BROKEN for VITS** (a single step never completes) → use torch/torchaudio/torchvision
  **2.6.0** pinned together. Resume from a checkpoint (KO adapts in ~2000 steps), never from scratch.
