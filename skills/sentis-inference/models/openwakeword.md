# VERIFIED: openWakeWord ("Hey Unity" wake-word) — Sentis end-to-end PASS

> Part of the `sentis-inference` skill. Read together with core SKILL.md "Audio / microphone input"
> (REAL-TIME `Microphone`, `ProcessSamples()` seam, primed warm-up, debounce). Streaming/stateful → verify
> on SEQUENCES, not one frame.

`dscripka/openWakeWord` (**Apache-2.0 — commercial-shippable**). **3 stacked ONNX models streaming at 16 kHz**;
only the last is trained per wake-phrase.

## The 3 graphs & I/O contract (16 kHz)
1. **melspectrogram** (frozen, shared): `input [1, samples]` f32 → 32-bin mel frames `[1,1,frames,32]`.
   🔴 apply the transform `mel = mel/10 + 2` per bin after this graph.
2. **embedding** (frozen, Google speech_embedding): `[1,76,32,1]` mel window → one **96-d** feature.
3. **classifier** (the ONLY trained part): `input [1,16,96]` f32 → `score [1,1]` f32. Tiny DNN
   (Flatten→Linear→ReLU→LayerNorm→Linear→Sigmoid; LayerNorm decomposes to Pow/ReduceMean/Sqrt/Sub/Div — all
   Sentis-safe, no `If`). Emits **one score per window** — no ReduceMax head needed.
- Front-end sizes: mel input = Chunk 1280 (80 ms hop) + Lookback 480 = **1760 samples**; EmbWin 76 mel frames;
  FeatWin 16 features; EmbDim 96; MelBins 32.

## Runtime recipe (streaming)
- **Preprocess**: PCM in [-1,1], **× 32767** (the mel graph wants int16-scaled floats), buffered in an
  absolute-offset raw ring buffer; consume whole 1280-sample chunks.
- **Per chunk**: mel on the last 1760 samples → transform `x/10+2` → append to mel buffer; embedding on the
  last 76 mel frames → 96-d feature; classifier on the last 16 features → `score[0]`.
- 🔴 **Prime / warm-up transient (SKILL.md)**: seed the mel buffer with **ones(76,32)**, feature buffer with
  **zeros(16,96)**; **suppress detections for ~16 chunks** until the seed flushes and the window is fully real.
- **Postprocess**: threshold 0.5; **debounce ~1.2 s**; fire `OnWake` post-debounce (one utterance = one event).
- Each graph: `Schedule(t)` → `PeekOutput().ReadbackAndClone().DownloadToArray()`; `Warmup()` = one dummy pass each.

## Backend
- 🔴 **CPU forced (all platforms).** Warm per-chunk cost is a small fraction of the 80 ms chunk budget; GPUCompute measurably slower
  with high jitter (measured evidence: `sentis-profiling` measurements §17). Async readback NOT needed on CPU
  (no GPU sync). fp16 = memory lever only.
- 🔴 **Adreno GPUCompute pins the score ~0 on-device** (single-device observation) → CPU on Android is also the
  correctness choice, not just speed.

## Export & training (detail in `sentis-model-converter` / `sentis-training-pipeline`)
- Export the classifier with **opset 13, `dynamo=False`** (legacy path avoids the `onnxscript` dependency of the
  torch 2.12+ default exporter). `[batch,16,96]→[batch,1]`.
- 🔴 **int16 feature trap**: openWakeWord's `AudioFeatures.embed_clips` rejects float — pass
  `(clip*32767).astype(int16)`, matching the front-end's int16 mel-scale contract.
- 🔴 **Streaming-alignment trap**: a classifier trained on BATCH `embed_clips` features (phrase aligned to
  window-end) scored well BELOW threshold in real streaming. **Retrain on STREAMING features** with
  sliding-window alignment augmentation (positives = every 16-frame window fully containing the phrase)
  → strong streaming positives.
- Parity: fp32↔ORT 5.96e-8; fp16↔ORT 4.07e-5. Play-mode: POS "hey unity" → WAKE, NEG → no wake.
  ⏭ NOT yet tested on live human voice or on-device Android (only synthetic `say` clips).
