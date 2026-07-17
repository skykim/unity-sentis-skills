# Case file: OpenWakeWord → custom "Hey Unity" wake word

**Train via the OFFICIAL openWakeWord colab (GPU), not a bespoke local pipeline.** The colab IS the
vendor recipe and it emits an ONNX classifier that drops straight into this project's shipped module.
Our value-add is the **inference contract** the head must satisfy and the **Sentis/Unity integration**.

- Official colab (automatic model training):
  https://colab.research.google.com/drive/1q1oe2zOyZp7UsB3jJiQ1IFn8z5YfjwEb
- Source notebook / repo (Apache-2.0): `dscripka/openWakeWord` → `notebooks/automatic_model_training.ipynb`,
  training entry `openwakeword/train.py`, config `examples/custom_model.yml`.
- **Why colab, not local macOS**: the pipeline downloads AudioSet + FMA (large) + MIT RIR for
  augmentation, uses `piper-sample-generator` for synth, and exports through TensorFlow (`onnx_tf`) →
  poor fit for a local Mac. Run it on the colab's GPU; bring only the resulting ONNX back.

## 1. Inference contract (VERIFIED — the head MUST match this)
From the shipped `OpenWakeWord` runner module (runtime contract: `sentis-inference/models/openwakeword.md`).
OpenWakeWord streams at 16 kHz through three stacked models:
1. **melspectrogram** — `[1, samples]` int16-scaled (1280 new + 480 lookback) → 32-bin mel frames,
   transform `mel = spec/10 + 2`. **FROZEN, shared, not trained.**
2. **embedding** — `[1, 76, 32, 1]` mel window → one **96-d** feature (Google speech_embedding).
   **FROZEN, shared, not trained.**
3. **wake-word classifier** — `[1, N, 96]` feature frames (N=16 default, inferred from the model's
   static shape) → per-frame score; **C# reduces it with `ReduceMax` over `Ravel()`** to one `[0,1]`
   score (a tiny score-model built at load). **← the ONLY trained part; this is what the colab produces.**
- The colab's `melspectrogram.onnx` / `embedding_model.onnx` (in
  `openwakeword/resources/models/`) are the SAME front-ends we ship as `*_fp16.sentis` → the head
  trained on their features is drop-in.

## 2. Colab recipe (what to fill in / run)
- `pip install` the openWakeWord training extras + the custom `rhasspy/piper-sample-generator` fork.
- Edit `custom_model.yml`:
  - `target_phrase: "hey unity"` (the wake phrase)
  - `n_samples: 1000` positives / `1000` adversarial negatives (raise for robustness)
  - `steps`, `target_accuracy`, `target_recall` (early-stop targets)
  - `background_paths` (AudioSet/FMA) + `false_positive_validation_data_path`.
- Run the notebook cells in order: generate samples (piper-sample-generator) → augment (MIT RIR +
  AudioSet/FMA via `audiomentations`/`torch-audiomentations`) → precompute mel+embedding features →
  `openwakeword/train.py` (cosine-decay LR w/ cycles, checkpoint averaging, adaptive high-loss batching,
  cyclic negative weighting) → auto-export **ONNX + TFLite** to `my_custom_model/hey_unity.onnx`.

## 3. Data notes
- Positives = `piper-sample-generator` synth of "hey unity" (varied speaker/pitch/speed for diversity)
  — same synthetic-data logic as YOLO's Unity frames.
- Negatives = adversarial phrases + AudioSet/FMA background; **held-out validation should include REAL
  human "hey unity"** and hard near-misses ("hey, you need…") — synthetic-only overstates the score
  (same trap as whisper STT eval).

## 4. Bring ONNX back → Sentis/Unity (OUR side; `sentis-model-converter` + `sentis-inference`)
1. Download `hey_unity.onnx` from the colab. Input `[1, 16, 96]` → per-frame score. **Do NOT bake
   ReduceMax/argmax** — the C# runner applies `ReduceMax` at load.
2. Import into Unity, quantize to **fp16** → the head `.sentis`, alongside the existing
   (unchanged) mel + embedding front-end `.sentis` files.
3. Point the wake-word runner at the new head `.sentis` (model file + wake-phrase name) and test
   in the demo scene with a live mic.

## 5. Traps (by taxonomy class)
- **🔴 Feature byte-identity (Class B/C)**: the head's features MUST come from the SAME melspec+embedding
  models/transforms we ship (int16 scale, `spec/10+2`, 76-frame window, 96-d). The colab uses openWakeWord's
  own front-ends = the same ones we converted → identity holds. Verify by scoring a clip in the colab vs
  in Unity.
- **OOS / near-miss regression** (Separated eval): report false-accept on near-misses + background as a
  SEPARATE axis from true-accept on real "hey unity".
- **Backend**: Adreno GPUCompute pins the score ~0 on-device → module forces **CPU on Android**
  (GPUCompute only in Editor). Evaluate the exported head on CPU when validating Android.
  (⚠ single-device observation; device/driver/OS were not recorded — log them and re-test on a
  second Adreno device/driver before treating this as an Adreno-wide property.)
- **Warmup/debounce** (runtime, C#): 16-chunk prime (`PrimeChunks=16`), 1.2 s debounce,
  threshold ≈ 0.5 (shipped runner values — see the re-run sections below and
  `sentis-inference/models/openwakeword.md`).

## 6. Results — LOCAL macOS run, Unity-verified
The official colab pipeline does NOT run on macOS (piper-sample-generator → `espeak-phonemizer` hard-codes
Linux `libespeak-ng.so.1`/`libc.so.6`; libSystem is dyld-cache so symlinks dangle). Local workaround that
WORKED end-to-end — the local training script (bundled:
`reference/scripts/openwakeword_train_local.py`; isolated venv, miniforge py3.10):
- **Positives/negatives via macOS `say`** (15 natural en voices × 6 rates × 3 pitch = 270 positive
  windows; near-miss + generic negatives → 4095 windows). Left-pad clips (word at end); positive = last
  16-frame window; negatives = all windows.
- **Features via openWakeWord's own `AudioFeatures.embed_clips`** (mel `x/10+2`, embed win76/step8, 96-d)
  after `download_models()` → guarantees parity with the shipped `*_fp16.sentis` front-ends.
- **Head = openwakeword/train.py default DNN** (Flatten→Linear(1536,128)→ReLU→LayerNorm→Linear(128,1)
  →Sigmoid), BCE + class-weight, Adam 1e-4, CPU. **Strong held-out accuracy (high TPR, ~zero FPR).**
- **Export `torch.onnx opset13, dynamo=False`** (torch 2.12's default exporter needs `onnxscript`;
  legacy path avoids it) → `hey_unity.onnx` input `[batch,16,96]`→`score [batch,1]`, ops all Sentis-safe
  (Flatten/Gemm/LayerNorm-decomp/Sigmoid), **no baked ReduceMax**.
- **Sentis fp16** via `ModelQuantizer.QuantizeWeights(Float16)` + `ModelWriter.Save` →
  the fp16 head `.sentis` (397 KB).
- **Unity test (the real streaming runner class, RunCommand)**: fed say-clips (1.6s lead-in for the
  12-chunk warmup). POS "hey unity" → **1 detection**; NEG "hello there friend" → **0 detections**. PASS.
- ⚠ demo-grade (no AudioSet/FMA negatives, no RIR augmentation): proves the local pipeline + a drop-in
  ONNX. For production robustness use the colab. macOS-local traps recorded: espeak Linux-only,
  `AudioFeatures.embed_clips` needs a fixed-length `(n,samples)` array (not a list), WIN=16 emb-frames
  ≈2 s so pad clips ≥2 s, torch 2.12 needs `dynamo=False`.

### Re-run A (fresh Unity project)
- Reproduced the §6 local pipeline standalone (the bundled local training script, isolated venv,
  torch 2.13). Data: `say` 15 natural voices × 6 rates × 3 pitches → 270 pos clips; 110 neg
  clips (near-miss + generic) → windowed to pos=270 / neg=880 (1150 total).
- **🔴 NEW trap (Class B/C, feature I/O)**: `AudioFeatures.embed_clips` rejects float input —
  `"Input data must be 16-bit integers (PCM)"`. Must pass `(clip*32767).astype(int16)`, shape
  `(n,samples)`. (Matches the shipped front-end's int16 mel-scale contract.)
- Head trained CPU, 40 epochs, Adam 1e-4, BCE+class-weight → **strong held-out accuracy (n=230)**. Export `torch.onnx opset13 dynamo=False` → `hey_unity.onnx`,
  in `[batch,16,96]`→`score[batch,1]`, ops all Sentis-safe (Flatten/Gemm/LayerNorm-decomp/Sigmoid),
  **no baked ReduceMax, no `If`** — scan PASS.
- **ORT functional check on the EXPORTED graph** (fresh clips): POS clearly above
  threshold · generic NEG clearly below · **NEG near-miss FALSE-ACCEPTED**.
  → confirms the Separated-eval warning: near-miss is a distinct axis that demo-grade negatives don't
  cover. Fix for production: hard-negative + RIR/background augmentation (colab) or raise threshold.
- ⚠ Unity fp16 `.sentis` + live-mic scene test NOT run here — this project is a fresh Unity project
  with no shipped openWakeWord runtime module; that step needs the module (or a minimal
  import+quantize RunCommand) — see §4.

### Re-run B (fresh env rebuilt)
- Rebuilt the isolated env from scratch (miniforge isolated venv, py3.10, torch 2.13,
  onnx 1.22, ort 1.23.2, openwakeword). The local training + ORT functional-check scripts re-authored
  per §6 (prior project's copies weren't present).
- Data via macOS `say --data-format=LEI16@16000`, left-pad to 2 s: **12 natural en voices** (Albert/Aman/
  Daniel/Fred/Karen/Kathy/Moira/Ralph/Rishi/Samantha/Tara/Tessa — base voice set, no enhanced installed)
  × 6 rates × 3 pitches (`[[pbas N]]`) → 216 pos clips; 18 neg phrases (near-miss + generic) × 12 voices
  × 2 variants → 432 neg clips. Features via `AudioFeatures.embed_clips` on int16 `(n,samples)`.
- ✅ Confirmed the int16 trap (Class B/C): `embed_clips` needs `(clip*32767)`-scaled int16, shape
  `(n,samples)` — fed int16 directly, no float rejection. Feats `(216,16,96)`/`(432,16,96)`.
- Head = §6 default DNN (Flatten→Linear(1536,128)→ReLU→LayerNorm(128)→Linear(128,1)→Sigmoid), BCE +
  class-weight, Adam 1e-4, CPU, 40 epochs. **Good held-out accuracy, FPR the softest axis (n=130).**
- Export `torch.onnx opset13 dynamo=False` → `hey_unity.onnx`, in `[batch,16,96]`→`score[batch,1]`,
  **scan PASS — no `If`, no baked ReduceMax**, ops all Sentis-safe.
- **ORT functional check** (fresh clips): POS clearly above threshold · generic NEG
  clearly below · near-miss NEG below threshold (correctly rejected — improved vs Re-run A's
  false-accept, but still the softest axis — demo-grade negatives).
- ⚠ Data limit: demo-grade (no AudioSet/FMA/RIR augmentation). For production robustness use the colab.
- ✅ **Sentis conversion DONE this run** (converter §7 Edge B). Staged the exported head ONNX into the Unity project, imported (0 errors), `Unity_RunCommand` parity on a 3×16×96 f32 fixture (input +
  ORT output as raw bytes): **Sentis fp32 vs ORT maxabs 5.96e-8 (bit-exact); fp16 vs ORT maxabs 4.07e-5
  (near-lossless).** `ModelQuantizer.QuantizeWeights(Float16)` → `ModelWriter.Save` →
  the fp16 head `.sentis` (byte-identical size to the prior run's artifact). Save→reload from
  `.sentis` before running (mandatory). No graph surgery needed — scan was already clean.
### Inference-side integration findings (`sentis-inference` deliverables)
- 🔴 **Class B/C feature trap CONFIRMED + FIXED**: the first classifier (trained on **batch**
  `embed_clips` features, phrase aligned to window-end) scored well BELOW threshold in real streaming
  (openWakeWord's OWN `Model` agreed → not a port bug). Root cause: streaming computes mel per
  1280-chunk and the phrase drifts across the 16-frame window at alignments batch training never saw.
  **Fix = retrain on STREAMING features with sliding-window alignment augmentation** (bundled
  `reference/scripts/openwakeword_train_streaming.py`:
  features via the frozen mel/emb per-chunk exactly as inference; positives = every 16-frame window that
  fully CONTAINS the phrase). Result: strong held-out accuracy; **end-to-end streaming POS well above
  threshold, NEG far below**. ⚠ a near-miss phrase still FALSE-ACCEPTS (demo-grade negatives).
- Front-ends converted to fp16 `.sentis` (mel: EdgeB 3.5e-3 on ~70-magnitude values; embedding:
  EdgeB 2.1e-2 on ~±16). Both imported + available in StreamingAssets.
- **Runtime**: a runner + manager + HUD + editor scene-builder module (runtime contract:
  `sentis-inference/models/openwakeword.md`). Runner = 3-stage streaming (mel→emb→clf),
  `ProcessSamples()` seam (mic + fixture share it), absolute-offset raw ring buffer, ones(76,32)+zeros
  seed with `PrimeChunks=16` suppression, 1.2 s debounce. My classifier is `[1,16,96]→[1,1]` (one score
  per window) → NO ReduceMax needed (that was openWakeWord's per-frame head).
- **Verified in Play mode** (real scene, StreamingAssets .sentis, GPUCompute): POS clip → WAKE,
  NEG → no wake. Direct CPU runner scores match the python reference (parity).
- 🔴 **RunCommand gotchas hit**: (1) `result.Log("{0}",x)` does NOT substitute — pre-interpolate with `$""`.
  (2) The dynamic command runs in namespace `Unity.AI.Assistant.…` where `Unity.AI.Image` SHADOWS
  `UnityEngine.UI.Image` → alias UI types (`using UImage = UnityEngine.UI.Image`). (3) RunCommand
  references Assembly-CSharp (runtime) but NOT Assembly-CSharp-Editor → can't call an Editor-folder
  builder type; either inline the build or `ExecuteMenuItem`. (4) Editor-folder helper named `Image`
  collides with `typeof(Image)` — a compile error there silently blocks the whole editor assembly (menu
  never registers, play mode misbehaves) with the error only showing as a "Log" not "Error" via MCP.
- ⏭ Not run: live human voice (only `say` clips + mic-drain code path), on-device Android (case file
  §5 notes Adreno GPUCompute pins score ~0 → the runner forces CPU on Android).
