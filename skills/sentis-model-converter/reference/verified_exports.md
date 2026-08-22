# Verified export incantations (conversion-side distillation of the model case files)

> Full dossiers (fine-tune recipes, eval numbers, C# side): `sentis-training-pipeline/
> reference/models/<model>.md` and `sentis-inference/models/`. This file keeps ONLY what the
> converter needs: exact flags, the traps hit, and the parity numbers that prove the path.
> Add a new model here when its conversion is verified; pin each entry to the package/tool
> versions it was verified on (not dates).

## gemma-3-270m(-it) / FunctionGemma — decoder-only SLM, KV-cache I/O (verified; Sentis 2.6.1)

- Arch constants (needed for the wrapper + C#): 18 layers, num_kv_heads=1 (MQA),
  head_dim 256, vocab 262144. fp32 fits the 2 GB inline cap; f16 for mobile.
- **Do NOT use the prebuilt `onnx-community/*-ONNX`** (GroupQueryAttention ×18 +
  SimplifiedLayerNormalization ×109 — trap A). No optimum config exists for gemma3 → torch path.
- Export: eager wrapper, `dynamo=True`, opset 20, `dynamic_shapes` (NOT `dynamic_axes`);
  `*past_flat` varargs → shapes `({0:DYN,1:DYN},{0:DYN,1:DYN}, tuple-of-2N {0:DYN,2:DYN})`;
  feed explicit 4D masks (`mask_full`/`mask_sliding`) via the wrapper.
  (`dynamo=False` crashes on transformers 4.5x vmap mask creation.)
- Then: `inline_onnx.py` (trap D — sidecar read corruptly) → `surgery_gelu.py` (trap C —
  `gelu_pytorch_tanh`, 18 nodes) → ORT parity: **bit-exact argmax/logits**.

## whisper-tiny — seq2seq STT, unmerged decoders (verified, end-to-end PASS)

- `pip install optimum optimum-onnx` (2.x package split!), then:
  ```python
  main_export("openai/whisper-tiny", out, task="automatic-speech-recognition-with-past",
              opset=18, no_post_process=True, monolith=False)
  ```
  → `encoder_model` / `decoder_model` / `decoder_with_past_model`, weights inline, 0 unsupported
  ops. NO merged decoder (trap B: `If`).
- Log-mel preprocessing is NOT exported (trap F) — build a 4th graph. Constants: n_fft=400,
  hop=160, n_mels=80, sr=16k, 30 s=480000 samples → `(1,80,3000)`; `mel_filters` from
  `WhisperFeatureExtractor`. Two verified paths:
  - **A. native STFT** (Sentis ≥2.4): reflect Pad → STFT → `re²+im²` → mel MatMul →
    clip/log10/max/scale. Parity ≈ 4.2e-4. ⚠ **`onesided=true` throws** (windowedDFTMatrix
    shape assert) → `onesided=false` + slice first 201 bins.
  - **B. Conv1d with fixed DFT basis** (no STFT op). Parity ≈ 2e-5.
  - Either way: reflect-`Pad`/`torch.stft` exports inject `If` → fold at fixed shape:
    `onnxsim.simplify(..., overwrite_input_shapes={"audioInput":[1,480000]})`
    (= `gs_surgery.py fix-shape --set audioInput=1x480000 --simplify`).

## YOLOv8 family — CNN detector (verified)

- `model.export(format="onnx", opset=12)` — explicit opset, **`dynamic=False`**
  (dynamic → axis-index errors on import), **`nms=False`** (trap E: `nms=True` bakes NMS with
  a batch>1 bug — only batch 0 populated). NMS at runtime: `Functional.NMS` /
  `Functional.Vision.Detection` (see Unity's `unity/sentis-YOLOv8n` for the reference setup).

## BERT-class encoders (e5 etc.)

- Legacy exporter (`dynamo=False`) works and is simpler; bake pooling + normalize into the
  export wrapper so C# gets the final embedding directly.

## Stateful RNN/LSTM streaming (Silero-VAD pattern) — VERIFIED

- Rewrite the torch wrapper: recurrent h/c state = explicit inputs AND outputs (skill §4c);
  C# carries state across frames. LSTM op itself IS supported (CPU/GPUCompute); GRU/RNN are not.
- **Silero-VAD v5 verified recipe:** the shipped `silero_vad.onnx` is torch.jit-scripted → 25 `If`s
  (a top-level `Equal(sr,16000)→If` sample-rate switch with the whole body duplicated for 8k/16k, plus
  shape-`If`s). Don't fight it. Instead load `silero_vad.jit`, take the **`_model` submodule** (16k;
  `_model_8k` = 8k), and export it:
  ```python
  m = torch.jit.load('silero_vad.jit'); sub = m._model
  x = torch.randn(1, 576)*0.1; state = torch.zeros(2,1,128)          # 576 — see context note below
  torch.onnx.export(torch.jit.trace(sub,(x,state)), (x,state), 'vad.onnx',
      input_names=['input','state'], output_names=['output','stateN'], opset_version=16, dynamo=False)
  from onnxsim import simplify                                        # folds the shape-If tree at fixed shapes
  ms,_ = simplify(onnx.load('vad.onnx'), overwrite_input_shapes={'input':[1,576],'state':[2,1,128]})
  ```
  → clean graph (0 `If`), Conv+LSTM+Sigmoid, opset 16. Edge A parity 1.9e-9; speech clip reads ~1.
- 🔴 **THE 576 CONTEXT TRAP (cost hours, twice-nearly).** The model input is **576 = 64-sample context
  (last 64 samples of the previous hop) ++ 512 new**, NOT 512. The full model `m(x,sr)` maintains that
  64-sample context internally; `_model` alone does not. Exporting/driving at 512 imports clean and
  passes SINGLE-FRAME parity (Δ<1e-8) but reads ~0 on real speech (while the FULL model `m(x,16000)`
  reads ~1). C# must keep a 64-sample context ring + zero it on reset; hop stays 512.
- **Runtime I/O contract** (→ sentis-inference): `input[1,576]`, `state[2,1,128]` → `output[1,1]`,
  `stateN[2,1,128]`. CPU backend (decisively faster than GPUCompute for this tiny per-frame graph). Also: many
  devices (macOS built-in mic) can't record 16 kHz (caps min 44100) and MIS-report `clip.frequency=16000`
  while capturing native rate → request a supported rate and resample to 16 kHz.
- **Acceptance test MUST be a real speech SEQUENCE vs the FULL model**, never a one-frame fixture vs the
  submodule — that is exactly what hid the 576 bug.

## Piper (VITS) TTS — baked-noise ONNX export (verified; Sentis 2.6.1, torch 2.6.0)

- Arch: VITS acoustic model (`piper1-gpl`). I/O: `input[1,phonemes]` int + `input_lengths[1]` int +
  `scales[3]` float (noise_scale, length_scale, noise_scale_w) → `output[1,1,1,time]` waveform @22050.
- **RandomNormalLike (×2: SDP-reverse `models.py:111`, flow `z_p` `models.py:720`) must be BAKED, not
  left stochastic, not zeroed** (zeroing → `Sub(X,X)=0` → buzzy). Fix = monkeypatch `torch.randn`/
  `torch.randn_like` during BOTH the fixture forward AND `torch.onnx.export` to return slices of ONE
  fixed standard-normal pool `_BUF[1,256,4096]` (`_BUF[:1,:c,:t]`) → baked as a graph constant + Slice
  to dynamic T. Same pool on both sides ⇒ parity holds.
- Export: vendor `infer_forward` path, `opset_version=15`, dynamic_axes on phonemes/time. Result:
  **RandomNormalLike=0, scan PASS, single inline file (no sidecar), imports 0 errors.**
- **Triple-parity (fixture = espeak-ko "안녕하세요 반갑습니다", 69 ids):** Edge A torch==ORT
  **6.03e-05**; Edge B ORT==Sentis(CPU) **1.27e-05**; audio range matches (~2.27 s, non-silent). ✅
  (⚠ Sentis CPU backend logs a benign Burst "not a known entry point" warning for a generic CopyJob —
  execution still completes correctly.)
- Runtime I/O contract (→ sentis-inference): feed `Tensor<int>` for input/input_lengths (ONNX int64 →
  Sentis Int), `Tensor<float>(3)` scales; phonemes via espeak-ko G2P + `phonemes_to_ids` (BOS,PAD,
  phoneme+PAD,EOS intersperse) with the trained `config.json` phoneme_id_map.

## Qwen3-0.6B (decoder-only SLM, KV-cache) — optimum + MANUAL uniform f16 (verified on 2.6.1)

Qwen3ForCausalLM, 28 layers, GQA 16/8, head_dim 128, RoPE θ=1e6, RMSNorm, tied embeds, Apache-2.0.
Reproducible as ONE one-shot script: export → torch fixture → f16 downcast.

- **Export**: `optimum.exporters.onnx.main_export(repo, out, task="text-generation-with-past",
  opset=18, monolith=False, no_post_process=True)`. Decoder-only ⇒ single clean `model.onnx`
  (all default-domain, NO `If`/`Loop`, NO com.microsoft). fp32 external data is over the
  2 GB inline cap so f16 is mandatory. (optimum 2.x: install BOTH `optimum` + `optimum-onnx`;
  it pins transformers to 4.5x — note it may downgrade a newer transformers and break unrelated
  pkgs like rfdetr.)
- **f16 downcast — onnxconverter-common FAILS here** (RMSNorm's internal `.to(float32)` leaves
  fp32 Cast islands → mixed-type Adds even ORT rejects). FIX = **manual uniform fp16**: every float
  initializer/Constant → fp16, every `Cast to=FLOAT` → FLOAT16, every value_info/graph-io float →
  fp16 (int ids untouched). Mixed-type-impossible by construction. Verified counts: init=311,
  const=482, cast→f16=232, io/value_info=113 → **single inline file < 2 GB.**
- **Triple-parity**: Edge A torch==ORT (fp32 graph) **max|Δ|=1.09e-04**, next-token " Paris"
  + top-5 identical. ⚠ ORT-CPU CANNOT run the uniform-f16 graph (buggy InsertCastTransformer /
  SimplifiedLayerNormFusion) → **Sentis is the f16 executor for Edge B** (prev-verified 4.2e-3,
  token 12095). For Edge A, cast the int inputs to int64 (optimum declares ids int64; Sentis imports
  them as int32).
- **I/O contract** (→ sentis-inference): 59 in / 57 out, order `input_ids, attention_mask,
  position_ids, past_key_values.{0..27}.{key,value}` → `logits[1,S,151936], present.{0..27}.*`.
  Feed `Tensor<int>` for the 3 id inputs (int64→int32 on import), `Tensor<float>` for KV
  `[1,8,past,128]` (Sentis upcasts f16→fp32 ⇒ the serialized .sentis roughly doubles). position_ids IS an input
  (prefill 0..S-1, decode single [pastLen]); attention_mask length = past+cur all-ones.
- ⚠ **GPUCompute CRASHED the editor** (Metal, f16). **CPU backend only** until investigated.
  Runtime `ModelQuantizer.QuantizeWeights(Float16)` also crashed on this model → f16-quant on a
  build machine, not in-editor.

## RF-DETR Nano — vendor exporter (verified; Sentis 2.6, opset 17)

- Export: `RFDETRNano(pretrain_weights="checkpoint_best_ema.pth").export(output_dir=...,
  opset_version=17, shape=(384,384), batch_size=1, dynamic_batch=False, format="onnx")` →
  `rfdetr-nano.onnx` fp32, well under the 2 GB inline cap. Do NOT quantize at export
  (Sentis runtime does Float16/Uint8). Re-scan = PASS.
- Graph: 2× GridSample (deformable attn — Sentis-supported all backends) + TopK/GatherElements
  (CPU/GPUCompute only, NOT GPUPixel); no If/Loop/Scan, no com.microsoft, NMS-free.
- Triple-parity (fixture = 1 real frame, anchored on torch `pred_boxes`/`pred_logits`): Edge A
  torch==ORT 1.8e-4; Edge B 0-error import, functionally identical on the fired detection
  (box/prob diff <1e-6). ⚠ Judge DETR Edge B on DECODED detections, not raw-tensor maxabs —
  the ~299 no-object background queries diverge freely and that maxabs is meaningless.
- Full dossier: `sentis-training-pipeline/reference/models/rf-detr.md`.

## Anti-patterns catalog (all verified failures)

- Prebuilt ORT-optimized / transformers.js ONNX → trap A; re-export from the original repo.
- `decoder_model_merged` → trap B (`If`).
- fp32 > 2 GB single file → cannot inline (protobuf); f16 first (2.4 GB fail / 1.4 GB OK).
- Sidecar `.onnx.data` shipped to Sentis → trap D (0-error import, corrupt weights; isolated on
  2.6.1 via same-graph inline A/B + forced-reimport control — converter SKILL §5).
- INT8/INT4/AWQ ONNX (QLinear*/MatMulInteger) → unimportable, ever; quantize at Sentis runtime.
- Olive ORT-fusion passes → re-introduce `com.microsoft` ops.
- `Gelu(approximate='tanh')` left in graph → trap C (attribute silently ignored).
- Exporting a stateful model's inner submodule WITHOUT its per-step context/overlap window (Silero-VAD:
  needs 576 = 64 context + 512, not 512) → imports clean, single-frame parity passes, but dead on real
  input. Verify with a real SEQUENCE vs the FULL model. See "Stateful RNN/LSTM streaming" above.

## SmolLM2-135M / Falcon-H1-0.5B / LFM2-350M — no-cache fixed-length forward (verified; Sentis 2.6.1)
Small multilingual-FC candidate sweep. All three exported as a **no-cache forward** (`use_cache=False`,
fixed L=64) via the SAME wrapper — `forward(input_ids[1,L], mask4d[1,1,L,L]) -> logits`,
`attn_implementation="eager"`, explicit 4D additive causal mask input (bypasses the transformers-4.5x
vmap mask crash), `torch.onnx.export(dynamo=False, opset=20)`. Scripts: `export/export_nocache.py`
(+ `postprocess.py` for perm-fix / uniform-f16). Triple-parity all PASS (edge-A torch vs ORT fp32;
edge-B Sentis argmax == torch argmax, token-exact):
- **SmolLM2-135M (LlamaForCausalLM)**: dense decoder, trivial. fp32 ONNX 652 MB (<2 GB → import as-is,
  no f16). Edge-A 1.8e-4.
- **Falcon-H1-0.5B (FalconH1ForCausalLM, Transformer+Mamba2)**: 🔴 **THE SSM "reject" is only for
  cache-decode** — the no-cache naive path exported with **ZERO Loop/Scan/If/RotaryEmbedding/Attention**
  (all default-domain: Mamba2 → cumsum/segment_sum/matmul; RoPE/attn decomposed by eager). Gotchas:
  legacy exporter emitted **36 negative Transpose perms** (ORT+Sentis reject → normalize, taxonomy H);
  fp32 = 2.09 GB > 2 GB cap → **manual uniform f16 → 1.05 GB** (onnxconverter-common breaks on RMSNorm;
  ORT-CPU can't run uniform-f16 → Sentis is the f16 executor, edge-B only). Edge-A (fp32) 5.6e-4.
- **LFM2-350M (Lfm2ForCausalLM, gated short-conv hybrid)**: gated convs export as `Conv` (supported);
  no Loop/Scan, no negative perms. fp32 1.69 GB (<2 GB → import as-is). Edge-A 2.2e-4.
- ⚠ **Perf reality (measurements §24):** no-cache = no KV reuse → per-command decode is one full
  re-forward PER token, and the naive SSM path pays a steep general-runtime tax (no fused
  selective-scan kernel). This path is for short single forwards, not long generation; for dense/gated
  models (SmolLM2/LFM2) use their real KV-cache export for generation instead.
