# Case file: whisper-tiny → Korean LoRA — VERIFIED (real-human KO WER substantially improved)

VERIFIED end-to-end in this project: PEFT-LoRA fine-tune → merge → optimum re-export (unmerged) →
Sentis import, real-human Korean recognition improved.

## 1. Model / arch
- `openai/whisper-tiny`, seq2seq encoder-decoder. Log-mel front-end (80 mel) + encoder + decoder.
- KV cache handled by optimum export as separate encoder/decoder/decoder_with_past graphs.

## 2. Recipe source
- HF Transformers + PEFT-LoRA. `WhisperProcessor.from_pretrained(MODEL, language="korean",
  task="transcribe")` owns BOTH the feature extractor (log-mel) and the tokenizer — the recipe is the
  processor, do NOT hand-build mel filters for training.
- `preprocessor_config.json` → **16 kHz** fixed sample rate.

## 3. Data schema + shaping (`Bingsu/zeroth-korean`)
- Pairs: audio (resampled to 16 kHz) + transcript text.
- **datasets 5.0 gotcha**: `b["audio"]` is a **torchcodec `AudioDecoder`**, NOT the old
  `{array, sampling_rate}` dict. Pull samples via `a.get_all_samples()` → `.data` (tensor) →
  `.mean(0)` if stereo → `.numpy()`. Sample rate from `s.sample_rate`.
- `cast_column("audio", Audio(sampling_rate=16000))` to force resample before `prep`.
- Features: `proc.feature_extractor(arr, sampling_rate=16000).input_features[0]`.
- Labels: `proc.tokenizer(text).input_ids`; pad-mask to `-100`; **strip the leading BOS** if every
  row starts with `bos_token_id` (`labels = labels[:,1:]`) — Seq2SeqTrainer re-adds it.

## 4. Verified fine-tune command
- Reset generation constraints on the base model BEFORE wrapping:
  `config.forced_decoder_ids=None`, `config.suppress_tokens=[]`, `generation_config.language="korean"`,
  `generation_config.task="transcribe"`, `generation_config.forced_decoder_ids=None`.
- LoRA on **attention `q_proj`/`v_proj` only**, r=16, alpha=32, dropout=0.05, bias="none".
- `Seq2SeqTrainer` + `Seq2SeqTrainingArguments(predict_with_generate=True, generation_max_length=225,
  learning_rate=1e-3, warmup_steps=50, num_train_epochs=2, per_device_train_batch_size=16, fp16=False,
  bf16=False)` — **fp32 on MPS** (no fp16/bf16 on Apple).
- Custom collator pads features and labels separately (feature_extractor.pad / tokenizer.pad).
- Merge: `PeftModel.from_pretrained(base, adapter).merge_and_unload()` → `ft_ko_merged/` (plain HF dir).

## 5. Export → `sentis-model-converter`
- `optimum.exporters.onnx.main_export(MERGED, task="automatic-speech-recognition-with-past",
  opset=18, no_post_process=True, monolith=False)`.
- **`no_post_process=True` is mandatory** → keeps encoder/decoder/decoder_with_past **UNMERGED** so no
  `If` op (Sentis 2.6 unsupported). opset 18 (whisper min; ≤25 for Sentis). Weights inline per-graph.
- Log-mel front-end is unchanged by fine-tuning → **reuse the existing `whisper_logmel.onnx`** in Unity;
  only encoder/decoder graphs change. (Sentis 2.6 DOES support STFT/DFT natively — see the
  `sentis-stft-supported` memory; the project's log-mel matches WhisperFeatureExtractor to ~4.2e-4.)

## 6. Traps hit (by taxonomy class)
- **torchcodec AudioDecoder API** (datasets 5.0) — not a Sentis trap but silently breaks data prep.
- **Double-BOS in labels** — strip leading BOS or WER computation and training drift.
- **`If` op** if you let optimum post-process/merge the decoder → `no_post_process=True` avoids it.
- **🔴 MPS**: fp32 only; `predict_with_generate` eval is slow → keep eval subset small (EVALN~150).

## 7. Results
- **WER substantially improved** on real-human `zeroth-korean` held-out (measured before/after — re-run the eval for current numbers).
- ~2 epochs LoRA sufficed. Re-exported FT ONNX Sentis-verified; deployed md5 ≠ base backup.
- Note: whisper-tiny KO is inherently shaky on short commands (model-size limit, not the fine-tune);
  a base-vs-FT STT A/B MUST use REAL human audio — TTS-synth gives both base & FT identical
  OOD garbage and makes the fine-tune look useless.
