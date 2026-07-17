# VERIFIED: Supertonic-3 (multilingual TTS) — Sentis end-to-end PASS

> Part of the `sentis-inference` skill. Read together with the core SKILL.md facts.

OFFICIAL `Supertone/supertonic-3` ONNX (4 models, fp32), self-imported → **0 unsupported ops**;
full Unity pipeline synthesizes Korean speech matching the official onnxruntime pipeline (same
sample count/duration; amplitude within RNG-noise variance).
- **No GroupNormalization** in the official v3 (the documented GroupNorm trap was an older/v2
  issue). Only benign warning: `LayerNormalization axis` defaulted to [-1] — and the ONNX axis
  is **already -1**, so it's numerically harmless. **No graph surgery needed.**
- 4 models + Sentis I/O: `duration_predictor`(text_ids,style_dp(1,8,16),text_mask→duration) ·
  `text_encoder`(+style_ttl(1,50,256)→text_emb(1,256,T)) · `vector_estimator`(noisy_latent(1,144,L),
  text_emb,style_ttl,latent_mask(1,1,L),text_mask,current_step(1),total_step(1)→denoised_latent) ·
  `vocoder`(latent(1,144,L)→wav_tts). **Flow-matching**: loop vector_estimator `total_step` times,
  feeding `denoised_latent` back as `noisy_latent`, `current_step`=0..N-1. Then vocoder once.
- Latent dims from `tts.json`: latentChannels = `ttl.latent_dim`(24) × `ttl.chunk_compress_factor`(6)
  = **144**; chunkSize = `ae.base_chunk_size`(512) × ccf(6) = 3072; **sampleRate = `ae.sample_rate` = 44100**.
  latentLength = ceil(max(duration)·sr / chunkSize). Initial noisy_latent = N(0,1) masked by active frames.
- **No tokenizer model** — text → ids via `unicode_indexer.json` (array indexed by codepoint).
  Text must be **NFKD-normalized** (`string.Normalize(NormalizationForm.FormKD)`) so Korean syllables
  decompose to conjoining jamo that the indexer covers (precomposed 가/U+AC00 → -1; jamo → valid).
  Wrap text as `<lang>...</lang>` (e.g. `<ko>`). text_ids = `Tensor<int>(1,L)`, text_mask = ones `(1,1,L)`.
- Voice style JSON = `style_ttl`(dims 1,50,256)+`style_dp`(dims 1,8,16), each with flat `data`; load as `Tensor<float>`.
- Use `SetInput(name,tensor)` + `Schedule()` (multi-input); read each output with `PeekOutput(name).ReadbackAndClone().DownloadToArray()`.
