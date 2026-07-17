# VERIFIED: Whisper-tiny (multilingual STT) — Sentis end-to-end PASS

> Part of the `sentis-inference` skill. Read together with the core SKILL.md facts.

Self-exported `openai/whisper-tiny` → 4 ONNX, all import with **0 unsupported ops**; full
Unity pipeline transcribes a reference clip IDENTICALLY to the Python onnxruntime pipeline.
whisper-tiny = **4 decoder layers, 6 heads, head_dim 64**.
- **4 Sentis models + I/O** (confirmed via `model.inputs/outputs`):
  - logmel: `audioInput(1,480000)` → `log_mel(1,80,3000)`
  - encoder: `input_features(1,80,3000)` → `last_hidden_state(1,1500,384)`
  - decoder (1st pass): `input_ids`, `encoder_hidden_states(1,_,384)` → `logits(1,_,51865)` + **16 present KV** (`present.{0..3}.{decoder,encoder}.{key,value}`)
  - decoder_with_past (loop): `input_ids(1,1)` + **16 past KV** (`past_key_values.{0..3}.{decoder,encoder}.{key,value}`) → `logits(1,1,51865)` + **8 present** (`present.{0..3}.decoder.{key,value}` only)
- **Manual KV cache** (Sentis has none): from the 1st pass, hold the 4 **encoder** key/value tensors
  CONSTANT for the whole loop; only the 4 **decoder** key/value tensors grow each step. After
  each `Schedule`, `ReadbackAndClone()` the present decoder KV to own them (the PeekOutput view
  dies on next Schedule), Dispose the old, feed encoder KV unchanged. Use `SetInput(name, tensor)`
  + `Schedule()` (17/9 inputs — don't rely on positional order).
- **Greedy decode**: forced prefix `[SOT 50258, lang, TRANSCRIBE 50359, NO_TIMESTAMPS 50363]`;
  Korean lang token = **50264** (en=50259). Loop argmax over last position until **EOT 50257**.
  Suppress all token ids **≥ 50258** (langs/tasks/timestamps) so text + EOT win.
- Tokenizer = built-in (SKILL.md "Tokenization"): `tok.Decode(generatedIds)` yields clean text (Korean round-trip verified).
- Audio input: pad/truncate mono-16kHz PCM to 480000 (30 s) into `Tensor<float>(1,480000)`.
- Export/import gotchas live in `sentis-model-converter` (`reference/verified_exports.md` whisper-tiny:
  log-mel via native `Functional.STFT` — 2.4+, verified — or Conv1d DFT-basis; `If`-folding; unmerged decoder).
- Long audio / streaming: see `reference/optimization-rules.md` §7 (`TranscribeStream`, >30 s truncation fix).
