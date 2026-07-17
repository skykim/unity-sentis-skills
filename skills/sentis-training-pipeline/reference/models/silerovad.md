# Case file: Silero-VAD — used AS-IS (vendor training code not public)

**Status: NOT fine-tuned — silero-vad ships trained jit/onnx only; no training recipe exists to
mine.** Verified as-is on real speech SEQUENCES in `sentis-inference/models/silerovad.md`; export
recipe in `sentis-model-converter/reference/verified_exports.md` (the 576=64-context trap).

- **Domain adaptation happens at RUNTIME, not training**: speech-probability threshold,
  min-speech / min-silence windows, debounce. Tune them on target-domain clips with a held-out
  set, and report the axes SEPARATELY (missed-speech vs false-trigger — SKILL.md "Separated eval").
- If a *trainable* VAD is truly required → switch family: train a tiny classifier head on frozen
  audio-embedding front-ends (the openWakeWord pattern — verified, see `openwakeword.md`) with
  speech/non-speech labels.
