# Case file: Supertonic-3 (flow-matching TTS) — used AS-IS (no public training path)

**Status: NOT fine-tuned — and not fine-tunable from the public repo.** `Supertone/supertonic-3`
ships inference ONNX (4 graphs) + voice styles only; no training code/recipe is released.
Verified as-is end-to-end in `sentis-inference/models/supertonic.md`.

- **Voice changes = style vectors, not weights**: a voice is a JSON pair
  (`style_ttl[1,50,256]` + `style_dp[1,8,16]`) loaded as tensors — swap styles at runtime;
  no training involved. There is nothing for this skill to train.
- Need a genuinely new voice/language beyond the shipped styles → use a family with a released
  training pipeline (**Piper/VITS — fully verified here, see `piper.md`**) instead of fighting a
  closed one.
- License: check the repo's model terms for commercial voice use before shipping (scout Q2 —
  re-check per repo; weights terms can differ from code).
