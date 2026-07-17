# Case file: FastVLM-0.5B — used AS-IS (fine-tune pointless under its license)

**Status: NOT fine-tuned, deliberately.** Weights are `apple-amlr` (non-commercial research only);
fine-tuned derivatives inherit the terms → no commercial ship regardless of training effort.
Reproduction + runtime verified (`sentis-inference/models/fastvlm.md`; conversion =
custom-converter path in `sentis-model-converter`).

- A research-only adaptation would be LLaVA-style visual-instruction SFT (vision encoder frozen,
  tune the Qwen2 decoder + projector) — heavy, pre-bake class (SKILL.md §3), ⚠ UNVERIFIED here;
  any new weights must re-run the custom-converter export + triple-parity gate.
- Need a shippable VLM → re-run `sentis-model-scout` for a permissive-license candidate FIRST —
  scout Q2 kills this family for commercial use before any data work.
