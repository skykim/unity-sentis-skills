# Case file: Qwen3-0.6B — used AS-IS (stock chat model; no fine-tune in this project)

**Status: NOT fine-tuned.** Deployed as the stock chat model. **Apache-2.0 — fine-tuned
derivatives ARE commercially shippable** (unlike the Apple-licensed families). Conversion +
runtime verified (`sentis-model-converter/reference/verified_exports.md`,
`sentis-inference/models/qwen3.md`).

## If a narrow KO task fine-tune is needed (⚠ UNVERIFIED here — follow the general procedure)
- Same family/procedure as the VERIFIED `functiongemma.md` / `gemma3.md` case files: LoRA,
  completion-only labels (prompt tokens masked to -100), tiny narrow dataset with paraphrase
  diversity + OOS negatives, very few epochs.
- **Template byte-identity is THE contract**: render via `tokenizer.apply_chat_template`
  (`enable_thinking=False` for a non-thinking deploy) and assert trained bytes == the C#
  prompt-builder bytes (`sentis-inference` "CHAT SLM prompt formatting" holds the verified string).
- 🔴 Name trap (scout): fine-tune the CHAT model (`Qwen3-0.6B`), not `-Base` — check for
  `chat_template.jinja`.
- Handoff: merged checkpoint → `sentis-model-converter` (verified export incantation exists:
  optimum + manual uniform-f16); re-run the export + parity gate on the FT weights, and note the
  existing runtime constraints (CPU backend; GPUCompute crashed on this model).
