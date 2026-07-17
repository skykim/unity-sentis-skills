# Case file: FunctionGemma-270m-it → KO function-calling LoRA — VERIFIED (base fails KO → FT passes the deploy gate)

Fine-tune ON TOP of `gemma3.md` (arch, eager re-export, Gelu-tanh surgery, external-data inlining all
inherited from there — read it first). This file is ONLY the Part-1 fine-tune. Verified:
Unity Sentis(CPU)==ORT, Play-verified in the demo scene, full fn+arg pass on the Korean command set.

## 1. Model / arch
- `google/functiongemma-270m-it` — a gemma-3-270m-it derivative → **inherits gemma3.md arch**
  (18 layers, MQA num_kv_heads=1, head_dim 256, vocab 262144, `gelu_pytorch_tanh`).
- Zero-shot: **solid in English but weak in Korean (measured on the project set)** → the fine-tune target is KO.

## 2. Recipe source
- Function-calling chat template is a CUSTOM Gemma variant with `<start_function_declaration>` /
  `<start_function_call>call:NAME{args}<end_function_call>` / `<start_function_response>` markers and
  `<escape>`-wrapped strings. **Render via the repo's `chat_template.jinja` — never hand-build it.**
- The rendered prompt contains a **literal `<bos>` as text** (not a special token).

## 3. Data schema + shaping
- JSONL rows: `{prompt, completion, fn, user}`.
  - `prompt` = full rendered developer+declarations+user turn ending in `<start_of_turn>model\n`.
  - `completion` = `<start_function_call>call:NAME{args}<end_function_call><start_function_response>`.
  - `fn` = target function name, or **`"__none__"` for out-of-scope negatives**.
- **Completion-only SFT**: tokenize prompt and completion SEPARATELY with `add_special_tokens=False`
  (the `<bos>` is already literal text → adding it again = double-BOS train/inference mismatch),
  labels = `[-100]*len(prompt) + completion_ids` (loss on the call span only).
- Scale: ~569 train / 77 val / 86 held-out. 5 tactical functions (follow/cover/hold/mark/report),
  paraphrase diversity + OOS negatives included.

## 4. Verified fine-tune command
- `AutoModelForCausalLM.from_pretrained(HF, attn_implementation="eager", dtype=torch.float32)` — eager
  is REQUIRED (matches the gemma3.md eager export path; fused attn won't re-export to Sentis).
- LoRA **all-linear**: `target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`,
  r=16, alpha=32, dropout=0.05, `task_type="CAUSAL_LM"`.
- `lr=2e-4`, **5 epochs**, `bs=8`. Manual AdamW loop, grad-clip 1.0. `GRADCKPT=1` env if MPS swaps.
- Merge: `PeftModel.from_pretrained(base, lora_best).merge_and_unload()` → `hf_ko_merged/`, and
  **copy `chat_template.jinja` into the merged dir** (downstream export/tooling needs it).

## 5. Export → `sentis-model-converter`
- Identical to gemma3.md: eager `torch.onnx.export(dynamo=True, opset20)` → `inline_onnx.py`
  → `surgery_gelu.py` (18 Gelu-tanh nodes) → ORT parity → Sentis import.

## 6. Traps hit (by taxonomy class)
- **Class C / B (byte-identity)**: double-BOS if you tokenize the rendered prompt with
  `add_special_tokens=True` — silently trains fine, fails at inference. Fixed via `add_special_tokens=False`.
- **🔴 MPS eval-is-bottleneck** (SKILL.md §3): per-epoch greedy generation over the val set was the
  wall-time sink. `NOEVAL=1` → train-only, save every epoch, defer real eval to
  ORT-parity + the Unity deploy-gate check. `bs=16` falls off the MPS memory cliff (order-of-magnitude slower per batch) → keep `bs=8`.
- Inherits gemma3.md Class A (fused ops), C (Gelu-tanh dropped), D (external-data corrupt read).

## 7. Results — curated deploy gate vs held-out (separated axes)
- **Curated deploy gate** (6 scene commands, scripted check): **base fails most → FT passes ALL** (function-name
  AND argument exact) — the Play-demo GATE, not a generalization number.
- **Held-out separated eval** (86 new phrasings — verdicts: `reference/eval_log.md`): function
  selection went failing→**passing with a large gain**; argument extraction improved but generalizes
  clearly worse; **OOS rejection REGRESSED hard (a v3 "more negatives" retrain didn't fix it in a
  single run — OOS axis is seed-noise-sized, eval_log.md) → runtime gate required**.
- ~500-example LoRA, 1 epoch already lifted it from failing to passing (a few more used for margin).
- Verified Unity Sentis(CPU) argmax == ORT bit-exact; Play-verified live in the demo scene.

## v2 — argument-heavy "site" function set (VERIFIED Unity Sentis f16: ALL functions + ALL arg types pass)
Redesigned so FunctionGemma clearly BEATS an intent classifier (E5): the value is in the ARGUMENTS.
- **Function set**: `advance(bearing:int 1-12, distance:int m)` [NUMERIC], `set_formation(formation: line|wedge|column)` [ENUM],
  `mark_target(description: free text)` [OPEN-VOCAB], `follow_player()/hold_position()/report_situation()` [no-arg], + OOS.
- **Arg rendering** (chat_template): numeric = bare (`bearing:3,distance:20`); enum/free-text = `<escape>val<escape>`.
  C# ParseCall handles all three (strip `<escape>`, split on `,`/`:`) → keep free-text descriptions comma/colon-free.
- **Data**: scripted generation → 698 uniq (advance 186 / mark_target 149 / OOS 105 /
  set_formation 92 / hold 62 / follow 55 / report 49). Light aug (prefix/suffix) so no-arg reps don't dedup to 1.
- **Dev block**: dumped from Python (fixture-dump script, TOOLS/DEV updated) → deployed as a
  TextAsset next to the module. 🔴 **STRIP the leading literal `<bos>`** the template emits
  (C# tokenizer Encode adds `<bos>` itself → a `<bos>` in the file = double-BOS train/inference mismatch).
- **Fine-tune**: LoRA all-linear, **EPOCHS=2, BS=4, GRADCKPT=1, NOEVAL=1**.
- 🔴 **Swap-thrash rule (MPS)**: an abnormally slow epoch at LOW CPU% = swap thrash, not compute —
  check `vm.swapusage`/free RAM FIRST, before blaming the model. Fix = **GRADCKPT=1** (gradient
  checkpointing: ~30% extra compute for a large activation-memory drop) + smaller batch + close the
  Unity editor (verified a massive epoch-time recovery on a 32 GB Mac).
- **Export**: same pipeline as v1 (TOOLS/DEV/CMDS updated to check function AND args).
  dynamo opset20 → inline → Gelu-tanh surgery 18/18 → **ORT parity: ALL commands pass (fn + args)**. Deploy the inlined `functiongemma.onnx`.
- **Deploy+verify**: Unity `ModelQuantizer.QuantizeWeights(Float16)` → the f16 `.sentis`.
  The deploy-gate check on the f16 `.sentis` → **ALL PASS: every function name and all three argument types (numeric / enum / free-text) exact.**
- Point proven: FG extracts numeric/enum/free-text arg VALUES; E5 (nearest-centroid) can only pick a label → this is FG's raison d'être.
