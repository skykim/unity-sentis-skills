# VERIFIED: FunctionGemma-270m-it (function-calling SLM) — Sentis end-to-end PASS

> Part of the `sentis-inference` skill. Read together with the core SKILL.md facts.

Same arch as gemma-3-270m (`Gemma3ForCausalLM`: 18L, MQA kv=1, head_dim 256, vocab 262144, gelu_pytorch_tanh).
Self-exported eager (dynamo opset20) + Gelu-tanh surgery + **inline weights** → Sentis greedy is **bit-exact to
ORT** ("The capital of France is Paris.").
- Runtime recipe identical to Gemma (`models/gemma3.md`: manual KV, zero-length-past prefill, argmax last,
  built-in tokenizer, stop on EOS(1)/`<end_of_turn>`(106)). `input_ids` as `Tensor<int>` (Sentis maps ONNX
  int64→int32, verified).
- This export used an **explicit 4D additive causal mask** input (`mask_full`/`mask_sliding`, `0`/`-1e9`) instead
  of the 2D `attention_mask` — optional (in-graph mask also works once weights are inline); it just removes the
  bool mask-build ops. Build `(1,1,q,kv)` with `mask[q,k] = k>pastLen+q ? -1e9 : 0`.
- FunctionGemma is function-calling-specialized (not a chat model); for real tool-calls use its function-call
  prompt format. The ORT-parity unit test is tokenizer/format-independent (compares greedy ids on fixed input).
- **VERIFIED Korean tool-calling: base fails most → fine-tuned passes ALL** of the curated deploy set (Sentis CPU == ORT,
  incl. arg extraction). A ~500-example narrow LoRA fine-tune (see `sentis-training-pipeline` §3 + its
  `reference/models/functiongemma.md` case file) makes the
  deployed Sentis model emit the right `call:NAME{…}` for every scene command, e.g. `오른쪽 엄폐물로 가` →
  `move_to_cover{direction:right}` (slot filled). ⚠ The honest generalization numbers are the HELD-OUT
  separated eval in `sentis-training-pipeline` `reference/eval_log.md` (selection passes strongly, argument
  extraction weaker, OOS rejection REGRESSED hard) — quote those verdicts, not the curated deploy gate.
- **Runtime function-call recipe (the runner's `GenerateCall` path):**
  1. **Prompt builder** = the EXACT developer block (system + all tool `<start_function_declaration>…` blocks,
     stored as a TextAsset dumped from Python so it's byte-identical to training) + `<start_of_turn>user\n{cmd}<end_of_turn>\n<start_of_turn>model\n`. Encode with the built-in tokenizer; the Gemma
     `tokenizer.json` post-processor prepends `<bos>`=2 — assert `ids[0]==2` and prepend if the parser skipped it.
  2. **Stop tokens = EOS(1) / `<end_of_turn>`(106) / `<start_function_response>`(50).** 50 fires right after a call,
     so the model halts immediately — add it to the greedy-loop stop set (harmless for the plain-text unit test).
  3. **Parser:** decode WITHOUT skipping specials, then read `call:` + `[a-z_]+` name and `{…}`; split args on `,`,
     each `key:<escape>val<escape>` → strip `<escape>`. No-call output (out-of-scope) → fall back to E5/deterministic.
     ⚠ **This fallback only covers UNDER-firing (no call). OVER-firing — a call emitted on chit-chat/noise —
     BYPASSES it** (fine-tuning made this WORSE — OOS rejection regressed hard, see `sentis-training-pipeline`
     separated eval). Gate with a function whitelist + push-to-talk scripted commands on stage, or add an
     explicit confidence/OOS check before executing the call.
  - Args are `<escape>…<escape>`-wrapped (Gemini-style), NOT JSON-quoted. An editor verification script exercises the
    whole path (tokenizer→prompt→KV decode→parser) on 6 Korean utterances (5 commands + a direction-arg
    variant) = the deploy-time gate.
  4. **KV prefix cache (optional, big TTFT win):** the developer block is FIXED, so prefill it ONCE in `Warmup()`,
     cache its per-layer present KV, and per command feed ONLY the encoded user turn with `past=prefixKV, pastLen=prefixLen`.
     Bit-exact (purely causal). **FIRST verify the tokenizer seam:** `Encode(dev)+Encode(userTurn, bos-stripped) ==
     Encode(dev+userTurn)` (strip the suffix's auto-`<bos>`; split on the `<end_of_turn>\n` boundary). Toggle it for A/B + fallback. See `reference/optimization-rules.md` §5½.
  5. **Non-blocking decode:** a coroutine (`GenerateCallRoutine`) decodes one token/frame (`yield return null`) so the
     app never freezes on a multi-second generation; write the resolved command to shared state only when decoding FINISHES
     (the prior command keeps executing while it "thinks"). Keep the sync `GenerateCall` for unit tests. See `reference/optimization-rules.md` §5¾.
