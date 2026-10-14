# Optimization decision rules (verified in this project)

> Detailed rules behind the compact "Make it fast" section in SKILL.md. Section numbers
> (§1–§8) are preserved from the retired `sentis-optimization` skill so older citations
> still resolve. **The measured evidence (qualitative verdicts / cost shares — no numbers)
> lives in `sentis-profiling` `reference/measurements.md`** (env: Apple M1 Pro,
> Unity editor, GPUCompute) — cite it as evidence, never as universal constants; re-measure on target. §0 (baselines) and
> §2 (how to measure) also moved to `sentis-profiling`.
> The rule that matters: **profile before you optimize; several "obvious" wins lost here.**

## §1. WARMUP — always do this (biggest, easiest win)
The FIRST inference after loading a model is **several times slower** than steady state (shader
compilation + buffer allocation on first Schedule); measured examples in measurements §1.
- **Add a `Warmup()` to every inference component** and call it at load / on a loading
  screen — ONE dummy pass (silence / "." / 1 token) so the first *real* call is warm:
  ```csharp
  public void Warmup() { if (!EnsureReady()) return; Transcribe(new float[16000]); } // dummy pass
  ```
- Warmup pays the whole cold cost up front (can be seconds incl. model load) — hide it behind
  loading, never on the first user interaction.
- Lazy-init (`EnsureReady()`) ≠ warmup: loading the ModelAsset is separate from compiling the
  worker's shaders. Warmup forces BOTH.

## §3. Quantization (Float16 / Uint8) — model-dependent, verify parity
Sentis runtime quant = **`Float16` and `Uint8` weight-only ONLY** (no Int8, no 4-bit, no
custom schemes). API + MANDATORY flow:
```csharp
var model = ModelLoader.Load(asset);
ModelQuantizer.QuantizeWeights(QuantizationType.Float16, ref model);
ModelWriter.Save(path, model);            // MUST save…
var q = ModelLoader.Load(path);           // …and RELOAD. Running the in-memory quantized
var worker = new Worker(q, backend);      // model directly throws (see below).
```
- **Why reload (verified, 2.6.1 source):** the quantize pass renumbers tensor indices, so the
  in-memory model's `inputs[i].index != i`; `Worker` uses that index as a list position.
  Symptom varies by call path — `SetInput(name)`: `AssertionException … index 20 as model only
  contains 2 inputs`; positional `Schedule(tensors[])`: `KeyNotFoundException` (Float16) /
  `NullReferenceException` in `DequantizeUint8` (Uint8). Release players strip the assert
  (`UNITY_ASSERTIONS`) and fail differently. `ModelWriter.Save` re-packs inputs first → reload fixes it.
- 🔴 **No quantized model runs on `GPUPixel`** — even after reload: Float16 needs
  `GPUPixelBackend.Cast` (short→float), Uint8 needs `GPUPixelBackend.DequantizeLinear`; both throw
  `NotImplementedException`, no CPU fallback. WebGL/GPUPixel → ship fp32 or an upstream fp16 ONNX
  (verified to run on all three backends).
- Runtime Float16 is **weight-only**: a `Cast` back to float32 feeds each Conv/MatMul/Gather, so
  activations are computed in fp32 — no fp16 activation overflow (unlike an upstream fp16 graph).
Decision rules (before/after numbers: measurements §3):
- **Quantization is a MEMORY win, not reliably a speed win — verified twice with opposite results, so
  MEASURE per model AND per package version.** Re-measured (Sentis 2.6.1, M1 GPUCompute, fair
  interleaved A/B): Float16 and Uint8 both ran E5 SLOWER and YOLO neutral; an earlier
  reading of "E5 Float16 clearly faster" (older package/export) did NOT reproduce. What IS reliable: **2× (f16) / 4× (uint8)
  size reduction**, near-lossless (E5 f16 cosine 1.000000, u8 0.998235). Don't quantize for speed on desktop
  GPU; quantize when memory/VRAM-bound (mobile) or to shrink the shipped `.sentis`, and re-check accuracy.
- **Validate accuracy with a metric that fits the output** (embedding cosine, top-detection IoU,
  transcript match). Element-wise diff on score-sorted output is meaningless.
- **Uint8 accuracy is MODEL-DEPENDENT — not just its speed.** Verified: uint8 was safe for
  the conv detector (YOLO-enemy: all real-image top-matches, IoU essentially unchanged) but **broke** the delicate
  fine-tuned STT (Whisper-ko transcript changed words) — f16 there was an exact match. Rule of thumb:
  robust conv vision → uint8 (4×) often fine; **fine-tuned language / speech / narrow function-callers →
  default to f16 (2×) and only drop to uint8 if the TASK metric survives.** (measurements §3a)
- **TurboQuant / AWQ / GPTQ / sub-4-bit / KV-cache quant: NOT applicable to Sentis runtime**
  (no custom-op support). Ceiling = Float16/Uint8, or quantize upstream in ONNX **only** if it
  decomposes to ops Sentis supports (no MatMulNBits/contrib).

## §4. Readback — the usual real bottleneck (async is a BIG win)
`ReadbackAndClone()` is a **blocking GPU→CPU sync**. The cost is NOT the data transfer — it is
the CPU **waiting for all queued GPU work to drain** (`Schedule()` only enqueues). Measured on an
always-on per-frame CV model: blocking readback alone dominated the frame *even with a 300×6 output*;
going async took the main-thread cost to **~zero** (measurements §4). **For any always-on
per-frame model, async readback is the single biggest per-frame win — do it even for tiny outputs.**

Three async forms (all in 2.6; prefer 1/3 — ⚠ on 2 below):
```csharp
// 1. await — cleanest inside an async method; a genuine failure surfaces at the await (catch → drop the frame)
using var cpu = await tensor.ReadbackAndCloneAsync();
// 2. poll — for a per-frame Update loop that can't await (verified, ~zero main-thread median) — ⚠ trap below
tensor.ReadbackRequest();                       // fire, non-blocking
// ...later frames... if (tensor.IsReadbackRequestDone()) { using var c = tensor.ReadbackAndClone(); } // now non-blocking
// 3. callback — no async/await syntax
tensor.ReadbackAndCloneAsync().GetAwaiter().OnCompleted(() => { /* done */ });
```
🔴 **Poll-form (2) trap — `IsReadbackRequestDone()` means "finished", NOT "succeeded"** (verified
2.6.1: it forwards `AsyncGPUReadbackRequest.done`, which is also true for an errored or
default-initialised request). The triad holds the request across frames; anything that invalidates
the GPU request in that window (device reset, editor recompile/repaint) passes the guard and then
throws `InvalidOperationException` inside `ReadbackAndClone()` — frequent in-editor, rare in a
player, so a build can pass while the editor throws. Prefer form 1/3 (no cross-frame request); if
you must poll, try/catch the clone and drop the frame. Full rule: `sentis-inference` SKILL.md
§"The canonical 5-step workflow" Rules.
Other levers:
- **Don't read back every frame** if the consumer doesn't need it (turn-based / N-frame cadence).
- **Read only what you need** — but remember the YOLO finding: the *sync*, not the *size*, is what
  hurts; a big-output readback that measured cheap (Gemma logits, measurements §2) isn't worth shrinking.
  To read without cloning/mutating, use `tensor.dataOnBackend.Download()`.
- Reuse one input `Tensor` (write via `TextureConverter.ToTensor` / upload) instead of `new Tensor` each frame.

## §4½. ScheduleIterable — spread ONE inference across frames
`worker.ScheduleIterable(input)` returns an `IEnumerator`; each `MoveNext()` schedules the next
layer. Call it K layers/frame so no single frame pays the whole model — converts one big spike into
many tiny frames (measured: per-frame median dropped dramatically, measurements §4½). **But the completion
frame still pays the blocking readback** — ScheduleIterable spreads *compute submission*, not the stall.
```csharp
m_Schedule = m_Worker.ScheduleIterable(m_Input);   // once
// each Update: advance K layers, then read back when the enumerator is exhausted
int n = 0; bool more = true;
while (n < k && (more = m_Schedule.MoveNext())) n++;
if (!more) { using var c = (m_Worker.PeekOutput() as Tensor<float>).ReadbackAndClone(); /* reset */ }
```
→ Use for **smoothing frame time** on a heavy model; **combine with async readback (§4)** to also
kill the completion-frame spike. Total GPU compute is unchanged — you trade latency-to-result for smoothness.

## §5. KV cache — NOT automatically a win in Sentis (verified, surprising)
Sentis has no built-in KV cache; the manual version carries the past tensors as I/O. Measured at
short sequences, the naive cache (ReadbackAndClone every present.* each step) was **clearly SLOWER
than just re-feeding the growing sequence with empty past** (measurements §5) —
the CPU round-trip of the KV outweighs recompute. KV cache only wins when **(a)** the sequence is
long enough that O(n²) recompute dominates, or **(b)** the cache stays **on-GPU**.
→ For short agent replies, **no-cache (re-feed) is simpler and faster**; only add a cache for long
context, and keep it on-GPU. Don't assume "cache = faster"; measure the crossover.
- **Conversely, when the loop is COMPUTE-bound the KV round-trip can be NOISE — don't refactor it.**
  Whisper-tiny-ko decode (measurements §6): per-step compute dwarfs the KV readback+upload —
  the KV round-trip is only a **minor share** of the loop → the "keep KV on-GPU" refactor could save
  only that sliver on a verified 4-worker model → not worth the risk. **Decompose first** (drain-first trick, `sentis-profiling` §2):
  measure compute vs KV transfer separately before deciding the cache/round-trip is even the problem.

## §5½. Prompt-prefix KV cache — prefill a FIXED prefix ONCE, reuse across calls (distinct from §5)
When every call shares a large FIXED prefix (system/developer block + tool declarations), prefill it
ONCE and keep its per-layer present KV for the component's lifetime; each call feeds ONLY the variable
user-turn suffix (`past = prefix KV`, `pastLen = prefixLen`, `total = prefixLen + suffixLen`).
Purely-causal attention makes this **bit-exact** vs re-feeding the whole prompt. Verified on the
project's function-calling SLM: parity exact, a large per-command saving — the fixed-prefix prefill
eliminated (measurements §5½). Do the prefill
in `Warmup()`. Resident prefix KV ≈ `prefixLen×headDim×4B×2×layers` — tens of MB, fine.
- **⚠ PREREQUISITE TRAP — tokenizer boundary.** `Encode(prefix)+Encode(suffix)` must equal
  `Encode(prefix+suffix)`, else the cached path feeds different tokens than training/full-path. VERIFY per
  input before shipping: BPE can merge across the seam, and `TemplateProcessing` prepends `<bos>` to BOTH
  pieces → **strip the suffix's leading `<bos>`**. Split at a special-token boundary (`<end_of_turn>\n`) to
  keep the seam clean. Feed the cached KV as a **COPY** (`ReadbackAndClone`) — each decode step disposes &
  replaces the working KV, so the resident prefix must stay untouched. Gate it behind a toggle so you can
  A/B the parity and fall back to the full-prompt path.

## §5¾. Non-blocking autoregressive decode — one token per frame
An SLM generation is N sequential `Schedule`s; run in one frame it **FREEZES the app** (N × the
per-token cost ≈ seconds of stall). Spread it: a coroutine that decodes ONE token then `yield return null`.
Unlike §4½ (which spreads ONE inference's *layers*), this spreads **many inferences**. Per-frame cost
is one token (still >1 frame budget, but reflexes/vision/animation keep ticking between tokens instead
of a dead app). **Commit shared state only when the decode COMPLETES** — don't overwrite the agent's
current command mid-generation, so it keeps executing the PRIOR command while "thinking"
(System-1/System-2 split; the visible payoff is the character keeps moving while it parses your voice
command). Keep a synchronous path too, for headless unit tests / batch eval.

## §6. Backend choice
`GPUCompute` (Metal/Vulkan) = default/fastest on GPU. `CPU` (Burst) for tiny models or no-GPU.
`GPUPixel` for WebGL/limited. Pick explicitly and **benchmark both** for small models — GPU
dispatch + readback overhead can make `CPU` win for very small graphs.
- 🔴 **The winner is PATH-dependent — re-A/B after changing the readback pattern.** This project's
  270M SLM won on CPU while the decode loop did per-step CPU readbacks (262k-vocab argmax + KV
  round-trips dominated), but the SAME model became **clearly faster on GPU** (and more so with the
  GPU-argmax + on-GPU-KV full stack) once those readbacks moved on-GPU — measurements §9b/§9c.
- Full sweep (measurements §9b): small/light models (VAD, wake-word, uint8-conv YOLO,
  Supertonic, Whisper) won on **CPU**; larger transformers (FunctionGemma, Qwen, V-JEPA2) + E5 won
  on **GPU** — enough compute to amortize dispatch.

## §7. Whisper streaming / long-audio (fixes silent truncation past 30 s)
Whisper's encoder takes a fixed **30 s window** (`input_features (1,80,3000)`), so a single
transcribe **silently truncates and LOSES anything past 30 s.** A windowed `TranscribeStream` method
splits into ≤30 s windows (optional overlap to avoid cutting words), transcribes each, and fires an
`onPartial` callback with the growing text after each window (verified on a 33 s clip, measurements §7;
single-window output identical to `Transcribe()` — no regression).
- Cost: N windows ≈ N× full-window compute (the encoder always pads to 30 s — you can't shorten it
  without re-exporting). Streaming buys **latency-to-first-text** and **arbitrarily long audio**,
  NOT less compute. For push-to-talk short commands the single-window path is fine.
- Live mic: call `TranscribeStream` on the growing buffer (re-transcribe periodically), or push fixed
  windows as they fill. Overlap+dedup is a refinement (current impl concatenates non-overlapping windows).

## §8. Static vs dynamic input dimensions — don't assume a penalty (non-finding)
Dynamic dims *might* block optimization, but it's conditional and often free: a CNN exported both ways
folded the dynamic shape ops away at import → identical layer count, no latency difference (measurements
§8). Prefer static when free, but **profile before re-exporting a dynamic model** — the penalty only
bites when dynamic dims block constant-folding of shape-dependent subgraphs (computed `Reshape`/`Resize`/`Slice`).

## Self-check before claiming an optimization works
- [ ] Warmed up before timing (cold runs are several times slower — never benchmark the first call).
- [ ] Measured BEFORE and AFTER with the same warm setup; reported both numbers **with env**
      (device, editor/build, backend) — and recorded them in `sentis-profiling`
      `reference/measurements.md`, not inline here. Used the code warm-bench recipe
      (`sentis-profiling` §2 — `Unity_RunCommand`, `EditorApplication.timeSinceStartup`).
- [ ] A/B'd variants (fp32/f16/uint8, backends) **interleaved round-robin**, not sequentially —
      sequential biases the later variant (GPU hot/throttled); protocol alone shifted the same E5
      A/B materially (measurements §3).
- [ ] Accuracy metric fits the output (cosine/IoU/transcript — not raw array diff on sorted/reordered output).
- [ ] Quantized models go through Save→reload (in-memory quantized model crashes), and are NOT
      deployed on GPUPixel (Cast/DequantizeLinear unimplemented there).
- [ ] Didn't assume KV-cache / GPU-argmax / Float16 / static-dims helps — verified it actually did on THIS model.
- [ ] Profiled to find the real bottleneck (compute vs readback) before building a "fix" —
      capture + diagnosis workflow lives in `sentis-profiling`.
- [ ] For an always-on per-frame model: made the readback **async** (§4) — and reached for
      `ScheduleIterable` (§4½) to smooth heavy models.
