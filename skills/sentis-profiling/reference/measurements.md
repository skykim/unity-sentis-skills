# Measurement log — Sentis 2.6 optimization (this project)

> **Section IDs are append-only and STABLE**: SKILL.md files and memory notes cross-reference
> these `§N` IDs, so never renumber or reuse an existing ID — new entries take the next free
> number, even if that breaks physical/chronological order in this file.
> This log is the ONE place measured results live; SKILL.md files state directions and point here.
> 🔴 **Recording rule: measured FACTS only.**
> (1) NO environment-specific performance figures — no absolute wall-clock values, no speed
> multipliers, no RTF/budget percentages; they are properties of ONE device + package version.
> Record the QUALITATIVE verdict (decisive / modest / ~tie / slower / no change), the bottleneck
> CLASS, the protocol, and dimensionless CORRECTNESS metrics (cosine/IoU/parity, counts).
> (2) NO per-model deployment narration — component/class names, shipped toggles/defaults,
> remaining-lever TODO lists, artifact filenames belong in `sentis-inference/models/<model>.md`,
> not here. An entry = experiment → verdict → transferable lesson.
> When a number is needed, don't quote this log — **run the §2 warm-bench on the actual target.**
> Every entry below is a hypothesis to re-verify, not a quotable figure.

> Measured evidence backing the measure-first rules in this skill and the optimization rules in
> `sentis-inference` `reference/optimization-rules.md`. **Env: Apple M1 Pro, Unity editor, GPUCompute,
> blocking readback — unless the entry's header states otherwise (later entries name their own env).**
> These verdicts decay: different device/
> build/package version ⇒ re-measure. Section numbers mirror optimization-rules.md; §0 (baselines)
> and §2 (profiler findings) exist only HERE — optimization-rules deliberately has no §0/§2.

## §0. Baselines (warm, M1 editor) — cost CLASS per model, not numbers
| Model | Warm cost class (this setup — re-measure on target) |
|---|---|
| YOLOv10n (640²) | blocking per-frame path eats a large share of the frame budget → per-frame use MUST go async (§4) |
| multilingual-e5-small | one-shot embed, no per-frame pressure |
| Whisper-tiny (full utterance) | comfortably faster than real-time, but a visible one-shot stall; cold ≫ warm |
| Supertonic-3 (8-step synth) | faster than real-time; cold ≫ warm |
| Gemma-3-270m | per-token cost ≫ one frame → decode one token/frame (§5¾) |
| Silero-VAD 16k | negligible vs its 32 ms audio frame (CPU) — always-on safe |

## §1. Warmup: cold → warm
- The cold first call measured several TIMES the warm cost (both Whisper and Supertonic; magnitude
  is model- and device-dependent — measure yours).
- Warmup incl. a GB-scale model load is seconds-long — hide behind a loading screen.

## §2. Profiler findings (Play mode, ProfilerDriver + Profiler MCP)
- Editor frames ~99% `EditorLoop` → per-layer GPU timing not extractable in-editor.
- GC steady-state median 637 B/frame (ReadbackAndClone is NOT a heavy GC source).
- Median frame: GPU ~idle while the CPU is stalled → bottleneck = blocking readback stalling the CPU.
- Gemma per-token decomposition: compute DOMINATES; logits readback (262k) and KV-clone
  (36 tensors) are minor slices → compute-bound; a GPU-side argmax alone can only shave a sliver.

## §3. Quantization before/after
🔴 **RE-MEASURED (Sentis 2.6.1, M1 editor, GPUCompute, interleaved round-robin A/B,
warm median of 40) — quantization is a MEMORY win, NOT a speed win here. The earlier
"E5 Float16 clearly faster" reading did NOT reproduce.** Fair interleaved A/B (all variants share
the same thermal/driver state each round):
| Model | Float16 vs fp32 | Uint8 vs fp32 | accuracy |
|---|---|---|---|
| E5 (MatMul-heavy) | **SLOWER** | **SLOWER** | f16 cosine 1.000000 · u8 cosine 0.998235 |
| YOLOv10n (Conv-heavy) | ~neutral (min-based) | ~neutral | (random input; scores differ under u8) |
- **On-disk size (the real payoff): 2× smaller (f16) / 4× smaller (uint8)** — deterministic.
- **Protocol check (why interleaved is the only quoted protocol)**: the SAME E5 f16 A/B read
  materially differently sequential vs interleaved — timing order alone (GPU thermal/driver state)
  shifted the ratio by an amount comparable to the effect sizes under test. No error bars taken;
  treat the pair as a protocol-sensitivity demo, not two significant readings.
- Medians were inflated well above min by editor/MCP interference; **min** is the reliable warm figure.
- Lesson: **Float16/Uint8 = 2×/4× memory reduction, near-lossless; treat speed as neutral-to-negative
  on desktop GPU and re-measure per package version.** The retired "f16 faster" reading came from a
  different export / older package. Serialize the quantized model to `.sentis` regardless (load/ship win).
- Element-wise diff on score-sorted detector output is a meaningless metric — use IoU/top-detection.

### §3a. Uint8 ACCURACY is also model-dependent — verify per model, ship the safe format
uint8 (4×) checked against fp32 on real task data; fall back to f16 (2×) where it degrades:
| Fine-tuned model | uint8 task accuracy | verdict |
|---|---|---|
| YOLOv10n-enemy (conv vision) | ALL real test imgs top-match, **IoU essentially unchanged** → SAFE | **uint8 (4×)** |
| Whisper-tiny-ko (STT, delicate) | transcript **BROKE** (visible word substitutions); f16 = **exact match** | **f16 (2×)** |
| FunctionGemma-270m-ko (narrow FC) | not risked (same fragility class as Whisper) | **f16 (2×)** |
- For comparison, f16 YOLO = identical detections (essentially lossless).
- **Lesson: uint8 is fine for a robust conv detector but crosses the accuracy line for delicate fine-tuned
  language/speech models — always re-check the TASK metric (transcript / IoU), never assume 4× is free.**

## §4. Readback strategies (YOLOv10n, 236 layers, 640², per-frame Update main-thread cost)
| Per-frame strategy | main-thread cost |
|---|---|
| monolithic Schedule + BLOCKING ReadbackAndClone every frame | LARGE — dominates the frame, every frame |
| monolithic Schedule + ASYNC readback (request + poll) | ~zero |
| blocking ReadbackAndClone ALONE (300×6 output!) | ≈ the full blocking path |
→ the stall is GPU-sync wait, not transfer size.

## §4½. ScheduleIterable (same YOLO, 30 layers/frame ≈ 8 frames/inference)
- per-frame Update median dropped DRAMATICALLY vs monolithic; the completion frame still spikes
  (it pays the blocking readback → combine with §4 async).

## §5. KV cache crossover (Gemma, short sequences 6→18 tokens)
- WITH naive cache (ReadbackAndClone 36 KV/step): clearly SLOWER per token than
  WITHOUT cache (re-feed full sequence, empty past). → cache LOST at short length.

## §5½. Prompt-prefix KV cache (FunctionGemma-270m, CPU, fixed 236-token dev block)
- Greedy parity 5/5 utterances vs full-prompt path (bit-exact); a solid slice of the warm
  per-command cost removed (the per-command prefix prefill eliminated — A/B in §9).
  Prefix KV resident ≈ tens of MB.

## §6. Whisper decode decomposition — compute-bound, KV round-trip NOT worth removing
Whisper-tiny-ko, M1 editor GPUCompute, warm, real 4.6 s Korean clip → 18 decode steps. Isolated compute
from KV transfer by reading **logits first** (forces GPU drain = compute) then KV (GPU idle = pure transfer):
| Phase | share of total transcribe |
|---|---|
| logmel + encoder (1×, always pads to 30 s window) | modest |
| first decoder pass (prefix + full KV readback) | modest |
| decode: compute + logits readback (IRREDUCIBLE) | **DOMINANT** |
| decode: KV readback (8 tensors/step) | minor |
| decode: KV upload (16 SetInput/step) | minor |
→ **the KV round-trip is a MINOR share of the loop; per-step compute dwarfs it.** The loop is
COMPUTE-bound → the on-GPU-KV refactor would save only that sliver on a verified 4-worker model →
below the "don't build a fix for a sliver of the budget" bar. Left as-is. Real levers here = smaller
model / fewer tokens, NOT KV plumbing. (Contrast Gemma §5 where CPU-KV clearly LOST — there the seq
was tiny and compute cheap; here per-token compute dominates so the round-trip is noise.)

## §7. Whisper streaming verification
- 33 s clip: plain single-window transcribe truncated at 30 s mid-sentence; the windowed streaming
  path ran 2 windows, emitted progressive partials, recovered the tail. ≤30 s output identical.

## §8. Static vs dynamic input dims (small CNN exported both ways)
- STATIC vs DYNAMIC: identical layer count (6), warm latency identical within noise.
- Dynamic ONNX bigger on disk (extra shape ops) but Sentis import folded them away.

## §9. Deployed generative zoo — warm cost classes (retrained+quantized `.sentis`)
M1 Pro, Unity 6.4 editor Play-less RunCommand, warmed, **ONE model resident per RunCommand** (see
OOM note), driven through the real runtime components (not raw Workers), timed with
`EditorApplication.timeSinceStartup`. Editor/MCP jitter inflates medians → **min is the reliable
warm figure** (§3 lesson). Representative utterances (3 phrasings × 3 reps = n=9).
- **270M function-caller (CPU / f16)**: per-command cost far beyond a frame → non-blocking decode
  required (§5¾). **Prefix cache ON measurably faster warm than OFF** (A/B, same run) — confirms §5½;
  cold is higher with cache ON (the prefill moves into warmup).
- **0.6B chat SLM (GPUCompute / f16)**: per-QUERY cost far beyond a frame → same non-blocking rule.
- **Flow-matching TTS (GPUCompute / fp32)**: faster than real-time; unchanged by the voice retrain —
  a fine-tune that only swaps weights does not move the perf profile.
- **The earlier "270M wins on CPU" note** held only for the per-step CPU-readback decode path
  (giant-vocab argmax + KV readback) — **superseded by §9b/§9c**: GPU wins once argmax + KV move
  on-GPU. Prefix cache helps either way.
- 🔴 **Concurrent-resident memory ceiling:** co-loading two generative decoders + a TTS in ONE
  process **CRASHED the editor (OOM)** on M1. Each bench loads exactly one model then destroys it;
  don't hold multiple generative decoders resident — lazy-load.
  (⚠ single incident, not reproduced — OOM depends on editor/machine state; treat one-model-per-bench
  as cheap insurance, not a measured ceiling. Re-test residency on the actual build target.)

### §9a. Isolated per-model unit-test scenes — correctness + cost classes
One model per scene (the OOM-safe way to test/measure, cf. §9), each scene asserts correctness AND
reports warm cost. All 8 deployed models **PASS** correctness. Cost-class facts beyond §0:
- **Always-on frontend (VAD + wake-word): trivially real-time** — both run continuously without
  threatening the frame budget.
- **SLM per-command/QUERY cost is far beyond a frame** → non-blocking one-token-per-frame decode (§5¾).
- **A blocking one-shot detect API stalls the main thread** → per-frame use needs the async path (§4).

## §9b. Full CPU vs GPUCompute sweep, warm avg of 10 (M1 editor)
Every model, both backends, blocking readback, per-operation (one detect / embed / frame / chunk /
utterance / command / QUERY / clip). Warm several passes (or the component's warmup) then N timed;
cold = first call incl. shader/graph compile. **Winners on THIS setup — re-run on your target:**
| Model / op | winner | margin |
|---|---|---|
| Silero-VAD (fp16) /frame 512 | **CPU** | decisive |
| OpenWakeWord (fp16) /chunk 1280 | **CPU** | decisive |
| YOLOv10n-enemy (uint8) /detect 640² | **CPU** | clear (GPU cold = extreme shader-compile hit) |
| multilingual-e5-small /embed seq64 | **GPU** | clear |
| Whisper-tiny-ko (f16) /utterance | ~CPU | slight |
| Supertonic-3 /utterance | ~CPU | modest |
| FunctionGemma-270m (f16) /command | **GPU** | clear |
| Qwen3-0.6B (f16) /QUERY ≤40tok | **GPU** | clear |
| V-JEPA2 ViT-L (fp32) /clip 16f | **GPU** | modest (CPU n=5) |
- **Backend rule of thumb (this HW):** *small/light* models win on **CPU** — GPU dispatch/readback
  overhead dominates their tiny compute; *large transformers* + E5 win on **GPU** — enough compute
  to amortize dispatch.
- 🔴 **Corrects the older "270M SLM CPU beats GPU" note**: with the prefix-cache path + short
  commands it clearly won on **GPU**. The CPU-preference held only for the giant-vocab-argmax-
  dominated path measured earlier — the winner is PATH-dependent; measure per usage.
- GPU cold is dominated by first-dispatch shader compilation — always warm up behind a loading screen.

## §9c. GPU-side ArgMax head (262k-vocab decoder)
The CPU path reads the whole `(1,seq,vocab)` logits back every token to scan one row. Replaced with
a tiny `FunctionalGraph` ArgMax head on the same backend → read back only `seq` ints. GPUCompute,
per command, warm-avg10, parity-checked:
- argmax ON = **measurably faster (both avg and min), zero accuracy cost** — all calls token-exact
  identical ON vs OFF.
- Real but not a silver bullet: per-token compute (layers + the `hidden×vocab` unembed matmul)
  dominates the rest. Keep such levers behind a toggle (A/B + parity fallback); the recipe lives in
  `sentis-inference` SKILL.md "LLM / transformer decoders".

### §9c-2. On-GPU KV cache (CopyOutput) — A/B VERIFIED in-project
Replaced the per-step `present.*.ReadbackAndClone()` (2×layers GPU→CPU syncs/token) with
`worker.CopyOutput(name, ref dst)` where `dst=null` → CloneEmpty exact-shape GPU tensor (GPU→GPU
MemCopy, no CPU sync); the fresh tensor becomes the next step's past (null-alloc-per-step sidesteps
`CopyOutput`'s Reshape-capacity assert). GPUCompute, per command, argmax also on:
- KV ON = **faster on both min and avg (avg gap larger — removing the per-step sync points also
  kills the stall JITTER), all calls parity-identical.** Zero accuracy cost.
- **Decompose that justified skipping last-position slicing:** a maxNew sweep separates prefill from
  per-token cost → **prefill costs less than ONE token's decode** → export-side last-position-logits
  slicing would save a sliver for a full re-export + surgery → **skipped on measurement.** The big
  cost is per-token; the KV round-trip was the addressable slice (done above), the rest is inherent
  runtime dispatch + the giant unembed.
- **Full stack (GPU + GPU-argmax + on-GPU-KV) = decisively faster per command than the CPU default
  path, parity intact.**
- Mobile gap remains: LiteRT/MediaPipe-class runtimes are markedly faster via on-device sampling +
  int4/int8 fused kernels; Sentis is a general runtime.

## §10. EfficientSAM3 point path — encoder/decoder profile + optimize
Self-exported SAM two-graph split (encoder + prompt/mask-decoder). Warm, interleaved A/B, M1 editor (min = cleaner):
| graph | winner | margin | notes |
|---|---|---|---|
| encoder (once/image) | **GPU** | slight | compute-bound |
| decoder (per click) | **CPU** | clear | tiny + readback-dominated → CPU wins |
- **Encoder is the bottleneck AND compute-bound**: drain-first decomposition → the extra-outputs
  pure-transfer share is a TINY fraction of encode → async-readback / smaller-output fixes are pointless.
- **Encoder f16 A/B**: GPU speed unchanged, f16-CPU clearly WORSE; size halved; embed maxdiff 2.6e-3;
  masks unchanged (best-mask index identical, iou within 1e-3 of fp32). Confirms: **quant = MEMORY win.**
- **Encoder cold ≈ warm on both backends** → no GPU shader-compile penalty on this graph (compute
  dominates), so GPU wins cold AND warm even for a once-per-image op.
- Verdict: encoder = f16 + GPU (half memory, same speed), decoder = CPU. **Only remaining encode
  lever = lower input resolution** (compute ~scales with pixels; needs re-export + accuracy re-check,
  not measured). Backend/quant cannot move a compute floor.
- **Built-in Profiler snapshot (§2b recipe)**: `GetFrameSelfTimeSamples` leaf = `Semaphore.WaitForSignal`
  ≈ the whole frame's self-time (main thread blocking on GPU), **no Download/Upload leaf pairs** →
  the encoder is genuinely GPU-compute-bound, NOT CPU-fallback ping-pong (why GPU's win is only
  slight). Independent confirmation of the drain-first warm-bench.

### §10b. EfficientSAM3 TEXT-grounding path — 4-graph profile (M1 editor)
4 graphs (point: image_encoder+decoder; text: text_encoder+grounding). Warm min; CPU sync-loop + GPU one-Schedule/frame Play bench:
| graph | winner | margin | freq |
|---|---|---|---|
| image_encoder | **GPU** | slight | per image |
| decoder | **CPU** | clear | per click |
| text_encoder | ~tie | — | per prompt |
| grounding | **GPU** | clear | per prompt |
- **grounding is THE bottleneck (a multiple of the image-encoder pass even on GPU) and GPU-compute-bound**:
  GPU clearly faster than CPU ⇒ NOT CPU-fallback ping-pong (fallback would make GPU slower, cf tiny
  models §16/§18); the tiny presence read forces the drain, so the measured cost is pure compute.
  grounding ≈ vision backbone + fusion/DETR/seg-head (the larger share). Same compute-floor story as §10.
- **🔴 GPU bench trap re-hit**: multiple `Schedule`+readback in ONE `Update` → per-frame NRE (the
  delayed-dispose reaper needs a frame boundary). Fix = exactly ONE graph per Update, sequential.
- Per-graph backend split applied (heavy graphs GPU, decoder CPU) — outputs unchanged. A blocking
  text query stalls the main thread for the whole grounding pass → async readback if responsiveness matters.

## §11. EfficientSAM3 ON REAL ANDROID DEVICE — deploy pipeline verified
Samsung SM-I610, Android 14, **Vulkan**, 16 GB. Dev build (IL2CPP/ARM64), enc+dec warm, via `adb logcat` Stopwatch:
| backend | enc+dec verdict | correctness |
|---|---|---|
| **GPUCompute** (Vulkan) | **fastest** | **bit-exact to torch (refDiff 0.0000)** |
| CPU | modestly slower | bit-exact |
| GPUPixel | far slower | bit-exact |
- **All 3 backends numerically EXACT to torch on-device** (incl. GPUPixel) — no mobile fp accuracy loss here.
- On-device order = GPU > CPU > GPUPixel (pixel-shader fallback far slower).
- **The phone was SEVERAL TIMES slower than the M1 editor** (same model+backend) → "measure on
  target, editor is only relative" confirmed hard.
- Pipeline (all agent-drivable): `BuildPipeline.BuildPlayer` → `adb install -r` → launch → `adb logcat`
  capture. ⚠ BuildReport `summary.totalSize` counts IL2CPP intermediates, NOT the APK. On-device perf
  read via **logcat Stopwatch** (verified); remote Unity-Profiler-over-network NOT verified.

## §16. Wake-word FULL pipeline CPU vs GPU (M1 editor)
Full streaming step = mel → embedding → head, each scheduled+drained once per 80 ms chunk.
Warm, interleaved round-robin A/B, median of 40:
- **CPU clearly faster**; the CPU step is a small fraction of the 80 ms chunk budget (large headroom).
  → CPU chosen. CPU also dodges the GPU cold shader-compile and the per-chunk main-thread GPU-sync stall.
- Confirms §9b's isolated-head reading on the whole pipeline: tiny always-on models → CPU
  (GPU dispatch/readback dwarfs the compute). Correctness unchanged (same graphs).

## §12. EfficientSAM3 macOS STANDALONE player — desktop deploy verified
M1 Pro, Metal. Mono dev build, enc+dec warm, via Player.log Stopwatch:
| backend | enc+dec verdict | correctness |
|---|---|---|
| **GPUCompute** | fastest (≈ CPU, near-tie) | refDiff 0.0000 |
| CPU | near-tie | 0.0000 |
| GPUPixel | far slower | 0.0000 |
- 🔑 **Standalone ≈ editor (near-identical)** — the M1 editor IS a faithful proxy for a Mac
  standalone; contrast Android (§11, several times slower). Rule: **editor ≈ desktop-standalone,
  editor ≠ mobile device.** Backend ordering same as Android.
- Headless launch with `-logFile`; must NOT pass `-nographics` (kills Metal → GPU backends fail).
- 🔴 macOS build gotcha: **WebCamTexture / Microphone in ANY included script requires non-empty
  `cameraUsageDescription` / `microphoneUsageDescription`** or the build ERRORS. Android did not
  enforce this at build time.

## §17. openWakeWord 3-stage streaming (M1 editor)
Warm per-CHUNK cost (mel + embedding + classifier, 3 blocking readbacks), interleaved A/B,
12-chunk warm + 40 timed. Real-time budget = 80 ms/chunk (1280 @ 16k).
- **CPU: a small fraction of the chunk budget, low jitter** · GPU: larger fraction, high jitter.
- Verdict: NO bottleneck on either backend, but **CPU clearly faster + far less jitter** — the
  classic tiny/readback-dominated case (skill §3): 3 small models × 3 blocking readbacks/chunk make
  GPU dispatch+sync overhead dominate. → CPU chosen (all platforms); CPU also matches the python
  reference scores. Async readback NOT needed — no GPU sync to defer, and the per-chunk cost lands
  only every ~5th frame @60 fps.
- Already fp16 (memory only); quantization is not a speed lever here (models already tiny).

## §18. Silero-VAD backend A/B (M1 editor, warm, interleaved, per-frame incl. state round-trip)
- **CPU (Burst) wins decisively over GPUCompute** (median; same at min/p95); GC ~0 on both.
- Tiny Conv+LSTM+Sigmoid graph; GPU dispatch + per-frame state readback round-trip dwarf the
  compute → CPU chosen. NO bottleneck: the CPU cost is a negligible fraction of the 32 ms
  audio-frame budget (always-on safe).
- No optimization applied — baseline already optimal (an "optimization" that can't beat an
  already-negligible baseline is not shipped). Async readback irrelevant on CPU; quantization is a
  memory lever on an already-tiny model; ScheduleIterable would smooth a cost that needs no smoothing.
- GC negligible despite per-frame tensor allocs (native resources) — no allocation hunt warranted.

### §18b. Silero-VAD realistic per-Update path (mic drain + inference, CPU)
Realistic per-render-frame mic drain (16 kHz / 60 fps); one hop inference fires every ~2 Updates.
- **Latency: no bottleneck** — worst Update is a tiny fraction of the frame budget, before AND after the fix.
- **GC was the only real finding** (4.63 KB/Update — a steady always-on garbage stream → gen-0
  hitches). Fix = reuse the input buffer + index-copy the state tensor instead of `DownloadToArray()`
  per frame → **7.2× less garbage (→0.64 KB/Update), under the 1 KB/frame "normal" bar**;
  latency/parity unchanged.
- Residual garbage = per-inference `ReadbackAndClone` tensor wrappers — left as-is (tensor-reuse
  plumbing not worth a sub-1 KB return).

## §19. Supertonic-3 TTS (flow-matching, 4 graphs) — per-stage decomposition (M1 editor, GPU, warm-min)
One representative utterance, per-stage decomposition, blocking readback each:
- **Bottleneck = vector_estimator × steps ≈ nearly all of the synth cost**; GPU clearly faster than
  CPU on that step (vocoder too; text_encoder / duration_predictor ~tie and tiny). Compute-bound
  (0 unsupported ops → no fallback ping-pong) → GPU chosen.
- **On-GPU latent feedback (CopyOutput, no per-step readback): small but real win** — the latent is
  tiny (tens of KB) so the win is removed sync stalls + per-step GC, not transfer. Kept (low-risk,
  kills per-step jitter). Same lesson class as §9c-2, lower magnitude.
- **Float16 on the estimator: slightly SLOWER**, size halved, cosine 1.000 / maxAbs 0.003 —
  textbook "quant = MEMORY lever" on a conv-bound graph → mobile memory option only.
- **Step count is the real speed knob — cost scales ~LINEARLY with steps**; waveform stayed
  non-silent/correct-duration down to steps=2. Faster than real-time at 8 steps on this setup.

## §20. E5 backend crossover vs sequence length (M1 editor, warm-min, interleaved)
The runner feeds VARIABLE seq (exact token count, no padding). Crossover sweep, same `.sentis`,
both workers warmed per shape, 40 timed iters/shape/backend, blocking readback:
- **Tokenization (built-in HF Encode) is negligible** — never the bottleneck.
- **CPU cost grows ~linearly with seq (compute-bound); GPU cost is ≈ flat (dispatch/readback-bound)**
  → short inputs favor CPU, long inputs favor GPU.

| seq | winner (this setup) |
|----:|:------|
| 8 | CPU (marginal) |
| 16 | ~tie |
| 32–512 | GPU (margin grows with seq) |

**Crossover ≈ seq 16–32 on this setup — re-measure on target.** Verdict: **GPU is the correct
default** for real embedding inputs; CPU wins only for very short inputs and only marginally — a
length-based auto-switch would need a 2nd resident worker (2× memory) for a marginal win → NOT
worth it. Confirms §3: no fallback ping-pong; quant stays a memory-only lever.

## §21. MobileCLIP2-S0 two-tower — warm bench (editor M1)
Per-frame Play-mode bench (blocking readback = full GPU drain; 15 warm + 40 timed). Output tiny →
readback transfer negligible, so times = compute. 🔴 In-editor bench MUST set
`Application.runInBackground=true` + drive via Update — an unfocused editor throttles play-mode
Update to a crawl (and a synchronous RunCommand loop NREs GPUCompute's delayed-dispose reaper).
- **GPU clearly faster than CPU on BOTH towers** ⇒ no CPU-fallback ping-pong; compute-bound;
  GPU is the right backend. (GPU worst frame = the cold shader tail — paid once by warmup.)
- **No bottleneck for on-demand usage** (text encoded once at setup; vision per click well under a
  frame). Levers only matter if usage/target changes: per-frame → async readback; mobile memory →
  f16 (memory only, re-check accuracy); tighter compute → lower input res (re-export + accuracy).
  None applied — measurement says none beats baseline for on-demand desktop use.

### §21b. MobileCLIP2-S0 vision — async-readback win (per-frame target)
Chosen scenario = real-time/webcam (vision per frame); only defensible lever = async readback.
Applied the §4 request+poll async pattern to the vision path:
- ASYNC schedule+harvest removed nearly ALL of the per-frame main-thread block (the SYNC path pays
  a full GPU drain on the main thread every frame). Parity cosine(sync, async) = 1.00000 (bit-exact).
- Kept for the per-frame path (pipeline depth 1); the on-demand/button path stays SYNC — async there
  is pure latency with no FPS benefit.

## §14. FastVLM-0.5B VLM (3-graph) — backend A/B (M1 editor)
3-graph pipeline (vision encoder 1024² + embed_tokens + merged decoder w/ custom GQA/RoPE converter
cases). Output token-IDENTICAL on both backends (the custom converter ops run correctly on
GPUCompute — no CPU-fallback, no crash, unlike the Qwen3-0.6B GPUCompute-crash note).

🔴 **CORRECTED — an earlier version of this section was WRONG.** The first pass timed CPU via a §2
sync-loop RunCommand but GPU via play-mode, and concluded "GPU decisively faster". That CPU reading
was an artifact: **a sync RunCommand runs the CPU/Burst backend with Burst NOT yet compiled → the
managed/safety path, inflated by over an order of magnitude.** Re-measured BOTH backends the SAME
way (play-mode, warm) — the ranking FLIPS for decode. Lesson now in the skill (§2 trap).

**Fair same-harness verdicts (play-mode, warm):**
| stage | winner | margin |
|---|---|---|
| vision (once) | **GPU** | clear |
| decoder prefill (once) | **GPU** | clear |
| decode / token (seq=1) | **CPU** | decisive |
| 32-token generation (total) | **CPU** | clear |
- **Why decode flips to CPU:** each step is tiny seq=1 compute but pays a per-step logits readback +
  48-KV GPU→CPU sync — dispatch+sync overhead dominates, the §3 "tiny/readback-dominated → CPU"
  pattern (cf. the 270M SLM §9b).
- **Verdict = per-graph split**: vision → GPU (+0 memory, clear one-time win) + embed+decoder → CPU
  (the decode loop dominates a long generation). Beat all-CPU modestly and all-GPU decisively.
  Prefill stays on CPU (it shares the decoder Worker; a 2nd GB-scale Worker for a small one-time win
  was rejected). Very short generations favor all-GPU; longer ones the split.
- Readback decomposition: the prefill logits bulk download is a significant one-off; the per-decode
  logits copy is negligible; on-GPU KV/argmax micro-opts stay low-yield. The unfused custom GQA
  (Tile KV-head expand + full score matmul + mask) is the decode compute floor on either backend.

## §15. Piper (VITS) TTS — one-shot synth (editor M1 Pro, Sentis 2.6.1)
Fine-tuned VITS, baked-noise ONNX (fp32), phoneme ids in → waveform out. One-shot (user-triggered),
NOT per-frame → real-time headroom is the metric, not FPS/async.
- **Far faster than real-time, large headroom** (warm, CPU). Readback-dominated (the readback share
  > the Schedule share — CPU-backend readback also drains deferred compute).
- **Bottleneck verdict: NONE on desktop.** Readback-dominated small one-shot graph ⇒ CPU is the
  right backend (skill rule table); GPU not benched (sync-loop reaper-crash risk, and the one-shot
  cost is already imperceptible — chasing GPU = optimizing a non-problem).
- **f16 A/B (CPU, interleaved, MANDATORY Save→reload):** size halved; latency **slightly SLOWER** —
  reconfirms quant = MEMORY lever; accuracy maxAbsDiff 3.5e-2 = minor, likely near-inaudible.
- Verdict: fp32 + CPU (f16 loses on desktop → not the default, per the close-the-loop rule; f16
  kept as a mobile memory option). Cold ≫ warm as usual → warmup.

## §22. Face/eyebrow model sweep — 8 CV graphs, backend + quantization A/B (M5 Max, macOS **standalone player**, warm, interleaved)
RTMPose-Face t/s/m (SimCC 256²), MediaPipe FaceMesh (192²), BlazeFace (256²), SegFormer-B5 /
BiSeNet / SegFace-MobileNetV3 face-parsing (512²). Protocol: play-mode, one round per frame,
round-robin across variants, 8 warm + 30 timed, warm-**min** reported.

- **Backend crossover is by GRAPH COST, and the ladder is monotone.** The GPU-over-CPU verdict
  scaled with graph weight: the two lightest graphs LOST on GPU (FaceMesh, clear) or tied
  (BlazeFace, a wash); the 256² SimCC nets won clearly; the 512² parsers decisively; the heaviest
  (SegFormer-B5) by an order of magnitude. Reconfirms §9b's rule of thumb (small/light → CPU,
  heavy → GPU), now as a graded ladder under ONE protocol.
- ⚠ **The tiny-model backend verdict is not stable — it depends on how busy the GPU already is.**
  The SAME FaceMesh graph timed against a CPU peer (alternating frames) read several times slower
  than in an all-GPU group where the GPU stayed hot — enough to flip the winner. For the lightest
  graphs, treat the CPU/GPU verdict as within noise and re-A/B under the app's real GPU load.
- **Group composition biases the absolute numbers** (not the within-group A/B): a 3-variant group
  of a heavy model inflates every member vs the same model in a 2-variant group. Only compare
  inside a group — which is what the interleaved protocol is for.
- **Cold start is a per-PROCESS shader-cache fact, not a per-model one.** The first-ever GPU
  inference on a cold Metal shader cache cost orders of magnitude more than warm (extends §1's
  cold ≫ warm); once the OS shader cache was populated, later runs' per-model first inference fell
  to a small multiple of warm. Budget one big one-time warmup behind a loading screen; do not
  attribute it to the model.
- **Quantization: zero speed win, again (8/8 models).** Float16 and Uint8 were both consistently
  slightly SLOWER on GPUCompute and neutral-to-slightly-slower on CPU. On-disk size fell exactly
  2×/4× — deterministic (a self-exported model with non-quantizable ops fell short of the full 4×
  at u8). Reconfirms §3 — memory lever, never speed.
- 🔴 **RAW TENSOR DIFF IS THE WRONG QUANTIZATION YARDSTICK — judge on the DECODED output
  (reconfirmed, now with the inversion BOTH ways).**
  Measured both on the same fixtures: a parser with a *large* raw diff (uint8, several % relative)
  moved its argmax by only a few tenths of a percent = harmless; while a SimCC landmark net with a
  *huge* relative raw diff flipped the argmax bin itself and threw brow keypoints ~29% of the input
  width off (worst case ~58%) = destroyed. Another model showed the inversion the other way: a
  larger f16 raw diff decoded to a bit-identical keypoint set. **Always pair a quantization A/B with
  the decoded task metric** (keypoint displacement / argmax disagreement / detection score), never
  max|diff| alone. (Same lesson as §3's "element-wise diff on sorted detector output is meaningless"
  and `sentis-model-converter`'s judge-DETR-on-decoded-dets rule — now with decisive inversion evidence.)
- **Float16 was task-safe on all 8** (worst: sub-pixel keypoint shift; argmax disagreement ≤0.05%).
  **Uint8 was task-safe only on the parsers** (argmax disagreement 0.15–0.35%); it destroyed both
  SimCC landmark nets and the anchor-based detector's score logits. Extends §3a's table (uint8 safe
  on robust conv vision, breaks delicate heads) to landmark/detector logits.
- **Edge B (ORT↔Sentis, same raw f32 bytes) was 0.000% relative on all 8 fp32 graphs**, incl. two
  self-/re-exported ones anchored on the torch forward (A∘B). No CPU-fallback ping-pong signature.
- Harness/env traps hit here: a synchronous RunCommand loop was unavailable (no unity-mcp), so the
  bench ran as a play-mode coroutine in a standalone player — which is also the more honest target.
  **A first measurement pass had to be discarded**: it shared the CPU with an unrelated ORT eval
  process, inflating every CPU-backend row. Check the machine is quiet before trusting a CPU A/B.

## §23. FunctionGemma-270m Korean FC — GPUCompute vs CPU (M5 Max, macOS editor Play-mode, Sentis 2.6.1)
FunctionGemma-270m-it f16 (872 MB `.sentis`), deployed **full stack** (prefix-cache + on-GPU argmax +
on-GPU KV, maxNew 32), driven through the real `FunctionGemmaGenerator.GenerateCall`. Play-mode
coroutine bench (no unity-mcp sync loop — §2 GPU-reaper rule), `Application.runInBackground=true`,
warm 8 / reps 5 over the demo's 10-command Korean set (n=50/backend). Metal, computeShaders=True.
All 10 commands parsed to the correct tool on both backends (advance/set_formation/mark_target/
follow_player/hold_position/report_situation + `__none__` refusal on "안녕 반가워") — parity intact.
- **GPUCompute wins decisively per command** (avg and median agree). Confirms §9b's
  "FunctionGemma → GPU, clear" with the full-stack path, now under the play-mode coroutine protocol
  (absolute numbers stay in the session record per the recording rule — re-run §2 on your target).
- **Cost scales with generated-token count, not input length** (per-token decode dominates, §9c-2):
  the shortest replies (single-tool, no args) were the cheapest; the free-text `mark_target` and the
  multi-token `__none__` refusal were the most expensive rows on BOTH backends — same shape, GPU
  uniformly lower. Warm variance is tiny on GPU (min≈median) and much wider on CPU.
- **Still "far beyond a frame"** even on GPU on this desktop setup (§9/§9a) → the non-blocking one-token-per-frame
  decode (`GenerateCallRoutine`) remains mandatory for gameplay; this bench used the blocking call only
  to get clean per-command latency.
- 🔴 **Device caveat (§2c): M5 Max editor ≠ the Galaxy XR NPU target.** These are a desktop-ship ceiling;
  re-measure on the phone/NPU (CPU-fallback for SSM-free std transformer is fine, but Sentis has no
  int4/fused-kernel path — LiteRT/QNN will be markedly faster on-device, cf. §9c-2 mobile note).

## §24. Small multilingual-FC candidate sweep — no-cache forward @L=64 (M5 Max, Sentis 2.6.1, editor Play)
Three candidate SLM architectures exported as a **no-cache fixed-length forward** (input_ids[1,64] +
explicit 4D causal mask → logits; use_cache=False so the recurrence unrolls to the cumsum/segsum
naive path — NO Loop/Scan). All imported into Sentis and ran **token-exact vs original torch**
(edge-B argmax match on the last real token). Metric = single forward-pass latency, warm avg, GPUCompute vs CPU.
- **SmolLM2-135M (Llama)**: fastest of the three; GPU won clearly. Baseline dense decoder.
- **LFM2-350M (gated short-conv hybrid)**: forward ≈ SmolLM2 despite far more params (few attn
  layers, cheap convs); GPU won clearly. Gated conv exports as `Conv` (supported) — Sentis-viable.
- **Falcon-H1-0.5B (Transformer+Mamba2 SSM)**: **an order of magnitude slower per forward than the
  other two, and the GPU-over-CPU margin was within noise (~tie)**. The naive Mamba2 path (cumsum +
  segment_sum, no fused selective-scan kernel) is a pile of small ops that neither backend
  parallelizes well. Runs correctly, but the general-runtime SSM tax is real — exactly the "no
  int4/fused kernel" caveat (cf. §9c-2 mobile note).
- 🔴 **Overturns scout's blanket "SSM → ❌ reject".** The reject is only for the *autoregressive
  recurrent-cache decode* path (in-place conv/ssm state → traces to Loop/Scan). A **no-cache
  fixed-length forward unrolls the SSM to loop-free cumsum ops** and imports fine (VERIFIED Falcon-H1
  + LFM2). Cost: O(L²)-ish, no KV reuse across tokens → only practical for short fixed contexts; the
  SSM's speed advantage is lost because Sentis has no fused scan kernel.
- **Real per-command decode cost (Falcon, greedy decode driving the L=64 forward once PER token —
  this path has no KV/state cache):** per-command cost = generated tokens × one full forward, first
  token no cheaper, GPU vs CPU still a ~tie. Against a KV-cached dense decoder of comparable class
  (FunctionGemma-270m, §9/§23) the per-command gap is **orders of magnitude** — not the model's
  fault: missing KV/state cache + no fused selective-scan kernel in a general runtime. Verdict: the
  SSM no-cache forward is fine for a single classification-style pass, unusable for interactive
  generation — deploy SSMs on LiteRT/QNN, not Sentis. (Full-causal mask is safe here: SSM/conv/attn
  are all causal → future pad positions don't corrupt the read position.)
- Export gotchas hit (negative Transpose perms, vmap mask crash, >2 GB → uniform f16, parity
  numbers): converter taxonomy H/I + `verified_exports.md` (smollm2/falcon-h1/lfm2 entry) — not
  repeated here.
