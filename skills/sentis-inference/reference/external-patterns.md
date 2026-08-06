# Verified EXTERNAL patterns — official Unity samples / HF `unity` org

> Extracted from SKILL.md (progressive disclosure). Read when writing an LLM decode
> loop, a zero-readback CV pipeline, or targeting mobile. Section numbers (§1–§6)
> are referenced from SKILL.md.

Source-verified in official code (URLs at bottom); ✅ = official sample, adopt freely —
but re-measure on target before shipping (this project has not A/B'd all of them).

**1. 🔴 On-GPU KV cache — never `ReadbackAndClone` the KV per step.** ✅ (RunWhisper.cs)
- **Two-worker split** (prefill + 1-token decode, the Whisper export pattern): pass KV
  tensors worker-to-worker directly — no readback:
  ```csharp
  decoder2.SetInput("past_key_values.0.decoder.key", decoder1.PeekOutput("present.0.decoder.key"));
  ```
  (A PeekOutput view is a valid *input* to another worker; it stays valid until the
  *producing* worker is rescheduled.)
- **Single-worker loop** (gemma3.md style): replace the per-step clone with
  `worker.CopyOutput("present.N.key", ref kvBuf)` — CopyOutput **schedules an on-backend
  copy** (no CPU sync). Double-buffer (presents → B while pasts fed from A, then swap) OR — simpler and
  capacity-safe — pass a `null` ref so CopyOutput allocates an exact-shape `CloneEmpty` each step (no
  Reshape-capacity assert; feed it as next past, dispose the previous). ✅ **A/B'd in-project (FunctionGemma):
  measurably faster per command, token-exact parity** — see `sentis-profiling measurements.md §9c-2`.

**2. Bake argmax / sampling into the graph — readback = 1 int.** ✅
```csharp
// (a) standalone GPU-argmax "model" run as a 2nd worker on the logits (RunWhisper.cs):
var g = new FunctionalGraph();
var logitsIn = g.AddInput(DataType.Float, new DynamicTensorShape(1, 1, 51865));
var argmaxWorker = new Worker(g.Compile(Functional.ArgMax(logitsIn, -1, false)), backend);
argmaxWorker.Schedule(decoder.PeekOutput("logits"));   // GPU→GPU, then read 1 int
// (b) in-graph last-token slice + temperature + sampling (RunTinyStories.cs):
var row = Functional.Select(Functional.Forward(model, x)[0], 1, curTokenIdxInput); // slice in-graph
var sampled = Functional.Multinomial(temperature * row, 1);                        // sample in-graph
```

**3. Persistent pinned token tensor — zero per-token allocation.** ✅ (RunWhisper.cs)
```csharp
tokens = new Tensor<int>(new TensorShape(1, maxTokens));  // once, max size
ComputeTensorData.Pin(tokens);                            // force GPU residency
tokens.Reshape(new TensorShape(1, n));                    // logical resize, no realloc
tokens.dataOnBackend.Upload<int>(ids, n);                 // NativeArray → GPU
```

**4. All-GPU CV pipeline — zero-readback loop.** ✅ (BlazeDetection / DepthEstimation samples)
- Custom pre-proc (crop/letterbox) via compute shader writing straight into the input
  tensor: `var td = ComputeTensorData.Pin(inputTensor, clearOnInit: false);
  shader.SetBuffer(k, "Optr", td.buffer);` — replaces TextureConverter when you need a
  custom transform.
- Post-proc baked in-graph: `Functional.NMS` + `Functional.IndexSelect` + anchors as
  `Functional.Constant`; normalization like `2*input - 1` in `Functional.Forward` call.
- Display without CPU: `TextureConverter.RenderToTexture(outTensor, rt, transform)`.
- Multiple outputs: start ALL `ReadbackAndCloneAsync()` calls first, then await them
  (concurrent readbacks), instead of awaiting one by one.

**5. Burst post-processing on CPU tensors.** ✅ (package samples)
`CPUTensorData.Pin(tensor)` exposes the data to Burst jobs; chain with its `.fence`
(read-dep) / `.reuse` (write-dep) `JobHandle`s. Zero-copy reads:
`AsReadOnlyNativeArray()` / `AsReadOnlySpan()` once `IsReadbackRequestDone()` — ⚠ done ≠
succeeded; an invalidated request also reports done (`optimization-rules.md` §4 poll-form trap).

**6. Mobile traps (⚠ second-hand: team threads / Meta docs, date unknown, NOT reproduced in this
project — re-check against current drivers/package before relying on any of these).**
- Android: use **Vulkan** — OpenGL ES gives wrong results (team-confirmed thread).
- ONNX `NonMaxSuppression` runs **on CPU even under GPUCompute** (Meta Quest docs; Meta
  ships a compute-shader NMS replacement). Prefer baking `Functional.NMS` (§4) and measure.
- Mali GPUs: a built-in `Resize` kernel uses 512-thread workgroups > some device limits →
  crashes on device while fine in editor. Test texture↔tensor paths on min-spec early.
- Sentis team guidance: designed for **few-MB models**, not LLM-scale — don't promise
  big-model performance on mobile.

Sources: `huggingface.co/unity/inference-engine-whisper-tiny` (RunWhisper.cs),
`huggingface.co/unity/inference-engine-tiny-stories` (RunTinyStories.cs),
`github.com/Unity-Technologies/sentis-samples` (BlazeDetectionSample/BlazeUtils.cs,
FaceDetection.cs; DepthEstimationSample/InferenceWebcam.cs), Meta Horizon "Unity
Inference Engine" docs, Unity Discussions (Sentis team posts).
