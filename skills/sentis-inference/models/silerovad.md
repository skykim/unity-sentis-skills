# VERIFIED: Silero-VAD (v5, 16 kHz voice-activity detection) — Sentis end-to-end PASS

> Part of the `sentis-inference` skill. Read together with the core SKILL.md facts.
> Audio-input model → obeys SKILL.md "Audio / microphone input": REAL-TIME `Microphone`, `ProcessSamples()`
> seam, state carry, debounce. Stateful → verify on SEQUENCES, not one frame.

Speech reads ~1, silence ~0; ORT parity 1.9e-9.

## I/O contract (🔴 parity-critical — drives the C#)
- Input `input [1,576] f32` = **64-sample context ++ 512 new samples** (NOT 512 alone). Context = the last
  64 samples of the previous hop, carried across frames, zeroed on Reset. Hop = 512 (= 32 ms @ 16 kHz).
  🔴 **Dropping the 64-context makes speech read ~0.00** (looks like a dead mic) — the single most common bug.
- `state [2,1,128]` f32 = LSTM state, carried across hops, zeroed on Reset.
- Outputs: `output [1,1]` = speech probability, `stateN [2,1,128]` = next LSTM state (feed back next hop).
- `SetInput(name,tensor)` + `Schedule()` (don't rely on positional order); read `output`, clone `stateN` to own it.

## Mic capture trap (macOS)
- **macOS built-in mic does NOT support 16 kHz** (caps min 44100). Requesting 16000 yields a clip that
  MIS-reports `frequency=16000` while capturing at native rate → garbage samples → prob ~0. Request a
  device-supported rate and **resample to 16 kHz** before the 512-hop framing.

## Backend
- **CPU (Burst)** — measured **decisively faster than GPUCompute** for this tiny per-frame graph (measured evidence: `sentis-profiling` measurements §18).
  A per-hop graph read back every frame: exactly the "tiny/readback → CPU" rule (SKILL.md).

## Export (conversion detail — full recipe in `sentis-model-converter`)
- Trace the `_model` submodule of `silero_vad.jit` at `[1,576]` → onnxsim fold at fixed shapes (removes the
  25 sample-rate `If` branches) → import with 0 unsupported ops. Parity 1.9e-9 vs ORT.
