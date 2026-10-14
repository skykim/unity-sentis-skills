# Sentis 2.6.1 — official supported/unsupported lists (bundled copy)

> TWIN COPY: this file exists identically in `sentis-model-scout/reference/` and
> `sentis-model-converter/reference/` — any update must be applied to BOTH copies.

> Source: docs.unity3d.com com.unity.ai.inference@2.6 manual, `supported-operators.html` +
> `supported-models.html`. **Re-fetch when the package version changes** —
> this file is a snapshot for offline judging.

## Model-level constraints (supported-models)
- ONNX opset **7–25** (outside may import, unpredictable). LiteRT and PyTorch `.pt2` also import.
- NOT supported: tensors with **>8 dims**, **sparse** input tensors/constants, **string** tensors,
  **complex** tensors. bool converts to float/int on import (memory grows).

## Officially UNSUPPORTED ONNX operators (2.6 — a graph containing these fails as-is)
AffineGrid · Attention · BitShift · CenterCropPad · Col2Im · ConcatFromSequence · ConvInteger ·
DeformConv · DequantizeLinear · Det · DynamicQuantizeLinear · EyeLike · GlobalLpPool ·
GroupNormalization · GRU · **If** · ImageDecoder · **Loop** · LpNormalization · LpPool ·
MatMulInteger · MaxRoiPool · MaxUnpool · MeanVarianceNormalization · NegativeLogLikelihoodLoss ·
Optional · OptionalGetElement · OptionalHasElement · QLinearConv · QLinearMatMul · QuantizeLinear ·
RegexFullMatch · ReverseSequence · **RNN** · **RotaryEmbedding** (even in the standard domain!) · **Scan** ·
SequenceAt · SequenceConstruct · SequenceEmpty · SequenceErase · SequenceInsert · SequenceLength ·
SequenceMap · SoftmaxCrossEntropyLoss · SplitToSequence · StringConcat · StringNormalizer ·
StringSplit · TensorScatter · TfIdfVectorizer · Unique
- ⚠ Note: **LSTM IS supported** (CPU/GPUCompute; not GPUPixel), but GRU/RNN are not.
- The quantized-op family (QLinear*, *QuantizeLinear, MatMulInteger, ConvInteger) is entirely out
  → upstream INT8/4-bit ONNX cannot import (Sentis runtime quantization is Float16/Uint8 only).

## Supported operators — only those with caveats (full list in the source; un-annotated ops mostly support float/int)
| Op | Constraint |
|---|---|
| AveragePool | `ceil_mode`·`count_include_pad` unsupported; GPU: 1D/2D only |
| MaxPool | `ceil_mode`·`dilations`·`storage_order` unsupported; GPU: 1D/2D only |
| BatchNormalization | `momentum`·`spatial`·`training_mode` unsupported |
| Resize | `cubic_coeff_a`·`exclude_outside`·`extrapolation_value`·`roi`·`half_pixel_symmetric` unsupported |
| Constant | `sparse_value`·`value_string(s)` unsupported |
| ConvTranspose | `output_shape` unsupported |
| Einsum | GPUCompute: only 1–2 inputs; GPUPixel unsupported. 🔴 **2.6.1 silent layout bug** (verified, not in the official docs): see below |
| Compress / NonZero / LRN | **CPU only** |
| LSTM | CPU/GPUCompute only (no GPUPixel) |
| TopK / NonMaxSuppression | not on GPUPixel |
| IsInf / IsNaN | Inf/NaN unsupported on GPUPixel |
| ScatterElements | ScatterReductionMode unavailable on GPUCompute |
| Dropout→Identity · Mean→Add+ScalarMad · Sum→Add · Scatter→ScatterElements · Upsample→Resize | mapped to other layers |

### 🔴 Einsum output-layout bug (Sentis 2.6.1, verified — `EinsumToMatMulPass`)
At import, every 2-operand Einsum (no repeated label, every non-output label in both operands)
is rewritten to `Transpose → MatMul → Reshape → Transpose`, with the MatMul result in the order
`[broadcast dims | A-only output dims | B-only output dims]` (each group sorted by output
position). The final transpose uses the **inverse** of the permutation it needs. So the output is
wrong whenever that permutation is **not an involution** (a 3+-cycle); plain swaps are unaffected.
- **Silent**: 0 import errors, no exception, shape usually right, values correct but scrambled
  (sorted-value diff ~1e-6). Same on CPU / GPUCompute / GPUPixel — it is a graph rewrite.
- Hit: `bik,bkj->jbi`, `bij,bjk->kbi`, `bhqd,bhkd->bqkh`, **`bchw,bnc->bnhw`** (RF-DETR-Seg
  mask head, rfdetr ≤1.11.1). Not hit: `bhqd,bhkd->bhqk`, `bqhd,bkhd->bhqk`, `bhqk,bkhd->bqhd`,
  `bnd,dk->bnk`, `btd,bsd->tbs` — most attention einsums are safe.
- Rule verified 40/40 on a random-equation fuzz; a 2-line fix (Transpose by `permutation`, reshape
  by `inversePermutation`) makes all pass. `scan_onnx.py` flags affected equations.
- Fix without patching the package: rewrite the contraction as `matmul` + explicit `permute`
  before export (`sentis-model-converter` §6.5).

Audio/signal ops on the supported list (used in this project): **STFT, DFT, HannWindow, HammingWindow,
BlackmanWindow, MelWeightMatrix** (but see `sentis-model-converter/reference/verified_exports.md` — whisper log-mel — for the STFT `onesided=true` bug).
**RMSNormalization is also supported** — it is the target the contrib-op custom converter (§2.6) maps to.

## Sentis-only layers (created by the importer/optimizer — cannot be written directly in ONNX)
Atan2 · BroadcastArgs · Dense · DequantizeUint8 · FloorDiv · **Gelu · GeluFast** · MatMul2D ·
MoveDim · Narrow · NotEqual · RandomChoice · Relu6 · ScalarMad · Select · SliceSet · Square ·
TrueDiv · ScaleBias
- ⚠ ONNX `Gelu` is not in the official table but DOES import (mapped to erf Gelu; the
  **`approximate='tanh'` attribute is silently ignored** — the killer trap; fix = decompose,
  `sentis-model-converter` §6.2 / §8 class C).
  An example of "not in the table ≠ import failure" — the final verdict is import + parity.

## Verified-supported ops used in-project (not caveated, confirmed by import + parity)
- **CumSum, Trilu** — the Mamba2 naive SSM path (segment_sum = masked cumsum) imports and runs
  token-exact (Falcon-H1-0.5B no-cache forward, 2.6.1). Confirms the "un-annotated ops mostly work"
  rule for these two, which gate any SSM/state-space no-cache export.
- **Softplus, Exp, Where, Pad, Expand, Tile** — same graph, all fine.
- **Conv (1-D causal)** — gated short-conv token-mixers (LFM2-350M) import as plain `Conv`.
