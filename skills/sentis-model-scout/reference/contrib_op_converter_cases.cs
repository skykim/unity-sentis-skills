// TWIN COPY: identical copies live in sentis-model-scout/reference/ and
// sentis-model-converter/reference/ — any update must be applied to BOTH.
// ============================================================================
// Sentis 2.6 — ONNXModelConverter custom cases for com.microsoft contrib ops
// (sentis-model-scout skill §2.6 — the custom-converter path)
//
// WHAT: verbatim, WORKING case blocks that teach the Sentis ONNX importer four
// common ORT contrib ops, so an ORT-optimized prebuilt ONNX imports AS-IS
// (no eager re-export needed):
//   SimplifiedLayerNormalization      -> RMSNormalization
//   SkipSimplifiedLayerNormalization  -> Add(+bias) + RMSNormalization (4 outputs)
//   RotaryEmbedding                   -> primitive decomposition (⚠ interleaved=1 unsupported)
//   GroupQueryAttention               -> full GQA build (KV concat, head tiling,
//                                        causal mask, softmax; outputs attn + present KV)
//
// HOW TO APPLY (⚠ the OnNode dispatch layout CHANGED between versions — 2.5.0 = ONE edit, 2.6.1 = TWO):
//  1. Embed the package: copy Library/PackageCache/com.unity.ai.inference@<ver>/
//     -> Packages/com.unity.ai.inference/  (Unity picks the local copy up as an
//     embedded package; you now own — and must maintain — this fork per version).
//  2. Open Packages/com.unity.ai.inference/Editor/ONNX/ONNXModelConverter.cs. Check which
//     dispatch style the OnNode(...) switch uses:
//     • 2.5.0-style — switch is on the op-type STRING: paste the cases below just BEFORE the
//       `default: Warn(..., "Unsupported ONNX Operator...")` label. (single edit — done.)
//     • 2.6.1-style — the switch is on the ONNXOperatorType ENUM, and contrib ops map to
//       ONNXOperatorType.Unknown (they'd hit `default` and throw). So TWO edits:
//        (a) right after `var opType = MapOperatorType(opTypeString);` and BEFORE `switch (opType)`,
//            insert a `switch (opTypeString) { <the 4 cases below, each ending in `return;`> }`.
//            Matched ops return early; unmatched fall through to the enum switch.
//        (b) 🔴 ALSO whitelist the 4 op-type strings in the PRE-VALIDATION pass ValidateOnnxGraph
//            — the `if (!IsOperatorSupported(node.OpType))` loop (~line 2211) throws "Model contains
//            unsupported operator(s)" BEFORE OnNode ever runs. Add a `static readonly HashSet<string>`
//            of the 4 names and change the guard to `!IsOperatorSupported(x) && !k_CustomOps.Contains(x)`.
//            Skip (b) and the import fails at validation; the OnNode cases are never reached.
//     Cases use only in-scope members: node, gm (GraphModule), GetInput, SetOutput, Warn, Node,
//     DataType — no extra usings. GraphModule 2.6.1 API is signature-compatible with these cases.
//  3. Reimport the .onnx. MANDATORY: ORT triple-parity (converter §7) — an importer mapping can be
//     subtly wrong like a stock one. NOTE: these cases RUN ON GPUCompute too (verified FastVLM 2.6.1:
//     no crash, no CPU-fallback) — pick the backend by measured speed, not by fear of the custom ops.
//
// ORIGIN: verified Sky-Kim/fastvlm-0.5b-unity (2.5.0) AND reproduced+triple-parity on 2.6.1 (this project).
// LIMITS: RotaryEmbedding interleaved=1 not supported (warns; results wrong).
//         GroupQueryAttention assumes causal masking; no attention_bias input.
// ============================================================================

                //Custom operators
                case "SimplifiedLayerNormalization":
                {
                    var epsilon = node.GetOptionalFloat("epsilon", 1e-5f);
                    SetOutput(gm.RMSNormalization(GetInput(0), GetInput(1), epsilon));
                    return;
                }
                case "SkipSimplifiedLayerNormalization":
                {
                    var epsilon = node.GetOptionalFloat("epsilon", 1e-5f);
                    var input = GetInput(0);
                    var skip = GetInput(1);
                    var gamma = GetInput(2);
                    var bias = GetInput(3);

                    var skipSum = gm.Add(input, skip);
                    if (bias != null)
                        skipSum = gm.Add(skipSum, bias);

                    var normalized = gm.RMSNormalization(skipSum, gamma, epsilon);
                    SetOutput(normalized, 0);
                    SetOutput(normalized, 1);
                    SetOutput(normalized, 2);
                    SetOutput(skipSum, 3);
                    return;
                }
                case "RotaryEmbedding":
                {
                    var input = GetInput(0);
                    var positionIds = GetInput(1);
                    var cosCache = GetInput(2);
                    var sinCache = GetInput(3);

                    var interleaved = node.GetOptionalInt("interleaved", 0);
                    if (interleaved != 0)
                        Warn(WarningType.Warning, "RotaryEmbedding: interleaved=1 is not supported, results may be incorrect.");

                    var rotaryDim = node.GetOptionalInt("rotary_embedding_dim", 0);

                    var posIdsShape = gm.Shape(positionIds, 0, 8);
                    var posIdsSize = gm.ReduceProd(posIdsShape, null, false, false);
                    var isScalar = gm.LessOrEqual(posIdsSize, gm.Constant(1));

                    var seqLen = gm.Slice(gm.Shape(input, 0, 3), gm.Constant(new[] { 1 }), gm.Constant(new[] { 2 }), null, null);
                    var seqLenScalar = gm.Squeeze(seqLen, null);
                    var posFlat = gm.Reshape(positionIds, gm.Constant(new[] { -1 }), false);
                    var posIdBase = gm.Slice(posFlat, gm.Constant(new[] { 0 }), gm.Constant(new[] { 1 }), null, null);
                    var posRange = gm.Add(posIdBase, gm.Range(gm.Constant(0), seqLenScalar, gm.Constant(1)));
                    var effectivePositionIds = gm.Where(isScalar, posRange, positionIds);

                    var cosValsGathered = gm.Gather(cosCache, effectivePositionIds, 0);
                    var sinValsGathered = gm.Gather(sinCache, effectivePositionIds, 0);

                    Node toRotate = input;
                    Node notRotated = null;
                    if (rotaryDim > 0)
                    {
                        var splitSizes = gm.Constant(new[] { rotaryDim, -1 });
                        var parts = gm.Split(input, splitSizes, -1, 2);
                        toRotate = parts[0];
                        notRotated = parts[1];
                    }

                    var headDimHalfNode = gm.Slice(gm.Shape(cosCache, 0, 2), gm.Constant(new[] { 1 }), gm.Constant(new[] { 2 }), null, null);

                    var inputShapeOriginal = gm.Shape(toRotate, 0, 3);
                    var batchSeq = gm.Slice(inputShapeOriginal, gm.Constant(new[] { 0 }), gm.Constant(new[] { 2 }), null, null);

                    var headDimFull = gm.Mul(headDimHalfNode, gm.Constant(new[] { 2 }));
                    var shape4D = gm.Concat(new[] { batchSeq, gm.Constant(new[] { -1 }), headDimFull }, 0);
                    var input4D = gm.Reshape(toRotate, shape4D, false);

                    var headHalves = gm.Split(input4D, null, -1, 2);
                    var x1_4d = headHalves[0];
                    var x2_4d = headHalves[1];

                    var cosShapeOriginal = gm.Shape(cosValsGathered, 0, 3);
                    var cosShape4D = gm.Concat(new[] {
                        gm.Slice(cosShapeOriginal, gm.Constant(new[] { 0 }), gm.Constant(new[] { 2 }), null, null),
                        gm.Constant(new[] { 1 }),
                        headDimHalfNode
                    }, 0);

                    var cos_4d = gm.Reshape(cosValsGathered, cosShape4D, false);
                    var sin_4d = gm.Reshape(sinValsGathered, cosShape4D, false);

                    var y1_4d = gm.Sub(gm.Mul(x1_4d, cos_4d), gm.Mul(x2_4d, sin_4d));
                    var y2_4d = gm.Add(gm.Mul(x2_4d, cos_4d), gm.Mul(x1_4d, sin_4d));

                    var rotated4D = gm.Concat(new[] { y1_4d, y2_4d }, -1);

                    var rotated = gm.Reshape(rotated4D, inputShapeOriginal, false);

                    if (notRotated != null)
                        SetOutput(gm.Concat(new[] { rotated, notRotated }, -1));
                    else
                        SetOutput(rotated);

                    return;
                }
                case "GroupQueryAttention":
                {
                    var numHeads = node.GetRequiredInt("num_heads");
                    var kvNumHeads = node.GetRequiredInt("kv_num_heads");
                    var scale = node.GetOptionalFloat("scale", 0f);

                    var query = GetInput(0);
                    var key = GetInput(1);
                    var value = GetInput(2);
                    var pastKey = GetInput(3);
                    var pastValue = GetInput(4);

                    var batchSeqDim = gm.Shape(query, 0, 2);
                    var hiddenDim = gm.Shape(query, 2, 3);

                    var numHeadsConst = gm.Constant(new[] { numHeads });
                    var kvNumHeadsConst = gm.Constant(new[] { kvNumHeads });

                    var headSize = gm.Div(hiddenDim, numHeadsConst);

                    var qShapeNode = gm.Concat(new[] { batchSeqDim, numHeadsConst, headSize }, 0);
                    var qReshaped = gm.Reshape(query, qShapeNode, false);
                    var qTransposed = gm.Transpose(qReshaped, new[] { 0, 2, 1, 3 });

                    var kShapeNode = gm.Concat(new[] { batchSeqDim, kvNumHeadsConst, headSize }, 0);
                    var kReshaped = gm.Reshape(key, kShapeNode, false);
                    var kTransposed = gm.Transpose(kReshaped, new[] { 0, 2, 1, 3 });

                    var vShapeNode = gm.Concat(new[] { batchSeqDim, kvNumHeadsConst, headSize }, 0);
                    var vReshaped = gm.Reshape(value, vShapeNode, false);
                    var vTransposed = gm.Transpose(vReshaped, new[] { 0, 2, 1, 3 });

                    Node presentKey = kTransposed;
                    Node presentValue = vTransposed;

                    if (pastKey != null)
                    {
                        presentKey = gm.Concat(new[] { pastKey, kTransposed }, 2);
                        presentValue = gm.Concat(new[] { pastValue, vTransposed }, 2);
                    }

                    var headRatio = numHeads / kvNumHeads;
                    var headRatioConst = gm.Constant(new[] { headRatio });
                    var one = gm.Constant(new[] { 1 });

                    var kvShape = gm.Shape(presentKey, 0, 4);
                    var batchDim = gm.Slice(kvShape, gm.Constant(new[] { 0 }), gm.Constant(new[] { 1 }), null, null);
                    var totalSeqDim = gm.Slice(kvShape, gm.Constant(new[] { 2 }), gm.Constant(new[] { 3 }), null, null);
                    var headSizeDim = gm.Slice(kvShape, gm.Constant(new[] { 3 }), gm.Constant(new[] { 4 }), null, null);

                    var kExpandedShape = gm.Concat(new[] { batchDim, kvNumHeadsConst, one, totalSeqDim, headSizeDim }, 0);
                    var kExpanded = gm.Reshape(presentKey, kExpandedShape, false);
                    var kTileRepeats = gm.Concat(new[] { one, one, headRatioConst, one, one }, 0);
                    var kTiled = gm.Tile(kExpanded, kTileRepeats);
                    var kBroadcastedShape = gm.Concat(new[] { batchDim, numHeadsConst, totalSeqDim, headSizeDim }, 0);
                    var kBroadcasted = gm.Reshape(kTiled, kBroadcastedShape, false);

                    var vExpandedShape = gm.Concat(new[] { batchDim, kvNumHeadsConst, one, totalSeqDim, headSizeDim }, 0);
                    var vExpanded = gm.Reshape(presentValue, vExpandedShape, false);
                    var vTileRepeats = gm.Concat(new[] { one, one, headRatioConst, one, one }, 0);
                    var vTiled = gm.Tile(vExpanded, vTileRepeats);
                    var vBroadcastedShape = gm.Concat(new[] { batchDim, numHeadsConst, totalSeqDim, headSizeDim }, 0);
                    var vBroadcasted = gm.Reshape(vTiled, vBroadcastedShape, false);

                    var kTransposedForAttn = gm.Transpose(kBroadcasted, new[] { 0, 1, 3, 2 });
                    var scores = gm.MatMul(qTransposed, kTransposedForAttn);

                    if (scale > 0)
                    {
                        var scaleConst = gm.Constant(scale);
                        scores = gm.Mul(scores, scaleConst);
                    }
                    else
                    {
                        var headSizeFloat = gm.Cast(headSize, DataType.Float);
                        var headSizeScalar = gm.Squeeze(headSizeFloat, null);
                        var invSqrtHead = gm.Div(gm.Constant(1.0f), gm.Sqrt(headSizeScalar));
                        scores = gm.Mul(scores, invSqrtHead);
                    }

                    var seqDim = gm.Slice(batchSeqDim, gm.Constant(new[] { 1 }), gm.Constant(new[] { 2 }), null, null);
                    var seqDimScalar = gm.Squeeze(seqDim, null);
                    var totalSeqDimScalar = gm.Squeeze(totalSeqDim, null);
                    var pastSeqDim = gm.Sub(totalSeqDimScalar, seqDimScalar);
                    var rowIdx = gm.Add(gm.Unsqueeze(gm.Range(gm.Constant(0), seqDimScalar, gm.Constant(1)), gm.Constant(new[] { 1 })), pastSeqDim);
                    var colIdx = gm.Unsqueeze(gm.Range(gm.Constant(0), totalSeqDimScalar, gm.Constant(1)), gm.Constant(new[] { 0 }));
                    var causalMask = gm.GreaterOrEqual(rowIdx, colIdx);
                    var negInf = gm.Constant(float.NegativeInfinity);
                    scores = gm.Where(causalMask, scores, negInf);

                    var attnWeights = gm.Softmax(scores, -1);

                    var attnOutput = gm.MatMul(attnWeights, vBroadcasted);

                    var outputTransposed = gm.Transpose(attnOutput, new[] { 0, 2, 1, 3 });

                    var outputShape = gm.Concat(new[] { batchSeqDim, hiddenDim }, 0);
                    var output = gm.Reshape(outputTransposed, outputShape, false);

                    SetOutput(output, 0);
                    SetOutput(presentKey, 1);
                    SetOutput(presentValue, 2);
                    return;
                }
