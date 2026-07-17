# onnx-graphsurgeon — API notes + Sentis surgery recipes

> Source: NVIDIA/TensorRT `tools/onnx-graphsurgeon` README.
> Install: `pip install onnx_graphsurgeon --extra-index-url https://pypi.ngc.nvidia.com`
> (also mirrored on PyPI as `onnx-graphsurgeon`).
> Bundled toolkit for the common operations: `scripts/gs_surgery.py` — use it before writing
> custom code. Custom scripts belong here only for genuinely graph-specific rewiring.

## API in 60 seconds

```python
import onnx, onnx_graphsurgeon as gs
graph = gs.import_onnx(onnx.load("model.onnx"))   # → IR: Graph / Node / Variable / Constant
...
onnx.save(gs.export_onnx(graph.cleanup().toposort()), "model.onnx")
```
- **Tensors**: `gs.Constant` (numpy-backed, values lazy-loaded) vs `gs.Variable`
  (dtype/shape only). Tensor `.inputs`/`.outputs` are Nodes; Node `.inputs`/`.outputs`
  are Tensors.
- **Linked editing**: modifying a tensor's `outputs` auto-updates the consumer node's
  `inputs` (and vice versa) — you edit ONE side of a connection, not both.
- `graph.tensors()` → `{name: tensor}` map (O(N) — call once, keep the dict).
- `graph.cleanup()` removes everything not reachable from `graph.outputs`;
  `toposort()` before export. **Both are how "delete a branch" actually happens**:
  disconnect it, then cleanup.
- External data: import works normally on a fully-loaded model; on export
  `convert_model_to_external_data(...)` re-externalizes — for Sentis we NEVER do that
  (weights must be inline, skill §5). Inline first, then edit.

## Recipes

### 1. Delete a node (splice it out)
```python
node = [n for n in graph.nodes if n.op == "Identity"][0]
node.outputs[0].outputs  # consumers
# reroute consumers to the node's input tensor:
for consumer in list(node.outputs[0].outputs):
    consumer.inputs = [node.inputs[0] if t is node.outputs[0] else t for t in consumer.inputs]
node.outputs.clear()     # orphan it → cleanup() drops it
graph.cleanup().toposort()
```

### 2. Replace an op with a primitive decomposition
For a linear chain (Gelu-tanh style) plain `onnx.helper` in `scripts/surgery_gelu.py` is the
simpler pattern. In gs, build the chain with `gs.Node(op=..., inputs=[...], outputs=[...])`,
append to `graph.nodes`, point the old node's output tensor at the new tail, orphan the old
node, cleanup. Constants: `gs.Constant("name", np.array(0.5, np.float32))` used directly as a
node input. **Rule (skill §6): decompose into ops Sentis computes identically to ORT.**

### 3. Extract a subgraph (pre/post-processing split)
`gs_surgery.py extract model.onnx --inputs <tensor> --outputs <tensor>` — sets `graph.inputs`
/ `graph.outputs` to existing tensors and cleans the rest. Find the cut-point tensor names in
Netron or `gs_surgery.py info`.

### 4. Pin shapes + fold accidental control flow (trap B)
`gs_surgery.py fix-shape model.onnx --set audioInput=1x480000 --simplify` — onnxsim
constant-folds the dynamic-shape `If` branches that reflect-`Pad`/`torch.stft` emit
(verified on the Whisper log-mel graph).

### 5. KV-cache injection into an existing decoder ONNX — ⚠ SKETCH, NOT YET VERIFIED
Only when the PyTorch source is unavailable (else re-export with past — skill §4a). Per layer:
1. Find the K and V projection outputs feeding the attention MatMuls (Netron; follow from the
   attention Softmax backwards).
2. Insert `past_key_values.{i}.key` / `.value` as new `gs.Variable` graph inputs
   (dtype f32, shape `[batch, kv_heads, past_seq(dynamic), head_dim]`).
3. Inject `Concat(past_k, k, axis=2)` before the attention MatMul; likewise for V.
4. Expose the concat outputs as `present.{i}.key/value` graph outputs.
5. The causal mask must cover `past_seq + seq` — if the mask is built in-graph from `Shape`
   ops it will be wrong; feed an explicit numeric mask input instead (skill §2a).
Budget a full triple-parity gate (skill §7) — compare against the source model with
`use_cache=True` if any reference implementation exists. Costs quickly approach a re-export;
treat this as the last resort it is.

### 6. Rename I/O to the C# contract
`gs_surgery.py rename-io model.onnx --map input_ids=tokens` — `sentis-inference` addresses
tensors by name; fix names at conversion time, not with C# workarounds.
