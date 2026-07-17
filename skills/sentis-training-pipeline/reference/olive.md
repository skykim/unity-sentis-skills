# Tool note: Microsoft Olive — generic SLM fine-tune

```bash
olive finetune --method qlora \
  --model_name_or_path <hf-model> \
  --data_name <hf-dataset>           # OR: --data_name json --data_files train.jsonl
  --text_template "### Q: {instruction}\n### A: {output}"   # map columns by name
```
- `olive finetune` does **LoRA and QLoRA**. Dataset = HF dataset name, or local JSON/JSONL +
  `--data_name json --data_files`. No rigid schema — you define `--text_template` with `{column}`
  placeholders.
- Advanced: wrap passes in a YAML/JSON workflow (`olive run --config wf.json`).
- **Not live-demo feasible** even for 0.5B (needs GPU, minutes–hours). Pre-bake.
- ⚠ **Do NOT use Olive's quantization passes (AWQ/AutoAWQ/INT8)** — project policy is quantization
  INSIDE Sentis only (`Float16`/`Uint8` via `ModelQuantizer`; SKILL.md §4). QLoRA here is fine — it is
  a training memory trick; adapters merge back to full precision before export.
