# unity-sentis-skills

Agent skills for **Unity Sentis** (`com.unity.ai.inference`) — five skills covering the full on-device ML pipeline, from picking a Hugging Face model to shipping and profiling it in Unity. Written in the [Agent Skills](https://agentskills.io) format (`SKILL.md` + bundled references/scripts), so they work with Claude Code, Codex, or any agent that reads markdown instructions. Every rule they encode was verified against Sentis 2.6.1 in a real project, not written from priors.

## Slides

Unite Seoul 2026 Presentation Slides: [Korean (KO)](./ko_slide.pdf) | [English (EN)](./en_slide.pdf)

## Skills

| Skill | What it owns |
|---|---|
| [`sentis-model-scout`](skills/sentis-model-scout/SKILL.md) | Find & judge HF models **before** downloading weights — size/license/language/graph-scan verdicts, fixability triage |
| [`sentis-model-converter`](skills/sentis-model-converter/SKILL.md) | Any model → Sentis-importable ONNX — exporter choice, graph surgery, weight inlining, the triple-parity gate (torch ↔ ORT ↔ Sentis) |
| [`sentis-training-pipeline`](skills/sentis-training-pipeline/SKILL.md) | HF recipe discovery → data shaping → fine-tune → quantization ORDER, plus per-model case files |
| [`sentis-inference`](skills/sentis-inference/SKILL.md) | Correct **and** fast Sentis 2.6 C# — exact 2.6 API (no Barracuda/1.x ghosts), backend choice, KV cache, demo-scene scaffolding, 14 verified model recipes |
| [`sentis-profiling`](skills/sentis-profiling/SKILL.md) | Measure & diagnose — agent-drivable warm-bench, capture-signature → lever table, the project measurement log |

## Pipeline

```
sentis-model-scout ──► sentis-model-converter ──► sentis-inference
      (find & judge)         (export / surgery / parity)      (C# runtime)
                                     ▲
        sentis-training-pipeline ────┘          sentis-profiling
        (recipe / data / fine-tune)             (measure & diagnose, pairs with inference)
```

## Install

**Claude Code / Codex / other agents** — copy `skills/` into the repo and point the agent's instructions file (e.g. `AGENTS.md`) at the relevant `SKILL.md` per task, e.g. *"For Sentis inference code, follow `skills/sentis-inference/SKILL.md`."* The skills are self-contained markdown + scripts with no Claude-specific runtime dependency.

## Requirements

- Unity 6 + `com.unity.ai.inference` 2.6.1
- Python 3.10+ with `onnx` / `onnxruntime` / `torch` for the bundled conversion scripts

## Layout

```
skills/<skill-name>/
├── SKILL.md          # the skill — general rules & trap taxonomy (fixed-size)
├── models/           # per-model verified recipes (sentis-inference)
├── reference/        # measurement log, op lists, export incantations, case files
└── scripts/          # runnable helpers (ONNX scan, surgery, ORT parity)
```

## License

[Unity Companion License](https://unity.com/legal/licenses/unity-companion-license)
