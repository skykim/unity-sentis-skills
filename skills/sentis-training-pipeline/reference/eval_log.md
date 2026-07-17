# Eval log — separated-axis findings (qualitative)

> 🔴 **Recording rule (same as the profiling measurement log): NO run-specific scores.**
> Percentages/accuracies/WER/mAP from one dataset + one run don't transfer and go stale;
> record the SPLIT DESIGN, the per-axis VERDICT (failing / passing / improved / regressed),
> and what changed between runs. When a number is needed, re-run the eval harness on the
> current data — never quote this file as a result.

## FunctionGemma-270m-it — KO tool-calling LoRA (case file: models/functiongemma.md)

Held-out set: **86 NEW phrasings** (74 in-scope + 12 OOS), authored disjoint from train and split
BEFORE training (scripted generation + eval harness — kept in the project workspace, not this skill). 🔴 The held-out verdicts are the honest generalization record;
the curated deploy gate is a GATE, never quote it as generalization.

| Axis | Base | Fine-tuned (v1, deployed) | Verdict |
|---|---|---|---|
| Function selection (held-out) | failing | **passing, large gain** | the honest headline axis |
| Argument extraction (held-out) | failing | improved, but clearly weaker than selection | diversify phrasings; expect a gap |
| OOS rejection (held-out) | perfect | **REGRESSED hard** | ⚠ runtime gate (confidence/whitelist) required |
| Curated deploy gate (6 scene commands, scripted check) | fails most | passes ALL | name AND argument exact — demo gate only |

- **v3 retrain negative result**: raising the OOS share of train + 1 epoch did NOT recover OOS
  rejection (it read WORSE) — but the OOS axis is tiny (n=12, seed-noise range); a verdict on
  "more negatives" as an approach would need repeat runs / a bigger OOS set.
  v1 stays deployed (the deployed f16 `.sentis` was never re-exported from v3).
- Scale: ~569 train / 77 val / 86 held-out; 5 tactical functions; paraphrase diversity + OOS negatives.
- 1 epoch already lifted the primary task from failing to passing (a few more used for margin).

## Whisper-tiny — KO zero-shot baseline (case file: models/whisper.md)

- Measured Korean zero-shot FAILED most of the project command set → fine-tuning required
  ("multilingual" on the model card ≠ works; the scout skill Q3 rule derives from this).

## General findings (why SKILL.md's rules exist)

1. Primary-task gains generalize to held-out; quote the HELD-OUT verdict, never the curated demo score.
2. Secondary extraction (arguments/slots) generalizes worse than primary selection — expect a gap.
3. A capability absent from the positives can regress hard (OOS above) — plan a runtime gate,
   don't assume more training data fixes it.

## Append template (per run)

`### <model> — <run id>` : split design (train/val/held-out sizes, negatives included) ·
epochs/LR/method · per-axis VERDICTS (base vs FT: failing/passing/improved/regressed) ·
verdict + what changed next run.
