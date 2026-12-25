# Text-to-SQL: fine-tuning Qwen2.5-0.5B with LoRA, built by hand

An English question plus a table schema go in; one SQLite query comes out. This project fine-tunes **Qwen2.5-0.5B-Instruct** on [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) with a **hand-written LoRA layer and training loop** (no `Trainer`, no `peft`), on a free Kaggle T4.

## Results

Scored once on 1,000 held-out test questions:

| | Base model | Fine-tuned |
|---|---|---|
| Execution match (same rows returned) | 58.9% | **80.8%** |
| Exact match (normalised text) | 50.2% | **75.5%** |
| SQL that runs in SQLite | 94.6% | **98.1%** |

- **Small training run:** 1,081,344 trainable parameters (0.22% of the model), 8,000 rows, 1 epoch.
- **Some "errors" are not the model's:** of 30 remaining dev-set misses read by hand, 43% were right answers scored wrong, because of a bad reference answer or a scorer that was too strict about text.
- **Limits:** most questions are simple and use one table, and the schemas list only the columns each query needs.

## How it was built

This was a learning project with Claude as a tutor. Claude wrote the staged plan and most of the plumbing; I wrote the core pieces (marked ✍️ in the plan) and wrote predictions down before running most experiments.

| Stage | What it covers | Notes |
|---|---|---|
| 1–3 | Data checks, eval harness, zero-shot baseline | [Stage plan](text-to-sql-stage-plan.md) |
| 4 | Turning rows into training examples, with the prompt masked | [Stage 4](stage-4-notes.md) |
| 5 | Memorising 8 rows to test the training code | [Stage 5](stage-5-notes.md) |
| 6 | LoRA by hand | [Stage 6](stage-6-notes.md) |
| 7 | The real training run, and a loss spike fixed with gradient clipping | [Stage 7](stage-7-notes.md) |
| 8 | Error analysis, execution match, test score | [Stage 8](stage-8-notes.md) |
| 9–10 | `peft`, QLoRA on a 1.5B model, final write-up | Not started |

## What's here

| Path | What it is |
|---|---|
| [text-to-sql-learning.ipynb](text-to-sql-learning.ipynb) | All the code for stages 1–8, with outputs |
| [text-to-sql-stage-plan.md](text-to-sql-stage-plan.md) | The 10-stage plan, with the result of each step |
| [frozen/](frozen/) | Dev and test sets, cleaned training rows, model answers, LoRA weights and training histories |
| [carousel/](carousel/) | Slides about the project: [PDF](carousel/carousel.pdf) and the script that builds them |
| [linkedin-carousel-plan.md](linkedin-carousel-plan.md) | Outline for the slides |
| `kernel-metadata.json` | Settings for pushing the notebook to Kaggle |

`frozen/lora_best_run2.pt` is the final model. It holds only the LoRA matrices and fits the notebook's own `LoRALinear` class, not `peft`.

## Run it

**On Kaggle:** open the notebook with a T4 GPU and attach the `maratheabhishek/text-to-sql-frozen` dataset, or upload the files in `frozen/` as your own dataset. Run All takes about 10 minutes, because the long steps load saved results.

**Locally** (tested on an Apple M4, Python 3.12), from this folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch transformers datasets pandas matplotlib ipykernel
```

Open the notebook with that environment and run the cells for the stage you want, starting with the settings cell. Avoid Run All locally, since Stage 5 trains the full model. The notebook finds the saved results in `frozen/`.

To retrain or regenerate answers, set the matching `RUN_*` flag in the settings cell to `True`.

## Data and licences

The data rows come from `b-mc2/sql-create-context`, which is built from WikiSQL and Spider, and keep that dataset's terms. The LoRA weights are trained on top of Qwen2.5-0.5B-Instruct (Apache 2.0).

---

← [Back to Projects](../README.md)
