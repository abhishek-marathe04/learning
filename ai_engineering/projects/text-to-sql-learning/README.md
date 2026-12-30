# Text-to-SQL: fine-tuning Qwen2.5 with LoRA, first by hand, then with QLoRA

An English question and a table schema go in; one SQLite query comes out. I fine-tuned **Qwen2.5-0.5B-Instruct** on [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) with a **LoRA layer and training loop written by hand**. I then checked that work against the `peft` library and used QLoRA to train the larger **Qwen2.5-1.5B-Instruct**. Everything ran on a free Kaggle T4 or a Mac.

**Main result:** fine-tuning took the 0.5B model from 58.9% to 80.8% correct on unseen test questions. The 1.5B model reached 84.7%.

## 1. Results

### Test set: 1,000 held-out questions, each model scored once

| Model | Execution match | Exact match | Runs in SQLite |
|---|---|---|---|
| 0.5B, not fine-tuned | 58.9% ±3.0 | 50.2% ±3.1 | 94.6% |
| 0.5B + hand-written LoRA | 80.8% ±2.4 | 75.5% ±2.7 | 98.1% |
| **1.5B + QLoRA** | **84.7% ±2.2** | **78.7% ±2.5** | **98.7%** |

- **Execution match** (lenient): the query returns the same rows as the reference answer. This is the main score.
- **Exact match** (strict): the text is the same after normalising case, spacing, quote style and trailing punctuation.
- **Runs in SQLite** is measured on the 976 questions whose reference answer runs.
- ± is the 95% margin.

The 1.5B model's lead over the fine-tuned 0.5B is **3.9 points (±1.9)** on execution match. It alone was right on 68 questions, and the 0.5B alone on 29 (sign test, p < 0.001).

### Dev set: 200 questions, used for every choice along the way

| Model | Execution match | Exact match |
|---|---|---|
| 0.5B, not fine-tuned | 61.5% | 51.0% |
| 0.5B + hand-written LoRA | 81.5% | 75.5% |
| 0.5B + LoRA from `peft` | not measured | 77.0% |
| 1.5B, not fine-tuned | 74.5%* | 64.0%* |
| 1.5B in 4-bit, not fine-tuned | 72.5%* | 60.5%* |
| 1.5B + QLoRA | 86.0% | 79.5% |

\* After removing markdown code fences from the answers. Without that step the scores are much lower (see [Surprises](#4-surprises)).

With 200 questions the margin is about ±6 points, so small gaps in this table aren't meaningful. The larger model starts out better, but the fine-tuned 0.5B scored higher than the untrained 1.5B (81.5% and 74.5%).

## 2. Method

**Data.** The dataset was split 80/10/10 with seed 42.
- One test row that also appeared in train was removed.
- About 11% of test schemas also appear in train. Those rows are tagged, and after training the 0.5B scored about the same on seen and new schemas (82.4% and 80.6%).
- Training rows were dropped if the reference SQL was broken (997), failed in SQLite (1,333), or the example was longer than 256 tokens (29). That left 60,502 rows, of which 8,000 were used for training.

**Training examples.** Each example is the full chat: system prompt, schema, question and SQL. The prompt is masked out of the loss, so the model is graded only on the SQL and the end-of-turn token. That is 18.8% of all tokens.

**Training.** The settings were the same for both models:

| Setting | Value |
|---|---|
| LoRA | r = 8, alpha = 16, no dropout, on `q_proj`, `k_proj`, `v_proj`, `o_proj` in every block |
| Trainable parameters | 1,081,344 for the 0.5B (0.22% of the model); 2,179,072 for the 1.5B |
| Data | 8,000 rows, 1 epoch, batch size 4 (2,000 steps) |
| Optimiser | AdamW, learning rate 2e-4, gradient clipping at 1.0 |
| Checkpoint | best dev exact match, at step 1,500 for both |

The 0.5B was trained in float32. For the 1.5B, the frozen base model was stored in 4-bit NF4 with double quantisation and computed in float16, while the LoRA weights stayed in float32.

**Checks on the training code**
- The model with untrained LoRA layers gives exactly the same output as the original model.
- Training on 8 rows makes the model repeat all 8 word for word.
- With the same weights loaded, my LoRA layer and `peft` give identical outputs.

**Evaluation.** The prompt, decoding (greedy, no repetition penalty) and exact-match scorer were fixed before any training. Execution match was added during error analysis. It fills 5 small random databases per question and compares the rows returned. It agreed with my hand labels on all 30 answers I had labelled.

## 3. Limitations

- **The task is easier than real text-to-SQL.** Each schema lists only the columns its query needs, and only 23 of the 1,000 test questions involve more than one table. A real database has many tables and unused columns.
- **Some reference answers are wrong.** Much of the data comes from WikiSQL, where a question about a sum can have `COUNT` as its answer. Training also teaches the model some of these mistakes.
- **Execution match uses made-up data.** The dataset has schemas but no table contents. Two different queries could return the same rows by chance.
- **"Runs in SQLite" is a weak check.** It runs the query on empty tables, so it only catches invalid SQL and wrong column names.
- **Each setup was trained once.** The margins cover the choice of questions, not how much a second training run might differ.
- **The untrained 1.5B has no test score.** On the test set, the effects of model size and fine-tuning can't be separated for that model.

## 4. Surprises

**1. The baseline was rolling dice.** Early scores on 20 questions moved between 35% and 50% from run to run. Qwen's default settings pick words at random, weighted by probability, and also penalise repeated words, which SQL needs. *Lesson: set every decoding option yourself, and check that two runs give the same answers.*

**2. A small sample made the bad data look ten times worse.** Three of the first 20 reference answers were broken (15%). Over 200 rows it was still only those three (1.5%), and in the training set it was 1.6%. *Lesson: don't make data decisions from 20 rows.*

**3. One bad update nearly ruined a training run.** At step 988 the loss jumped to 1.21, and dev exact match had dropped from 69% to 44% by step 1,000. The batch at that step was ordinary; the damage came from the update before it. Clipping the gradients removed the spike, and the best score rose from 71.0% to 75.5%. *Lesson: when the loss jumps, look at the step before.*

**4. Nearly half the "mistakes" weren't the model's.** I read 30 of the fine-tuned model's 49 misses by hand. In 13 of them (43%) the model was right and was marked wrong, because of a bad reference answer or a scorer that was too strict. For example, `rank = 3` and `rank = "3"` return the same rows. That's why execution match became the main score. *Lesson: read the failures before trying to fix the model.*

**5. The 4-bit model scored 0%, but it wasn't broken.** All 200 of its answers were wrapped in markdown code fences, which the prompt forbids and the scorer counts as wrong. With the fences removed it scored 60.5%, close to the 64.0% of the full-precision model. After fine-tuning, no answer had fences. *Lesson: when a score looks impossible, look at the raw output first.*

## 5. Reproduce it

There are three ways to do this, from quickest to slowest.

### A. Recheck the scores (seconds, no GPU)

The model answers are saved in [frozen/](frozen/), so they can be scored again without running a model. From this folder, with Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch transformers datasets peft accelerate pandas matplotlib ipykernel
```

Open [text-to-sql-learning.ipynb](text-to-sql-learning.ipynb) with that environment and run these five cells in order:

1. the settings cell (contains `def find_file`)
2. the exact-match scorer (contains `def normalize_sql`)
3. the execution-match scorer (contains `def exec_match`)
4. Stage 9, Step 5a: dev scores
5. Stage 9, Step 5b: test scores

### B. Run the whole notebook (about 10 minutes, T4 GPU)

1. Open the [notebook on Kaggle](https://www.kaggle.com/code/maratheabhishek/text-to-sql-learning) and choose a T4 GPU.
2. Attach the [`text-to-sql-frozen`](https://www.kaggle.com/datasets/maratheabhishek/text-to-sql-frozen) dataset.
3. Choose Run All. The long steps load saved results, and the notebook checks that the loaded weights give the recorded dev loss.

Avoid Run All on a Mac: Stage 5 trains the full model, and the 4-bit steps need an NVIDIA GPU.

### C. Train again (T4 GPU)

Set the matching flag in the settings cell to `True`, then choose Run All:

| Flag | What it redoes | Approximate time |
|---|---|---|
| `RUN_STAGE7_TRAINING` | 0.5B with the hand-written LoRA, with and without clipping | 30 min per run, 2 runs |
| `RUN_STAGE9_TRAINING` | 0.5B with `peft` | 35 min |
| `RUN_STAGE9_BASE15` and `RUN_STAGE9_QLORA` | 1.5B base answers and QLoRA training | 65 min |
| `RUN_TEST_GENERATION` | test answers for the 0.5B, before and after training | 30 min |

The 1.5B test answers have no flag. They are regenerated (about 33 minutes) only if `test_preds_qlora15.jsonl` is missing. If you retrain, new weights are saved in the working folder, but the saved files in `frozen/` stay as they are.

**Seeds:** 42 for the splits, the dev and test samples and the 8,000 training rows; 0 for the LoRA starting weights; 100 + epoch for the batch order. Repeating the first 0.5B run on Kaggle gave the same dev scores and losses. Different hardware or library versions may change a few answers.

**Versions**

| | Kaggle | Mac (Apple M4) |
|---|---|---|
| Python | 3.13 | 3.12 |
| transformers | 5.16.1 | 5.27.1 |
| peft | 0.20.0 | 0.22.0 |
| datasets | 4.8.5 | 5.2.0 |
| accelerate | 1.14.0 | 1.16.0 |
| bitsandbytes | 0.51.0 | not used |
| torch | Kaggle's default | 2.16.0 |

## What's in this folder

| Path | What it is |
|---|---|
| [text-to-sql-learning.ipynb](text-to-sql-learning.ipynb) | All the code. The Stage 9 Step 4 and 5 outputs are only in the Kaggle copy |
| [frozen/](frozen/) | Dev and test sets, cleaned training rows, model answers, LoRA weights and training histories |
| [text-to-sql-stage-plan.md](text-to-sql-stage-plan.md) | The 10-stage plan, with the result of every step |
| Stage notes: [4](stage-4-notes.md), [5](stage-5-notes.md), [6](stage-6-notes.md), [7](stage-7-notes.md), [8](stage-8-notes.md) | Detailed notes on training examples, the 8-row test, LoRA, the training run and error analysis |
| `kernel-metadata.json` | Settings for pushing the notebook to Kaggle |

The final weights are `frozen/lora_best_run2.pt` (0.5B, fits the notebook's own `LoRALinear` class) and `frozen/lora_best_qlora15.pt` (1.5B, fits `peft`). Both contain only the LoRA matrices.

## How it was built

This was a learning project with Claude as a tutor. Claude wrote the staged plan and most of the code; I wrote several core pieces, such as the training loop, and labelled the errors by hand. For most experiments I wrote down a prediction before running them.

## Data and licences

The data rows come from `b-mc2/sql-create-context`, which is built from WikiSQL and Spider, and keep that dataset's terms. The LoRA weights are trained on top of Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct (Apache 2.0).

---

← [Back to Projects](../README.md)
