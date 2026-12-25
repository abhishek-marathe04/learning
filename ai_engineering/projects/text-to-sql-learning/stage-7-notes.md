# Stage 7 notes: the real LoRA run

**Status:** In progress: building blocks done (Steps 1–5), real run (Step 6) running
**Goal:** Train LoRA on 5–10k rows. Measure on held-out dev rows *during* training. Keep the best checkpoint.
**Done when:** dev exact match climbs above the baseline (50% on `dev_200`) and you can explain the curve's shape.

---

## Stage 6 vs Stage 7

| | Stage 6 (overfit test) | Stage 7 (real run) |
|---|---|---|
| Training rows | 8 | 5,000–10,000 |
| Goal | Prove the code works (memorise) | Teach text-to-SQL (generalise) |
| Times each row is seen | 30 | about 1–3 |
| Success | training loss ≈ 0 | dev exact match goes up |
| What we measure | training loss only | training loss + held-out dev scores |

Same machinery (`build_example`, `collate`, `LoRALinear`, loop, `evaluate`). Stage 7 adds **scale** and **measurement**.

⚠️ `lora_model` in the kernel is the overfit one. Stage 7 must start from fresh Qwen + fresh LoRA.

---

## Idea 1: memorising vs learning

- Stage 5 Step 8: training loss ≈ 0.0001, but 20 unseen dev rows scored 40% (baseline 45%). **A low training loss did not mean better SQL.**
- Training loss only measures rows the model has already seen. Learning the pattern and memorising the answers **both** make it fall.
- Fix: measure on rows the model **never trains on**, the dev set (`dev_200.jsonl`, from the validation split, with duplicates of training rows removed in Stage 1).

```
loss
 │\
 │ \  ← both fall at first (general patterns)
 │  \___
 │      \______  dev loss
 │             \_________/‾‾‾‾‾‾‾  ← dev rises: memorising has begun (overfitting)
 │       \_
 │         \____
 │              \_________  training loss (keeps falling)
 └──────────────────────────────────────── steps
                          ↑ best moment to stop
```

**Check question (answered):** training loss still falling; dev exact match 50 → 62 → 66 → 65 → 63.
- My first answer: "still improving, maybe a plateau".
- Correction: 66 → 65 → 63 is **getting worse**, not a plateau (a plateau would be 66 → 66 → 66). Training loss says "better" while dev says "worse": **overfitting**.

### Checkpoints
- **Checkpoint** = a saved copy of the weights at one moment during training (like a game save).
- Why: training overwrites the weights at every step. When training ends at step 2000, the step 1000 weights are gone unless they were saved.
- Each time we measure dev, we also save:
  ```
  step 500  → checkpoint_500   (62%)
  step 1000 → checkpoint_1000  (66%)  ← best
  step 1500 → checkpoint_1500  (65%)
  step 2000 → checkpoint_2000  (63%)
  ```
- **Which to use:** checkpoint_1000, the best **dev** score. Never pick by "last" or by training loss.
- LoRA makes this cheap: Qwen is frozen, so save only A and B = 1,081,344 numbers ≈ **4 MB** (vs ≈ 2 GB for the full model). Load = fresh Qwen + wrap + put the saved A and B back.

---

## Idea 2: batch, step, epoch

- **Batch** = a group of rows processed together. **Batch size** = how many rows are in a group.
- **Step** = one batch in → loss → backward → `optimizer.step()` → `zero_grad`. **One weight update.**
- **Epoch** = enough steps to go through **all** the rows once.

```
steps per epoch = rows ÷ batch size
total steps     = steps per epoch × epochs
```

### 12-row example, batch size 4
```
EPOCH 1
  step 1: [1 2 3 4]     → update
  step 2: [5 6 7 8]     → update
  step 3: [9 10 11 12]  → update      (all rows seen once)
EPOCH 2 (reshuffled)
  step 4: [7 2 11 5]    → update
  step 5: [1 9 12 4]    → update
  step 6: [3 10 8 6]    → update      (all rows seen twice)
```
3 steps per epoch × 2 epochs = 6 steps.

- Stage 6: 8 rows / batch 4 = 2 steps per epoch × 30 epochs = 60 steps. Each row was seen 30× → memorised.
- Stage 7: 8,000 rows / batch 4 = 2,000 steps per epoch. Each row is seen 1–2× → the model must learn the pattern.

**Check answers:**
- 6,000 rows, batch 4: 1,500 steps per epoch; 2 epochs = 3,000 ✅
- batch 8: 6,000 / 8 = **750** (I first said 500 ❌). It still sees every row ✅
- 12 rows, batch 3, 2 epochs: 4 × 2 = 8 steps ✅

### Batch size trade-off
- Bigger batch → fewer steps, smoother (averaged) gradient, **more memory**.
- Stay at **batch 4** (peak 5.5 GB in Stage 6; the T4 has ~15 GB).

### Time
Total time = total steps × seconds per step. **Measure** the seconds per step by timing the first ~20 real steps. Don't guess.

---

## Idea 3: shuffling

- Datasets are often stored in order (grouped by table or query type). Without shuffling:
  1. The model chases what it saw most recently and partly forgets earlier groups.
  2. The loss jumps when the topic switches. That's new data, not learning.
- **Shuffle** so every batch is a mix → each step pushes toward "SQL in general".
- **Reshuffle each epoch**, so the same 4 rows are never grouped together twice.
- **Fixed seed** (`seed=42`): random, but the same order on every rerun. If results change, it was your change, not a different shuffle.
- **Padding:** already handled. `collate` pads to the longest row in each batch (dynamic padding), with `attention_mask = 0` and `labels = -100` on the padding.

---

## What uses GPU memory (and how to know)

| What | Depends on | Stage 6 LoRA |
|---|---|---|
| Model weights | model size | 2.0 GB (fixed) |
| Grads + Adam state | **trainable** parameters | a few MB with LoRA (fixed) |
| Activations (kept for backward) | **batch size × sequence length** | grows with the batch |
| Logits | **batch × seq len × 151,936** | grows with the batch |

- Logits by hand, batch 4 × 196 tokens: 4 × 196 × 151,936 × 4 bytes ≈ **476 MB**. The loss makes further copies of this size.
- Measured in Stage 6: fresh 2.00 GB → after first step 2.49 GB → **peak 5.50 GB**. So one batch of 4 costs about 3.5 GB.
- Batch 8 estimate ≈ 2 + 2 × 3.5 ≈ 9 GB. **Confirm** with `reset_peak_memory_stats()` + one step + `gpu_mem()`.

### Batch size = memory, steps = time
- After each step, that step's activations and logits are **freed**. Steps don't pile up; they reuse the same space.
- **Peak memory = the biggest single step**, so it's set by the **batch size**.
- **Number of steps sets time**, not memory.
- Dishwasher analogy: 8 loads of 3 plates takes longer but never needs space for more than 3. 2 loads of 6 needs space for 6.

**Check answers:**
- "Batch 3 × 2 epochs or batch 6 × 1 epoch: which has the higher peak?" I said batch 3 (more steps) ❌. Correct: **batch 6**, because more rows are on the GPU at once.
- "Out of memory at batch 8: would fewer epochs fix it?" No, **reduce the batch size** ✅

---

## Idea 4: noisy loss and smoothing

- Each step's loss is the average over only 4 rows, so it depends on **which** rows landed in the batch (easy vs hard). The raw loss jumps even when the model is steadily improving.
- Example: `0.90 0.40 1.10 0.50 0.70 | 0.30 0.90 0.35 0.60 0.25`. Step 3 (1.10) is a hard batch, not a setback.
- **Smooth** = average of the last N steps. Average of the first 5 = 3.60/5 = **0.72**; of the next 5 = 2.40/5 = **0.48**. Trend: improving.
- Raw loss = what happened on this batch. Smoothed = the trend (what we read).
- Window: small = fast but noisy; big = smooth but slow to show problems. Use ~50. Print every ~50 steps.

**Check answers:** the average of `0.50 0.20 1.30 0.40 0.60` = 3.00/5 = 0.60 ✅. Don't stop at a single 1.30 spike; look at the smoothed trend ✅. (We average **across steps**, not "the batch".)

---

## Idea 5: measuring on dev during training ✍️

| | dev loss | dev exact match |
|---|---|---|
| How | same forward as training, `outputs.loss`, **no** backward/step, inside `torch.no_grad()` | `chat_completion` + `evaluate` (the model writes SQL) |
| Answers | how surprised is it by the correct SQL? | does it **write** the right SQL? |
| Cost per row (30-token SQL) | **1** forward pass (all positions in parallel) | **~30** forward passes (one token at a time) |
| How often | every ~200 steps, ~100 dev rows | every ~500 steps + the end, all 200 rows |

- `model.eval()` before measuring, **`model.train()` afterwards**.
- Use the **same dev rows every time**, or the curve compares different tests.

**What stops learning vs what saves memory:**

| what | its job |
|---|---|
| no `backward()` / `optimizer.step()` | **stops learning** from dev rows (A and B can't change) |
| `torch.no_grad()` | **saves memory and time** (no activations kept for backward) |

My first answer to "why `no_grad`?" was "so the model doesn't train on dev". Right instinct, but it's the missing `optimizer.step()` that prevents training; `no_grad` is about memory and speed.

**Dev loss ↓ but exact match flat:** possible. Exact match is all-or-nothing (29/30 tokens right = wrong), while loss credits every token. E.g. `"Age" = 31` instead of `= 30`: the model is more confident on everything else (loss ↓) but the row is still wrong. → Choose checkpoints by **exact match**.

---

## Idea 6: checkpoints in code

- Save **only** the LoRA tensors: 24 layers × 4 projections × 2 (A, B) = **192 tensors**, 1,081,344 numbers × 4 bytes ≈ **4.3 MB**.

```python
lora_state = {name: p.detach().cpu().clone()
              for name, p in model.named_parameters() if "lora_" in name}
torch.save(lora_state, "checkpoint_step1000.pt")
```
- `detach()`: just the numbers, no gradient history. `.cpu()`: the file doesn't depend on the GPU. `.clone()`: a **copy**. A reference would keep changing as training continues, so the "saved" state would be lost. (`.cpu()` on a GPU tensor already copies, but `.clone()` is the safe habit, e.g. if the model is on the CPU.)

**Load:** fresh Qwen → freeze → wrap with `LoRALinear` (= exact Qwen, B=0) →
```python
model.load_state_dict(torch.load("checkpoint_step1000.pt"), strict=False)
```
`strict=False`: the file only has the LoRA parts; leave every other weight as it is.

**Keep only the best:** after each exact-match measurement, if the score > best so far → save + update the best.

**Check answers:** size ≈ 4 MB ✅ (count: 192 entries). `.clone()` avoids a live reference ✅

---

## Idea 7: predictions (written BEFORE the run)

Setup: fresh Qwen + LoRA (r=8, alpha=16, q/k/v/o), lr 2e-4, 8,000 rows, batch 4 → 2,000 steps (1 epoch). Baseline `dev_200`: 50% exact, 92.9% runs.

| # | Question | My prediction | Actual (after the run) |
|---|---|---|---|
| 1 | Training loss shape | steady line down, not all the way to 0 | |
| 2 | Final smoothed training loss | ~0.1 | |
| 3 | Dev loss vs training loss at the end | dev loss higher | |
| 4 | Dev loss rises before the end (overfitting)? | no | |
| 5 | Final dev exact match | 65% | |

---

## Coding steps (what was built, bugs, results)

### Step 0: full Run All of Stages 0–6 (reproducibility check)
- Everything reproduced: identity check max diff 0.0, LoRA overfit final loss 0.0003, generation 8/8 exact.
- Only change: single-layer test grad B max 4.34 (was 4.73), because A is random and had no fixed seed. → Stage 7 adds `torch.manual_seed(0)` before wrapping.

### Step 1: training subset
```python
N_TRAIN, BATCH_SIZE = 8_000, 4
train_subset = train_tokenized.shuffle(seed=42).select(range(N_TRAIN))
```
- shuffle first, then take the first N = a **random** sample (not "the first 8,000 in the file").

| | prediction | actual |
|---|---|---|
| steps per epoch | 2,000 | 2,000 ✅ |
| subset mean length vs full | close | 139.7 vs 139.8 ✅ |
| max length | – | 254 vs 255 |

Why close: a big random sample mixes short and long rows in about the same proportions as the full set ("a spoonful of well-stirred soup").

### Step 2: fresh Qwen + fresh LoRA
- `free_gpu` the overfit Stage 6 model → load → freeze all → `torch.manual_seed(0)` → wrap q/k/v/o × 24 → AdamW lr 2e-4.
- Assert 1,081,344 trainable numbers (catches double-wrapping). Prediction 192 tensors ✅. Memory 0.08 GB → 2.00 GB.

### Step 3: dev loss
- 3a (plumbing): `dev_200.jsonl` → the same `build_example` → 25 batches of 8 (`DEV_BATCH_SIZE = 8` is fine under no_grad).
- 3b ✍️ my `dev_loss(model, batches)`.

**🔴 Bug in my first version:** `for param in model.parameters(): param.requires_grad = False`. This **permanently** froze all 192 LoRA tensors (0 trainable → `backward()` would fail). I had to rerun Step 2 to repair the model.

| | `param.requires_grad = False` | `with torch.no_grad():` |
|---|---|---|
| Meaning | "this parameter is **not trainable**" | "**inside this block**, keep nothing for backward" |
| Lasts | **permanent** until set back | **temporary**, ends with the block |
| Used for | freezing Qwen (Stage 6) | dev loss, generation |

Other fixes: add `model.train()` at the end; use `model(**batch)` not `lora_model(**batch)` (measure the model you were given); fix a stale comment.

"Test your tests" guard added after it:
```python
assert sum(p.numel() for p in lora_model.parameters() if p.requires_grad) == 1_081_344, "dev_loss froze LoRA!"
assert lora_model.training, "dev_loss left the model in eval mode"
```
Final version:
```python
def dev_loss(model, batches):
    model.eval()
    batch_losses = []
    with torch.no_grad():
        for batch in batches:
            batch = {k: v.to(device) for k, v in batch.items()}
            batch_losses.append(model(**batch).loss.item())
    model.train()
    return sum(batch_losses) / len(batch_losses)
```
- Fresh-model dev loss = **0.1957** (Stage 6's first training loss 0.2035 → about the same: untrained Qwen finds dev and train rows equally new). Rerun gave **exactly** 0.1956951054930687 → nothing random is leaking in.

### Step 4: dev exact match ✍️
```python
def dev_exact_match(model, rows):
    model.eval()
    preds = []
    for row in rows:
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message_template.format(context=row["context"], question=row["question"])}]
        preds.append(chat_completion(messages, model=model, tokenizer=tokenizer))
    report = evaluate(preds, rows)
    model.train()
    return report["all"]["exact_match"]
```
- No `torch.no_grad()` needed: HF `generate()` already turns gradients off internally.
- Test on the first 20 dev rows: prediction 40–45%; actual **50%** (baseline 45%) = **one row** different. Runs in SQLite 85% for both.

**dtype lesson:** float32 keeps ~7 significant digits, bfloat16 (`torch_dtype="auto"` in Stage 3) ~2–3. Greedy picks the highest-scoring token. If two are nearly tied, rounding can flip the winner, and everything after it can change:
```
            float32    bfloat16
"COUNT":    12.3456    12.375
"SUM":      12.3449    12.375   ← tie
```
Rare, so only ±1–2 rows. **Compare scores from the same dtype** → Stage 7's "before" is measured at step 0 with the float32 LoRA model, not the 50% from Stage 3.

Timing: 20 rows = 20 s → 200 rows ≈ 200 s ≈ 3.5 min.

### Step 5: save / load LoRA ✍️
```python
def save_lora(model, path):
    lora_state = {name: p.detach().cpu().clone()
                  for name, p in model.named_parameters() if "lora_" in name}
    torch.save(lora_state, path)

def load_lora(model, path):
    return model.load_state_dict(torch.load(path), strict=False)
```
- Test: save → damage one B on purpose (`b.add_(1.0)` under no_grad; `_` = in place) → load → B back to 0.
- `load_state_dict` **copies numbers into the existing GPU tensors**, so CPU tensors in the file are fine, and the `b` reference sees the restored values.

| | prediction | actual |
|---|---|---|
| entries | 192 | 192 ✅ |
| size | ~4 MB | 4.39 MB ✅ (4.33 MB of numbers + names/overhead) |
| unexpected keys | – | 0 ✅ |
| missing keys | – | 291 = Qwen's own weights (24 × 12 = 288 + embed_tokens + final norm + lm_head), expected |

### Step 6: the training loop (plumbing, written by Claude)
Schedule:

| measurement | when | cost |
|---|---|---|
| smoothed training loss (mean of last 50) | every 50 steps | free |
| dev loss (200 rows) | every 200 steps | seconds |
| dev exact match (200 rows) + save if best | steps 0, 500, 1000, 1500, 2000 | ~3.5 min each |

How the batches run: `range(0, 8000, 4)` = 0, 4, 8, …, 7996 → **2,000 values of i**. Each takes rows i..i+3 of the shuffled `order` → `collate` → forward / backward / step / zero_grad. So A and B are updated 2,000 times, each by a different group of 4 rows; no row is skipped or repeated. Measurements pause training and take a reading; they never train.

| step | rows (positions in `order`) |
|---|---|
| 1 | 0–3 |
| 2 | 4–7 |
| 2,000 | 7,996–7,999 |

---

## The run: live readings

| step | smoothed train loss | dev loss | dev exact match |
|---|---|---|---|
| 0 | – | 0.1957 | **51.0%** (float32 "before"; 93.4% runs) |
| 50 | 0.1082 | | |
| 100 | 0.0961 | | |
| 150 | 0.0544 | | |
| 200 | 0.0768 | 0.0776 | |
| 250 | 0.0683 | | |
| 300 | 0.0594 | | |
| 350 | 0.0534 | | |
| 400 | 0.0581 | 0.0811 | |
| 450 | 0.0610 | | |
| 500 | 0.0687 | | (pending) |

- Memory after the first step: allocated 2.01 GB, **peak 4.37 GB**. That's lower than Stage 6's 5.5 GB: memory depends on **sequence length** too, and these batches were shorter. It can rise if a batch of long rows appears.
- Speed: **0.46 s/step → ~15 min** training + ~17 min exact match ≈ 30+ min in total.

### Reading the curve so far
1. **A very fast drop, then nearly flat.** Dev loss 0.196 → 0.078 in only 200 steps (800 rows), so it more than halved. Then training loss stays in a 0.05–0.07 band.
2. **Train ≈ dev** (0.077 vs 0.078 at step 200) → it's learning things that carry over, not memorising.
3. **Dev loss 0.0776 → 0.0811:** not proof of overfitting. One reading is not a trend (a 4% change vs ~30% noise in training loss). Wait for more readings.

### Why the loss falls so fast, then flattens
My guess: "LoRA starts with small random weights, so it adjusts fast". **Corrected:**
- At the start B = **exactly 0** → LoRA output is exactly 0 → the model is exactly Qwen. Only A is random.
- Starting small doesn't make learning fast. How fast A and B move is set by the **learning rate**, at every step.

**The real reason: some lessons repeat in every row, others don't.**
- **Style lessons are the same in every row:** how values are written (Stage 3 triage: 14 quotes-only misses), the `SELECT col FROM table_name_N WHERE ...` shape, stopping cleanly with no extra clauses (7 misses). Every batch pushes A and B in the **same direction** → learned in a few hundred steps → the fast drop.
- **Logic lessons are different in every row:** COUNT vs MAX (19 aggregate misses), which column, which condition (43 "other"). Each row pushes in a slightly different direction → slow, noisy progress → the plateau.

```
loss
 │\
 │ \   ← style: same lesson in every batch → learned in ~200 steps
 │  \
 │   \_______________  ← logic: different in every row → slow, noisy
 └────────────────────── steps
```

- Consequence: a halved loss ≠ doubled exact match. Much of the drop is the model becoming **confident** on style tokens it mostly already got right. The question for step 500: did the style fixes turn wrong rows into **fully** correct ones? The quotes-only misses are the most likely to flip.

---

## The run: final results (run 1, no gradient clipping)

| step | smoothed train loss | dev loss | dev exact match | runs in SQLite |
|---|---|---|---|---|
| 0 | – | 0.1957 | **51.0%** | 93.4% |
| 200 | 0.0768 | 0.0776 | | |
| 400 | 0.0581 | 0.0811 | | |
| 500 | 0.0687 | 0.0755 | **69.0%** (saved) | 97.5% |
| 600 | 0.0625 | 0.0764 | | |
| 800 | 0.0625 | 0.0704 | | |
| 950 | 0.0452 | | | |
| **1000** | **0.1497** ⚠️ | **0.2308** ⚠️ | **44.0%** ⚠️ | 88.8% |
| 1200 | 0.0933 | 0.0966 | | |
| 1400 | 0.0736 | 0.0825 | | |
| 1500 | 0.0637 | 0.0749 | **70.0%** (saved) | 98.5% |
| 1800 | 0.0482 | 0.0646 | | |
| 2000 | 0.0586 | **0.0623** | **71.0%** (saved, best) | 98.0% |

- Best: **71.0% at step 2000** → `lora_best.pt` (+20 points over the 51% float32 start). Total time 31 min. Peak memory 5.93 GB (a batch of long rows).
- Most of the gain came by step 500 (51 → 69%); the last 1,500 steps added only 2 points → fits "style first, logic slowly".
- Runs in SQLite 93.4% → 98%: it has almost stopped writing broken SQL.

### Predictions vs actual

| # | prediction | actual | verdict |
|---|---|---|---|
| 1 | steady line down, not to 0 | fast drop (mostly by step 200), plateau, **sudden spike at ~1000**, recovery | ❌ shape · ✅ not to 0 |
| 2 | final train ~0.1 | ~0.05 | ❌ (lower) |
| 3 | dev > train | 0.062 vs ~0.05–0.06, about the same | 🟡 |
| 4 | no overfitting | dev loss lowest at the very end | ✅ |
| 5 | exact match 65% | 71% | ✅ direction, beat it |

---

## Debugging the step-1000 spike

**What we saw:** step 950 smoothed loss 0.045 (the best so far) → step 1000 **0.150**. Dev loss 0.2308 (**worse than the untrained model's** 0.1957), exact match 44% (below the 51% start). Recovered to 70% by step 1500.

**Not overfitting:** overfitting is slow and dev-only. This was sudden and hit train **and** dev together → the **weights were damaged**.

Raw per-step losses (from `history`):
```
983 0.018 · 984 0.039 · 985 0.046 · 986 0.243 · 987 0.014
988 1.214 ← worst · 989 0.742 · 990 0.726 · 991 0.733 · 992 0.331 ... 1000 0.072 · 1001 0.196
```
- **Clue 1:** the loss **stays** high across many different batches (988–991+) and takes hundreds of steps to settle → not one hard batch, a **broken model**.
- **Clue 2:** step 988's 4 rows are ordinary (129–153 tokens, normal SQL). Earlier they'd score ~0.05. 1.21 on them → the model was already broken when it saw them.
- **Key reasoning:** the loss at step N is measured **before** step N's update. 987's loss was normal (0.014), 988's was huge → **step 987's update broke it**. ✅ my answer.
- **Surprise:** step 987's own loss was tiny (0.014). How can a low-loss batch break the model? → the AdamW explanation below.

## Not retraining: freezing run 1's outputs

- The background Kaggle run (`kaggle kernels push`, version 9) reproduced run 1 **exactly**: dev EM 51 → 69 → 44 → 70 → 71%, the same dev losses, the same spike (step 988 loss 1.2137). Seeds work, so retraining only gives the same answer.
- A trained model = fresh Qwen + `LoRALinear` wrap + `load_lora(lora_best.pt)`. Only 2 small files are needed: `lora_best.pt` (4.4 MB) + `stage7_history.json` (58 KB).
- `/kaggle/working` is wiped when a session ends → both files were added to the frozen dataset `maratheabhishek/text-to-sql-frozen` (new version, 24 Dec 2026).
- Settings cell: `RUN_STAGE7_TRAINING = False` → the training cell loads the history + LoRA weights in seconds (with the same missing/unexpected-keys check as the Step 5 test) and skips training. `True` (or files missing) → trains.
- Run 2 (clipping) will use its own file names so it never overwrites run 1.

---

## Run 2: gradient clipping (Kaggle version 10)

**One change from run 1:** `torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=1.0)` between `backward()` and `step()`. Same seed, data order, lr, schedule. Logs the gradient length (before clipping) of every step. Files: `lora_best_run2.pt`, `stage7_history_run2.json`.

**What clipping does:** it measures the length of the WHOLE gradient (√ of the sum of squares of all 1,081,344 numbers). If it's > 1.0, every number is scaled down by the same factor (direction kept, size capped). The 1.0 limit is for the whole length, not for each number.

**The same example with and without clipping** (one number; calm m = 0.01, v = 0.0001; spike at 986 = 100× the calm gradient, whole length 10 → clipped by 1/10):

| step | gradient (run 1 / run 2) | run 1: m · push | run 2: m · push |
|---|---|---|---|
| calm | 0.01 / 0.01 | 0.010 · lr × 1.0 | 0.010 · lr × 1.0 |
| 986 | 1 / 0.1 | 0.109 · lr × 3.3 | 0.019 · lr × 1.8 |
| 987 | 0.01 / 0.01 | 0.099 · lr × 3.0 | 0.018 · lr × 1.7 |
| 988 | 0.01 / 0.01 | 0.090 · lr × 2.7 | 0.017 · lr × 1.6 |
| 989 | 0.01 / 0.01 | 0.082 · lr × 2.5 | 0.017 · lr × 1.6 |

- "Clipped / not clipped" describes only that step's own gradient. Step 987 isn't clipped (its gradient is small), but its push is still big because **m remembers 986** (it keeps 90% each step).
- Clipping doesn't stop momentum; it makes the spike itself smaller, so everything momentum carries afterwards is smaller. Extra push over 4 steps: ~7.5 (run 1) vs ~2.7 (run 2).
- Caveat: made-up numbers. Whether 1.0 is a sensible limit depends on the real lengths. If the calm length is already > 1, every step gets clipped (= a smaller lr); if the spike is < 1, clipping never triggers.

**Predictions (written before the result):**

| # | question | my prediction | actual |
|---|---|---|---|
| 1 | identical to run 1 up to step ~986? | yes, identical | ❌ **step 1 was already clipped** (length 1.202) → run 2 differs from step 2 on (0.07642626 vs 0.07642607). Step 1's loss is identical (measured before any update) ✅ |
| 2 | spike at ~988 | disappears | ✅ step 988 loss 0.032 (run 1: 1.214); max single-step loss in the whole run 0.655 |
| 3 | final dev exact match vs run 1's 71% | about the same, 71% | ❌ **better**: 75.0% at step 2000, best **75.5% at step 1500** |

---

### Run 2 results (Kaggle version 10)

The flag worked: the log says `LOADED frozen run 1 (no training)`, and the spike cell reproduced 988 = 1.2137 from the loaded JSON. The ~30 min in version 10 was **run 2 only** (a new experiment, so it always trains).

| step | run 1 dev EM | **run 2 dev EM** | run 1 dev loss | **run 2 dev loss** | run 2 smoothed train |
|---|---|---|---|---|---|
| 0 | 51.0% | (same model, 51.0%) | 0.1957 | 0.1957 | – |
| 500 | 69.0% | **70.0%** | 0.0755 | 0.0750 | 0.0685 |
| 1000 | **44.0%** ⚠️ | **69.5%** | **0.2308** ⚠️ | 0.0663 | 0.0565 |
| 1500 | 70.0% | **75.5%** (best, `lora_best_run2.pt`) | 0.0749 | 0.0638 | 0.0443 |
| 2000 | 71.0% | **75.0%** | 0.0623 | **0.0583** | 0.0550 |

- **The spike is gone.** Run 2's steps 983–991: 0.018, 0.027, 0.033, **0.221**, 0.014, **0.032**, 0.098, 0.099, 0.110. Step 986 is still a harder batch (0.22, like run 1's 0.24), but this time it **didn't break the model** (988 = 0.032 vs 1.214). Strong support for the momentum explanation.
- **Better overall:** best 75.5% vs 71% (+4.5 points), and the dev loss ends lower (0.0583 vs 0.0623). Runs in SQLite 99.0% at step 2000. Total over the float32 start: **51 → 75.5%**.
- **Real gradient lengths:** median ~0.5–0.6 (0.97 in the first 50 steps), max per 50-step window 1.5–8.7 (highest 8.72 at step 1609). **338 of 2,000 steps were clipped (17%)**. So 1.0 is a sensible limit: it leaves most steps alone and only trims the big ones (neither "never triggers" nor "clips everything").
- **Step 986's length in run 2 = 1.437** (clipped to 1.0). Careful: this is NOT run 1's gradient at 986. Run 2 had already drifted slightly from run 1 by then, so its weights (and gradients) are a little different. My "100× spike" example was made-up numbers to show the mechanism; we never measured run 1's real lengths.

### Why prediction 1 was wrong: clipping started at step 1
- At step 1 the gradient length was 1.202 > 1.0 → clipped → step 1's update was a bit smaller → from step 2 on, everything differs slightly.
- Step 1's **loss** is identical in both runs (0.23462240…), because it's measured **before** any update. Step 2: 0.07642626 vs 0.07642607, a tiny difference that grows.
- That's still a clean experiment: the **only** cause of the difference is clipping (it differs exactly from the first clipped step, not before).
- Lesson: early in training, gradients are biggest (the model is furthest from the data's style), so clipping is most active at the start: 23 of the first 50 steps.

---

### Decision: keep run 2 (clipped) as the Stage 7 model
- Run 2's files were added to the frozen dataset (24 Dec 2026): `lora_best_run2.pt` (best, 75.5% at step 1500) + `stage7_history_run2.json`.
- The run 2 cell now has the same switch: `RUN_STAGE7_TRAINING = False` → it builds the fresh LoRA model, loads run 2's best A and B, and **checks the numbers, not just the names**: the reloaded model's dev loss must equal the dev loss recorded at step 1500 (0.0638) within 0.001. An untrained model would give 0.1957.
- After that cell, in either branch, `lora_model` = **run 2's best checkpoint**. Stage 8 starts from here.
- Run 1 stays loaded (in seconds) only so the spike investigation cell can still show its history.

---

## Roadmap (remaining ideas)
4. ✅ Noisy loss and smoothing
5. ✅ Held-out eval during training (concept; code ✍️ still to write)
6. ✅ Checkpoints in code
7. ✅ Predictions written (explain the curve after the run)
