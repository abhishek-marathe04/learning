# Stage 5: Overfit one batch (detailed notes)

Stage 5 tests **the training code, not the model**. Take 8 examples and train on only them, again and again, until the model has memorised them. A 0.5B model should manage that easily. If it can't, the bug is in my code (labels, masking, optimizer, learning rate, end token), and with 8 examples it's easy to find.

**Done when:** the loss is close to 0 **and** all 8 queries are reproduced word for word, each ending cleanly at `<|im_end|>`.

---

## 1. Setup decisions

### Which model?
The **same `Qwen/Qwen2.5-0.5B-Instruct`** as the Stage 3 baseline, with the same tokenizer and prompt. The tokens in `train_tokenized` were built with this tokenizer, and before/after numbers only compare fairly on the same model.

| | Stage 3 (baseline) | Stage 5 (overfit) | Stage 6 (LoRA) |
|---|---|---|---|
| Weights change? | No (inference only) | **Yes, all 494M** (full fine-tuning) | Only small LoRA matrices; base frozen |
| Mode | `model.eval()` | `model.train()` | `model.train()` |

- **Load a fresh copy.** After memorising 8 examples, the model is deliberately "damaged" (overfitted), so throw it away and reload clean for Stage 6.
- The baseline numbers are safe in `baseline_preds_qwen05b.jsonl`.

### Why a hand-written PyTorch loop (no `Trainer`)?
`Trainer` hides the 5 lines that *are* training:

```python
outputs = model(input_ids=..., attention_mask=..., labels=...)  # forward: predictions + loss
outputs.loss.backward()                                         # compute gradients
optimizer.step()                                                # change the weights
optimizer.zero_grad()                                           # reset gradients for the next step
print(outputs.loss.item())
```

Writing them by hand teaches what can go wrong. For example, forgetting `zero_grad()` lets gradients pile up, a classic bug. The libraries come in Stage 9, once I know what they do for me.

### Precision: fp32, not bf16 or fp16
- The baseline loaded with `torch_dtype="auto"`, which for Qwen2.5 is **bf16**. That's fine for inference.
- The **T4 has no bf16 hardware**, so bf16 is slow or emulated.
- **fp16 + Adam is unstable:** weight updates are tiny numbers that fp16 rounds to zero, so the loss stalls or becomes `NaN`.
- **fp32** is slower, but with 8 examples speed doesn't matter, and it **rules out precision as a suspect**. The goal of Stage 5 is that only *my code* can be the cause.
- The dtype name is `torch.float32` (or `"float32"`); `"fp32"` is not valid.
- In Stage 6 (LoRA), the frozen base can go back to fp16, and only the small LoRA matrices need fp32.

### `.to(device)` instead of `device_map="auto"`
`device_map="auto"` lets `accelerate` place the layers, and if GPU memory runs short it **silently moves some layers to the CPU**, so training gets very slow with no error. `.to("cuda")` puts everything on the GPU or **fails loudly**. For training, the loud failure is what I want.

### Learning rate: 1e-5, not 1e-3
The model is already good (50% exact match at baseline), so we **nudge** it, not shove it. `1e-3` is a typical rate for training small networks from scratch; on a pretrained LLM it makes the loss explode. `1e-5` is typical for full fine-tuning.

### `model.config.use_cache = False`
The KV cache only speeds up generation (it reuses past attention results). In training it just uses memory.

### Gotcha: `chat_completion`'s default argument
`def chat_completion(messages, model=model, ...)`: a default value is captured **when the function is defined**. So `chat_completion` keeps the **old baseline model**, even after `model` is reassigned:
- the old model stays in GPU memory (about 1 GB, wasted);
- `chat_completion(messages)` would quietly generate with the **untrained** model.

Always call `chat_completion(messages, model=model)` explicitly.

---

## 2. The out-of-memory error, and what it taught

### What a clean full fine-tune in fp32 needs

| Item | Size |
|---|---|
| Weights, fp32 (494M × 4 bytes) | 2 GB |
| Gradients (same size as the weights) | 2 GB |
| AdamW state (2 numbers per weight) | 4 GB |
| **Fixed total** | **8 GB** |
| Activations + logits per forward/backward | 0.5–5 GB, depending on batch size |

The T4 has 14.56 GB, so this should fit. The OOM happened at 14.31 GB used.

### Why it ran out anyway: a leak from re-running the cell
1. **The cell loaded a new model and optimizer on every run.** The old optimizer still pointed at the old model's weights, so on a rerun a new 2 GB model was loaded **while the old model, gradients and Adam state (8 GB) still existed**.
2. **A failed cell keeps its memory.** Jupyter keeps the traceback, and with it every tensor alive at the moment of the crash: activations, logits, the batch.
3. **The Stage 3 baseline model** (about 1 GB) was still loaded, held by `chat_completion`'s default argument.

The traceback showed `accelerate/hooks.py`, which meant `device_map="auto"` was still in use.

### The fix
- **Restart the kernel.** It's the only reliable way to free memory pinned by old tracebacks. Stages 1–4 don't need rerunning, because their output is on disk (`train_tokenized/`).
- **Split the work into cells that run once and a cell that's safe to rerun:**

```
Cell A  setup + load data from disk   ← run once
Cell B  8 rows + collator + check     ← run once
Cell C  model + optimizer             ← run once (rerunning means reloading, so restart first)
Cell D  training loop ✍️              ← safe to rerun
```

- **`gpu_mem(label)`** prints `allocated` (in use now) and `peak` (the highest so far), so memory is measured, not guessed.
- **Adam's 4 GB of state is created lazily, on the first `optimizer.step()`**, so memory jumps after step 1.

---

## 3. Cell B: why we collate, step by step

### The problem
Each Stage 4 example is a plain Python list, and **every example has a different length** (131, 143, 150 tokens…). A GPU processes **one rectangular tensor**, every row the same length, like a table: shape `(rows, length)`. So the short examples must be made as long as the longest one. That's **padding**, and `collate` is the function that does it.

### What `collate` does, on a tiny example
Two rows, lengths 5 and 3. `P` = pad token (151643), `S1 S2` = SQL tokens, `E` = `<|im_end|>`.

**Before:**
```
row A  input_ids:      [p1    p2    S1  S2  E ]     length 5
       attention_mask: [1     1     1   1   1 ]
       labels:         [-100  -100  S1  S2  E ]

row B  input_ids:      [p1    S1  E ]               length 3
       attention_mask: [1     1   1 ]
       labels:         [-100  S1  E ]
```

1. **Find the longest:** `max_len = 5`.
2. **Work out how much each row needs:** A needs `5 − 5 = 0`, B needs `5 − 3 = 2`.
3. **Pad on the right, with a different filler in each list:**
```
row B  input_ids:      [p1    S1  E   P     P   ]   ← 2 × pad token
       attention_mask: [1     1   1   0     0   ]   ← 2 × 0    = "not real, ignore"
       labels:         [-100  S1  E  -100  -100 ]   ← 2 × -100 = "don't grade"
```
4. **Turn the lists into tensors** with `torch.tensor(...)`, shape `(rows, max_len)`.

| List | Filler | Why |
|---|---|---|
| `input_ids` | pad token (151643) | Something has to fill the space. Its value doesn't matter, because the mask hides it |
| `attention_mask` | `0` | Tells attention **"don't look at this position"** |
| `labels` | `-100` | Tells the loss **"don't grade this position"** |

### Why both `0` and `-100`? They act at different places
- **`attention_mask = 0`** acts **inside the model, on the input side.** Without it, real tokens could "read" padding while computing their predictions. With right padding the causal mask already stops real tokens from seeing pads (pads come *after* them), but the attention mask makes it explicit and safe in every case.
- **`labels = -100`** acts **at the loss, on the output side.** Without it, the model would be graded on predicting pad tokens and would learn to output `<|endoftext|>` after the SQL.

**One hides padding from the reading, the other hides it from the grading.** Both are needed.

### Pad by position, not by pad ID
We **know exactly which positions we added** (the last `n_pad`), so we set the mask and labels for exactly those.

The alternative, `mask = (input_ids != pad_id)`, works here only because `<|endoftext|>` never appears in real text. **In many models the pad token *is* the end token.** Masking by ID would then also hide every real `<|im_end|>`, and the model would never learn to stop. Masking by position can't make that mistake. This is why it mattered in Stage 4 that Qwen's pad (151643) ≠ end (151645).

### The check after `collate`
Same idea as `check_example` in Stage 4: **don't trust the function, test it.** For each of the 8 rows:
1. All three tensors have the **same shape**.
2. The **real part is unchanged**: the first `n` tokens equal the original row.
3. **Labels unchanged** in the real part.
4. **Mask** is 1 on every real position and 0 on every padded position.
5. **Every padded position has label `-100`**, so padding is never graded.

If any fails, it shows up now, not as a strange loss curve later.

### Two micro-batches of 4, not one batch of 8
```python
batches = [collate(rows 0–3), collate(rows 4–7)]
```
- **Memory:** activations and logits grow with batch size. The logits alone are `batch × length × 151,936 vocab × 4 bytes`, about 0.8 GB at batch 8, and the loss makes more copies during backward. Batch 8 was estimated at 13–14 GB, too close to 14.56; batch 4 should be about 10–11 GB. Check the real peak with `gpu_mem` after the first step.
- **Still all 8 examples:** each pass over the data is simply two steps.
- **Each batch pads only to its own longest row.** That's why Stage 4 didn't pad: padding everything to 256 would waste compute on pad tokens in every batch.

---

## 4. Fixes for my first loop draft

| In the draft | Change |
|---|---|
| Model loading and `optimizer = ...` inside the loop cell | Move them to Cell C. **This caused the memory leak** |
| `nn.CrossEntropyLoss()` on `outputs` | HF returns an *object*, and labels need shifting. Pass `labels=` and use `outputs.loss`: HF shifts and skips `-100` itself |
| `for inputs, targets in train_tokenized` | Rows are dicts of lists of different lengths. Use `for batch in batches:` from `collate` |
| Building the mask with `ids != pad_id` | `collate` already does it, by position |
| No `.to(device)` on the batch | Move each tensor in `batch` to `device` before the forward pass |
| `train_loss += loss.item() * input_ids.size(0)` | `input_ids` is a list, so this crashes. Print `loss.item()` each step |
| `train_loss /= len(train_tokenized)` | Wrong count (60,502). Drop it |
| `lr=1e-3` | `1e-5` |
| `num_epochs` over 60k rows | A fixed number of passes over the 8 rows (e.g. 30), printing the loss every step |

**Before running the loop, predict:** the first loss, and how many steps until it's below 0.05. (The baseline already gets 50% exact match, so the starting loss won't be large.)


---

## Step 8: memorisation check (result)

**Question:** after 30 passes on 8 train rows, did the model learn text-to-SQL, or only memorise those 8 answers?

Ran the overfit model on the **first 20 frozen dev rows** (never seen in training) and compared with the baseline's saved predictions on the same rows.

| | Exact match | Runs in SQLite |
|---|---|---|
| Baseline | 45% (9/20) | 85% |
| Overfit model | 40% (8/20) | 85% |

- **0/20** answers were copied word for word from the 8 memorised queries.
- **Not suddenly better → pass.** The model memorised; it didn't learn the skill (8 rows can't teach it). One row of difference on 20 rows is noise-level.
- **Side effect worth noticing:** in 5 of the 10 disagreements the overfit model wrapped the column in `MIN(...)`/`MAX(...)` where gold has no aggregate (or `COUNT`). 30 passes on 8 rows bent its *style* towards them, even without copying them.
- It also got some rows right that the baseline got wrong (`SELECT title, directed_by FROM film`: the baseline forgot `FROM film`), and lost some the baseline had (`SUM(overall)` → `MAX(overall)`).
- Step 5 (predict the first loss) was skipped: not written down before the run.

**Stage 5 done.** The training code is correct. Next: Stage 6, LoRA by hand, which must start from a **fresh** model, not this overfit one.
