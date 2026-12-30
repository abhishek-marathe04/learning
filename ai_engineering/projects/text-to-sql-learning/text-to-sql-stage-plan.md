# Text-to-SQL Fine-Tuning: Stage-by-Stage Plan
> **Last updated:** 25 Dec 2026
> **Model:** `Qwen/Qwen2.5-0.5B-Instruct` (stages 3–8), larger model in stage 9
> **Dataset:** `b-mc2/sql-create-context`
> **Working rules:** predict before you run · no abstraction until done by hand once · Claude may write the code, but you understand every line and why · test your tests

**✍️ = you write this step yourself** (the core idea of the stage; Claude writes the plumbing). Then compare with Claude's version. End each stage with a closed-book rebuild of its key function.

## Progress at a glance

| # | Stage | Status |
|---|---|---|
| 1 | Know the data | ✅ Done |
| 2 | Eval harness | ✅ Done |
| 3 | Baseline | ✅ Done (a few close-out checks open) |
| 4 | Training examples | ✅ Done |
| 5 | Overfit one batch | ✅ Done (memorised 8/8; unseen dev 45% → 40%, 0/20 copied) |
| 6 | LoRA by hand | ✅ Done (1,081,344 trainable = 0.22%; identical to base before training; LoRA overfit 8/8 exact + stopped; peak 5.50 GB vs 10.42 GB) |
| 7 | Real run | ✅ Done: run 1 51 → 71% (spike at step 988, momentum) · **run 2 + grad clipping 1.0: best 75.5% at step 1500**, no spike · run 2 frozen as the Stage 7 model |
| 8 | Error analysis | ✅ Done: dev exact 51.0 → 75.5%, execution 61.5 → 81.5% · **test (1,000, once): exact 50.2 → 75.5%, execution 58.9 → 80.8%** · 30 misses read: 43% right-but-scored-wrong · top 3: quote style (eval), aggregates (model+gold), copied values (model) |
| 9 | Library version | ✅ Done (step 3 skipped): **step 1 ✅ `peft` = `LoRALinear` exactly** (identical logits, dev loss 0.0638) · **step 2 ✅ `peft` retrain: best 77.0% at step 1500** (run 2: 75.5%) · **step 4 ✅ QLoRA 1.5B: best 79.5% at step 1500** · step 3 skipped for now (29 Dec) · **step 5a ✅ dev execution match: 1.5B QLoRA 86.0% vs 0.5B 81.5%** · **step 5b ✅ TEST: 1.5B QLoRA 84.7% execution vs 0.5B LoRA 80.8% (+3.9 ±1.9)** · next: Stage 10 |
| 10 | Write-up | ✅ Done (30 Dec): README with results, method, limitations, surprises and reproduction |

---

## Stage 1: Know the data ✅

**What it is:** Load the dataset, read examples by eye, measure token lengths, make the train/val/test split, and check for leakage between splits.

**Why:** You can't judge a model, or set lengths and limits, without knowing what the data looks like and whether the test set is honest.

| # | Step | Result |
|---|---|---|
| 1 | Load `b-mc2/sql-create-context` and read 15 random rows | Schemas contain only the columns the query uses |
| 2 | 80/10/10 split with a fixed seed | train 62,861 / val 7,858 / test 7,858 |
| 3 | Leakage check on exact (question, context, answer) rows | 3 duplicate rows in the whole dataset; 1 test row also in train → removed (test 7,858 → **7,857**), val unchanged (after a planted-duplicate test) |
| 4 | Schema overlap (test contexts seen in train) | ~11%, so the random split is kept and rows are tagged `seen_schema` |
| 5 | Token lengths (no chat template) | total median 66 / p99 125 / max 444 |

**Done when:** query shapes are understood and leakage is checked. ✔

---

## Stage 2: Eval harness ✅

**What it is:** A scorer built before any model exists: normalised exact match plus "runs in SQLite against the schema."

**Why:** If the scorer is wrong, every number after it is wrong. Testing it with fake predictions whose scores you already know proves it works.

| # | Step | Result |
|---|---|---|
| 1 | `normalize_sql` (lowercase, one quote style, spacing, trailing `;`) | Done |
| 2 | `check_sql`: fresh in-memory SQLite per row, run schema, then query | Done |
| 3 | Gold-in-SQLite on validation | 29 `schema_error` + 126 `query_error` → tagged `gold_status`, skipped in the SQLite % |
| 4 | Fake-prediction tests | gold 100% · noisy 100% · 50 broken → 75% · empty/junk 0% |
| 5 | Freeze dev set | `dev_200.jsonl` (with `gold_status`, `gold_error`, `seen_schema`) |

**Done when:** gold vs gold = 100%, and the share of gold failing in SQLite is known and explained. ✔

---

## Stage 3: Baseline ✅

**What it is:** Prompt the untrained model zero-shot on the 200 dev rows and score it.

**Why:** It's the "before" number. Without it you can't show what fine-tuning changed.

| # | Step | Result |
|---|---|---|
| 1 | Load model in fp16 on a T4 | Done |
| 2 | Frozen system + user prompt with `apply_chat_template` | Done |
| 3 | Greedy generation (`do_sample=False`, `repetition_penalty=1.0`, `max_new_tokens=128`) | Sampling bug found and fixed |
| 4 | 200-row run, saved to `baseline_preds_qwen05b.jsonl` | **50.0% EM / 92.9% SQLite (3 skipped)** |
| 5 | Triage the 100 misses | other 43 · aggregate 19 · quotes 14 · invalid 12 · extra clauses 7 · broken gold 3 · gold schema error 2 |
| 6 | Eval fixes (empty / `SELECT` rule, `execute`, `str(e)`), re-score from file | Same 50.0 / 92.89 ✔ round-trip done |

**Still open (doesn't block Stage 4):**
- [ ] Confirm the eval fixes are active (two-statement and `-- no query` predictions → `query_error`)
- [ ] First-20 continuity check
- [ ] Read 20 "other" misses and at least 10 aggregate mismatches
- [ ] Record the default `repetition_penalty`
- [ ] Update the tracker

---

## Stage 4: Training examples ✅

**What it is:** Turn each (question, schema, SQL) row into `input_ids` plus `labels`, so that the loss is computed **only on the SQL and the end token**. Prompt positions get `-100`, PyTorch's default `ignore_index`.

**Why:**
- The model should learn "given this prompt, write this SQL," not how to copy prompts.
- About 72 tokens of every example are the fixed system prompt and template. Unmasked, they would dominate the loss and make the loss curve misleading.
- `<|im_end|>` must be graded, or the model never learns to stop.
- The prompt must match the baseline's token for token, so that before and after are compared fairly.

| # | Step | What it involves | Status / result |
|---|---|---|---|
| 0 | Setup | Tokenizer only. Load train (62,861 rows) and reuse the frozen prompt variables. Save `train_split.jsonl`. | ✅ (reload after a session reset) |
| 1 | Train data quality | `BROKEN_GOLD` count and `gold_status` on train, then drop the union | Measured: broken 997 (1.59%) · `query_error` 1,104 (1.76%) · `schema_error` 233 (0.37%). Re-run: broken 997 dropped → 61,864; then `query_error` 1,102 + `schema_error` 231 dropped → **60,531**. ✅ |
| 2 | Special tokens and template | Pad / eos / `<|im_end|>` IDs. `repr()` of one full conversation. Trailing-newline decision. | Pad `<|endoftext|>` 151643 ≠ end `<|im_end|>` 151645 ✔. `repr()` checked in Step 5 ✅. **Newline decision: keep** the `\n` after `<|im_end|>` as a graded token (harmless: generation stops at `<|im_end|>`). ✅ |
| 3 | Re-measure lengths | Full chat-templated text over train | median 138 / p95 171 / p99 195 / max 516 · 29 over 256. Template overhead = 72 tokens. **Decision: keep `max_length=256`, drop the 29 (never truncate) → 60,502 rows.** ✅ |
| 4 | Write `build_example(row)` | Prompt text (`add_generation_prompt=True`) and full text (`False`), tokenize both, prefix assert, `-100` on the prompt, newline decision | Written, debug prints removed, `truncation=False` ✅ |
| 5 | Inspect one example | Decode the full sequence, position / token / label table at the boundary, decode the non-`-100` labels | ✅ graded labels == SQL + `<|im_end|>\n` |
| 6 | Automate the check | `check_example`: decoded labels == SQL + `<|im_end|>` (+ `\n` if kept), compared as text | ✅ 7 checks, returns a list of problems |
| 7 | Run on 1,000 random train rows | Expect 0 prefix failures, 0 label failures | ✅ 0 / 0, as predicted |
| 8 | Show the checks can fail | Masking off → fails · end token masked → fails · training prompt changed by one character → prefix assert fails | ✅ 5 broken versions, all caught 200/200; control 0/200. Found and fixed a crash in check 7 (decoding `-100`) |
| 9 | Compare with prediction | Share of graded tokens vs your written guess | ✅ 18.8% of all tokens graded (per row 13.9–23.6%, p5–p95); ~26 graded vs ~114 prompt tokens per row; fixed overhead 79 tokens |
| 10 | Build and save training set | Filter drops, `.map(build_example)`, save, keep a copy off Kaggle. No padding yet. | ✅ 60,502 rows · max 255 / mean 139.8 tokens · 0 failures on 1,000 built rows · round trip OK. Saved `train_tokenized/` (110.7 MB) + `train_clean.jsonl` (15.2 MB) in `/kaggle/working`. **Still to do:** download to the project folder |
| 11 | Update tracker | Drops and reasons, token IDs, newline decision, lengths, graded share, file names | ✅ This table + `stage-4-notes.md` |

**Done when:** on 1,000 rows the labels decode to exactly the SQL + `<|im_end|>`, and every check fails when you break it on purpose. ✔

**Still open:**
- [x] Frozen files saved: private Kaggle Dataset `maratheabhishek/text-to-sql-frozen` (read-only at `/kaggle/input`) + local copy in `frozen/` (200 / 200 / 60,502 rows ✔)
- [ ] Closed-book rebuild of `build_example`

---

## Stage 5: Overfit one batch ✅

**What it is:** Train on just **8 train rows**, over and over, in a plain PyTorch loop (no `Trainer`), until the model has memorised them.

**Why:** It tests the training code, not the model. A 0.5B model should easily memorise 8 short queries. If it can't, the bug is in your code (labels, masking, optimizer, learning rate, end token), and with 8 examples it's easy to find.

**Setup decisions (made, see `stage-5-notes.md`):**
- Same `Qwen2.5-0.5B-Instruct`, a **fresh fp32 copy** (T4 has no bf16; fp16 + Adam is unstable), loaded with `.to(device)`, not `device_map="auto"` (that can silently offload to the CPU)
- `AdamW`, `lr=1e-5`, `weight_decay=0`, `use_cache=False`
- The 8 rows come from `train_tokenized` (`shuffle(seed=2)`), as **2 micro-batches of 4** to stay inside the T4's 14.56 GB (fixed cost 8 GB: weights 2 + grads 2 + Adam 4)
- Restart-safe cells: A setup (loads from disk) · B rows + collator · C model + optimizer · D loop (the only cell to rerun)
- Generation must call `chat_completion(..., model=model)` explicitly: its default argument still holds the baseline model

| # | Step | What it involves | Status / result |
|---|---|---|---|
| 1 | Pick 8 train rows | From the saved `train_tokenized` (already built with `build_example`) | ✅ lengths 196, 133, 147, 131, 120, 111, 137, 181 |
| 2 | Collate into a batch | Pad to the longest. Padded positions: label `-100`, `attention_mask` 0 (mask by position, not by pad ID) + a collator check | ✅ batch (8, 196), collator check OK; used as 2 micro-batches of 4 |
| 3 | Training setup | `model.train()`, create the optimizer, pick a learning rate | ✅ after a kernel restart. First attempt hit **CUDA OOM** (14.31 GB): the cell reloaded model + optimizer on every rerun, and the failed traceback pinned memory. Fix: restart the kernel, then use the A–D split |
| 4 | Training loop ✍️ | forward → loss → `backward` → optimizer step → zero grads → print loss | ✅ Written by me; review fixes: outer loop over passes, `model.train()`, print fix (`len(batch)` was the 3 dict keys) |
| 5 | Predict first | Write down the first loss and how many steps until it's below 0.05 | ⏭️ Skipped: not written down before the run, and can't be predicted honestly afterwards |
| 6 | Watch the loss | It should fall steadily towards about 0. Check the peak memory with `gpu_mem` after step 1 | ✅ mean loss 0.467 → 0.043 (pass 3) → 0.0006 (pass 11) → 0.0001 (pass 24–30). Pass 1 batch 2 jumped to 0.73 after the first Adam step, then recovered. Memory: 6.44 GB after step 1, peak 10.42 GB |
| 7 | Generate | Use the frozen greedy `chat_completion` on the 8 prompts (pass `model=`) | ✅ prompt match 8/8 · exact (word for word) 8/8 · stopped at `<\|im_end\|>` 8/8 (14–59 tokens). Loss curve reproduced exactly on a second run |
| 8 | Memorisation check | 8 *unseen* questions should **not** suddenly be correct | ✅ Ran on the first 20 frozen dev rows: baseline 45% exact / 85% runs, overfit 40% / 85%. **0/20** answers copied from the 8 memorised queries. Not suddenly better (pass). Side effect: the overfit model often wraps the column in `MIN`/`MAX` where gold has none (5 of 10 disagreements) |

**Result:** Stage 5 passed. The training code works (loss → ~0, 8/8 generated word for word and stopped at `<|im_end|>`), and the model memorised rather than learned (no gain on unseen rows). A 1-row difference on 20 rows (45% vs 40%) is noise-level, not a real drop.

Note: if you pass `labels=` to the HF model, it shifts them internally. If you compute cross-entropy yourself from the logits, shift by one yourself.

**Done when:** the loss is close to 0 **and** all 8 queries are reproduced word for word, each ending cleanly at `<|im_end|>`.

| Symptom | Likely cause |
|---|---|
| Loss doesn't move | Weights not updating (no step, no grads, learning rate too small) |
| Loss jumps or explodes | Learning rate too high, or an fp16 issue |
| Loss about 0 but wrong SQL generated | Training format differs from the inference prompt |
| Right SQL, but the model keeps going | `<|im_end|>` was masked |

---

## Stage 6: LoRA by hand ✅

**What it is:** Write your own LoRA wrapper around the attention linear layers. The base model stays frozen and only small low-rank matrices are trained.

**Why:** Training all 0.5B weights is slow and memory-heavy. LoRA trains under 1% of the parameters. Building it yourself shows exactly what `peft` does later.

| # | Step | What it involves |
|---|---|---|
| 1 | Freeze the base model | `requires_grad = False` on every parameter |
| 2 | Write a `LoRALinear` module ✍️ | Wraps a linear layer: `W·x + (B·A·x) · scale`, with A random and **B zeros** |
| 3 | Replace the attention projections | Swap the target linears for the wrapper |
| 4 | Count trainable parameters | Should be under 1% of the total |
| 5 | Identity check | Outputs identical to the base model before any training step (because B = 0) |
| 6 | Rerun the Stage 5 overfit test with LoRA | The 8 examples should still be memorised |

**Done when:** trainable parameters are under 1%, outputs match the base model before any step, and the 8-example overfit still works.

**Decisions so far (see `stage-6-notes.md`):**
- Wrap `q_proj, k_proj, v_proj, o_proj` in all 24 blocks (MLP can be added later as a one-line change)
- `r = 8`, `alpha = 16` (scale = alpha / r = 2), no dropout
- Init: A small random, **B = 0** (starts as exact Qwen; both zero would never learn)
- Expected trainable parameters: **1,081,344 = 0.22%** of 494,032,768 (r × (in + out) per layer)
- Learning rate: 2e-4 (about 10× Stage 5's 1e-5)

**Done so far:** Step 1 ✅ (fresh `lora_model`, 2.00 GB, trainable 0) · Step 2 ✅ (`LoRALinear`; single-layer test: params registered, shapes, exact identity, grad A = 0 / grad B ≠ 0).

Step 3 ✅ (swap written by me) · Step 4 ✅ 1,081,344 / 495,114,112 (0.22%) · Step 5 ✅ logits `torch.equal` True, max diff 0.0 · Step 6 ✅ loss 0.147 → 0.0003 (mean < 0.001 at pass 15 vs 10 for full fine-tuning; no first-step jolt: pass 1 batch 2 = 0.09 vs 0.73), generation 8/8 exact, 8/8 stopped at `<|im_end|>`, peak memory 5.50 GB vs 10.42 GB.

**Remaining:** closed-book rebuild of `LoRALinear`. **Next stage:** Stage 7, real run (in progress).

---

## Stage 7: Real run ✅

**What it is:** Train LoRA on 5–10k examples, log the loss, and score held-out data every N steps.

**Why:** This is where the model actually learns the skill. Scoring during training shows whether it's improving or overfitting.

**Decisions (see `stage-7-notes.md`):**
- 8,000 rows (`train_tokenized.shuffle(seed=42)`), batch 4, 1 epoch = **2,000 steps**
- Fresh Qwen + LoRA r=8, alpha=16, q/k/v/o, `torch.manual_seed(0)`, AdamW lr 2e-4 (constant)
- Dev = the frozen `dev_200`. Dev loss every 200 steps; dev exact match at steps 0/500/1000/1500/2000; keep the best by **dev exact match** (`lora_best.pt`, LoRA only, 4.39 MB)
- **Stage 7's "before" = step 0 in float32 (51.0%)**, not Stage 3's bfloat16 50% (dtype rounding flips ±1–2 rows)

| # | Step | What it involves | Result |
|---|---|---|---|
| 1 | Pick the training subset | 5–10k rows from the saved Stage 4 set | ✅ 8,000 rows · 2,000 steps/epoch · mean length 139.7 (full set 139.8) |
| 2 | Batching and shuffling | Dynamic padding per batch | ✅ `collate` per batch of 4; reshuffled each epoch (`seed=100+epoch`) · fresh LoRA 1,081,344 trainable |
| 3 | Training loop with logging | Training loss every step, smoothed | ✅ written · smoothed = mean of last 50 · 0.46 s/step (~15 min) · peak 4.37 GB |
| 4 | Periodic held-out eval ✍️ | Score a dev subset every N steps with the frozen eval | ✅ `dev_loss` (fresh 0.1957, reproducible to every digit) · `dev_exact_match` (20-row test 50% vs baseline 45% = 1 row, dtype) · bug fixed: `requires_grad=False` froze LoRA → `torch.no_grad()` |
| 5 | Checkpoints | Save LoRA weights, keep the best by dev score | ✅ `save_lora`/`load_lora` · 192 entries, 4.39 MB · damage-and-restore test passed |
| 6 | Predict the curve shape | Write it down before the run | ✅ steady line down, not to 0 · final train ~0.1 · dev > train · no overfitting · final exact match 65% |
| 7 | Explain the curve | Fast drop, plateau, any rise in dev loss | ✅ fast drop (style, same lesson every row) then plateau (logic); run 1 spike at 988 = step 987 update + AdamW momentum → run 2 with `clip_grad_norm_(1.0)`: no spike, 75.5% (338/2000 steps clipped) |

**Done when:** held-out exact match climbs and you can explain the curve's shape.

---

## Stage 8: Error analysis ✅

**What it is:** Compare before and after on the same 200 dev rows, and categorise the failures.

**Why:** One score hides *what* improved. Separating model errors from eval and gold errors gives an honest picture.

**Ran locally on the Mac** (`.venv`, Python 3.12, device `mps`) while the Kaggle quota was used up; Kaggle version 12 reproduced every number on the T4. Details in `stage-8-notes.md`.

| # | Step | What it involves | Result |
|---|---|---|---|
| 1 | Save both models' answers on `dev_200` | Same frozen greedy generation. "Before" = fresh Qwen in **float32** (not the bf16 baseline file) | ✅ before 51.0% · after 75.5% (both = Kaggle) · 12/200 fp32 answers differ from the bf16 file · frozen: `preds_base_fp32.jsonl`, `preds_lora_run2.jsonl` |
| 2 | Before/after table | Strict and lenient, seen vs new schema, row movement | ✅ strict +24.5 vs lenient +21.5 · fixed 58, broken 9 (5 of them copy too much of the question into a value) |
| 3 | Re-run triage | Same groups as Stage 3, before vs after | ✅ misses 98 → 49 · extra clauses −100%, invalid −73%, other −60%, aggregate −32%, **quotes −27% (least)** |
| 4 | Read 30 failures ✍️ | Label each by hand: `model:` / `gold:` / `eval:` / `model+gold:` | ✅ model wrong 57% · **model right but scored wrong 43%** (bad gold 17%, scorer 27%) · quote misses are the scorer's fault: `rank = 3` and `rank = "3"` return the same rows on VARCHAR columns |
| 5 | Execution match | Compare the **rows returned** (5 small random databases per question, planted rows), tested first | ✅ **61.5 → 81.5%** (exact 51.0 → 75.5%) · agrees with the hand labels on all 30 · 2 scorer bugs found by its tests |
| 6 | Test score, **once** | 1,000 fixed test rows (seed 42) of 7,857, both models, both scorers. Rebuild checked by reproducing `dev_200` exactly | ✅ exact **50.2 → 75.5%**, execution **58.9 → 80.8%** (Kaggle v13), same as dev · frozen |

Predictions: 1 ❌ (quotes shrank least, not most) · 2 ✅ · 3 ❌ (weak: 19 seen rows) · 4 ✅ (≈ 50/50).

**Top 3 failure types:** (1) quote style: a scorer problem, not the model's · (2) aggregates: the gold's are often odd, and the model learned to add unasked `SUM`s · (3) wrong or over-copied values (`"$73"`, `"482.81 km^2"`): the main error training introduced.

**Done when:** the top 3 failure types are named, and eval failures are separated from model failures. ✔

---

## Stage 9: Library version

**What it is:** Redo the training with the standard tools (`peft`), then go further: more data and a bigger model with 4-bit quantisation (QLoRA, Qwen2.5-1.5B).

**Why:** It confirms the hand-built version matches the standard tools, and measures what more data and a bigger model add.

**Revised 25 Dec 2026, after Stage 8:**
- Step 1 is new: prove `peft` computes the **same thing** as `LoRALinear` before training anything with it.
- Step 3 is new and optional: Stage 8 makes "more data" a real question (it may fix copied values but strengthen the gold's odd aggregates).
- The 0.5B model already has its single test score (Stage 8, step 6), so the test rule is now **one test score per final model**, on the same 1,000 test rows.

| # | Step | What it involves | Where |
|---|---|---|---|
| 0 | Closed-book rebuild of `LoRALinear` ✍️ | The open working-rule item. Fits here, because step 1 compares it with `peft` | anywhere |
| 1 | `peft` = `LoRALinear`? | `LoraConfig(r=8, lora_alpha=16, target_modules=q/k/v/o, lora_dropout=0)` on a fresh Qwen. Copy **your trained A and B** (run 2, step 1500) into it → logits must be identical (or ~1e-6), dev loss 0.0638. **✅ 26 Dec, Mac (MPS): logits identical (max diff 0), trained vs base max diff 19.5, dev loss 0.0638, swapped q/k A caught (diff 4.1)** | Mac |
| 2 | Retrain 0.5B with `peft` | Stage 7 settings + clipping 1.0, same rows, same order, same scoring. Expect **close to 75.5%, not identical** (`peft` initialises A differently). Predict first. **✅ 27 Dec, Kaggle T4 (the version after cancelled v15), 33.9 min: best dev exact 77.0% at step 1500 (run 2: 75.5%), EM by step 69.5 / 70.5 / 77.0 / 76.0 (run 2: 70.0 / 69.5 / 75.5 / 75.0). Step 1 loss identical to run 2 (0.234622, B = 0); step 1 gradient 2.33 vs 1.20 (≈ the 1.9× larger starting A); clipped 498 vs 338 steps; smoothed loss within ~0.001 of run 2. Predictions (75–80%; not step by step) both right** | Mac (~45–60 min, to measure) or Kaggle |
| 3 | More data: 8,000 vs all 60,502 rows (optional) | Same settings, ~15,000 steps. Predict first: which groups move? Values better? Aggregates worse? | Kaggle (~2 h) |
| 4 | QLoRA on Qwen2.5-1.5B | 4-bit base (`bitsandbytes`, CUDA only) + LoRA. Measure memory and time; same eval. Also measure the 1.5B **base** on dev in fp16 and in 4-bit (separates size from quantization). Predictions (28 Dec): seconds per step ≈ 2× Step 2 (~1.1 s); peak memory ≈ same as the 0.5B LoRA (~4.4 GB), "because we dequantize". Scores not predicted (no basis). **✅ 28 Dec, Kaggle T4 (version 17, 76 min in total). 4a: 1.5B base fp32 49.5% exact, dev loss 0.2051. 4b: 1.5B base NF4 0.0% exact, dev loss 0.2698. Why 0: markdown fences, against the prompt (fp32 51/200 answers, NF4 200/200, 0.5B 1/200). With fences stripped: 0.5B 51.0%, 1.5B fp32 64.0%, 1.5B NF4 60.5%, so the 4 bits cost ~3.5 points (within noise). 4c: QLoRA best 79.5% at step 1500 (69.0 / 72.0 / 79.5 / 76.5 by step), 0 fences, dev loss 0.0491, clipped 95 steps. Row by row vs run 2: +16 / −8 (sign test p ≈ 0.15: probably better, not proven). Predictions both wrong: 0.65 s/step (fp16 tensor cores vs the 0.5B's fp32 path), peak ~6.2 GB (weights shrank, activations grew). Rounding of layer 0 `q_proj`: 9.6% mean error, 10% of weights became 0. Open: 2 GB stays allocated after the clean-up in 4a (memory readings only)** | Kaggle |
| 5 | Choose on dev, test **once** per final model | Exact and execution match on the same 1,000 test rows. Final table: base · hand-built 0.5B · `peft` 0.5B · (60k) · 1.5B. **5a ✅ 29 Dec, Mac, no GPU: execution match on dev from the saved answers (reproduces Stage 8's 61.5 / 81.5%). Fences stripped: 1.5B base fp32 74.5%, 4-bit 72.5%, QLoRA 86.0% (0.5B base 61.5%, run 2 81.5%). QLoRA vs run 2: 15 rows only the 1.5B, 6 only the 0.5B, p = 0.078**. **5b ✅ 29 Dec, Kaggle T4 (version 18, 54 min in total, 33 min of answers): 1.5B QLoRA on the 1,000 test rows, once: exact 78.7% ±2.5, execution 84.7% ±2.2 (0.5B LoRA 75.5 / 80.8%, 0.5B base 50.2 / 58.9%). Lead over the 0.5B LoRA, same rows: exact +3.2 ±2.0, execution +3.9 ±1.9 (68 rows only the 1.5B, 29 only the 0.5B, p < 0.001): really better.** Prediction (29 Dec, a lead of about 5 points) ✅: inside the margin (2.0 to 5.8) | Mac or Kaggle |

**Running Stage 9 on the Mac:** venv `.venv` in the project folder (Python 3.12, torch 2.16.0, transformers 5.27.1, peft 0.22.0, datasets 5.2.0, accelerate 1.16.0), Jupyter kernel **Python (text-to-sql)**. No need to run the whole notebook; run these cells in order: settings · `max_length = 256` · `build_example` · Stage 5 Cell A · Stage 5 Step 1 (`collate`) · `LoRALinear` · Stage 7 Step 2 · Stage 7 Steps 3a, 3b, 5 · Stage 9 Step 1. On Kaggle, peft 0.20.0 + torchao 0.10.0 clash (ImportError when wrapping): the Step 1 cell uninstalls torchao.

**Done when:** `peft` reproduces the hand-built model (step 1 exactly, step 2 roughly), and every final model has one dev score and one test score.

---

## Stage 10: Write-up

**What it is:** A README with the results table, method and surprises.

**Why:** Someone else should be able to reproduce the work. It's also your showcase material.

| # | Step | What it involves |
|---|---|---|
| 1 | Results table | Baseline vs fine-tuned vs larger model, strict and lenient |
| 2 | Method | Data prep, masking, LoRA, frozen eval settings |
| 3 | Limitations | Only needed columns in schemas · noisy WikiSQL gold · empty tables in the SQLite check |
| 4 | Surprises | The sampling bug, broken gold rates, and others |
| 5 | Reproduction instructions | Files, seeds, commands |

**Done when:** someone else could reproduce it.

---

## Key files
**Frozen files** live in the public Kaggle Dataset [`maratheabhishek/text-to-sql-frozen`](https://www.kaggle.com/datasets/maratheabhishek/text-to-sql-frozen) (attached as notebook input; also in `kernel-metadata.json`) and in the local `frozen/` folder. The notebook finds them with `find_file()`.

`dev_200.jsonl` · `baseline_preds_qwen05b.jsonl` · `preds_base_fp32.jsonl` + `preds_lora_run2.jsonl` (Stage 8) · `test_1000.jsonl` + `test_preds_*.jsonl` (Stage 8 step 6, once frozen) · `train_split.jsonl` · `train_clean.jsonl` (cleaned text, source of truth) · `train_tokenized/` (Stage 5 input; rebuild from `train_clean.jsonl`) · `stage-4-notes.md` · `stage-5-notes.md` · `stage-6-notes.md` · `stage-7-notes.md` · `stage-8-notes.md` · `linkedin-carousel-plan.md` · `stage7_history.json` + `lora_best.pt` (Kaggle working dir) · `lora_best_peft.pt` + `stage9_history_peft.json` (Stage 9 step 2; in the dataset since 28 Dec) · `preds_base15_fp32.jsonl` + `preds_base15_nf4.jsonl` + `lora_best_qlora15.pt` + `stage9_history_qlora15.json` + `preds_qlora15.jsonl` (Stage 9 step 4; in the dataset since 29 Dec) · `test_preds_qlora15.jsonl` (Stage 9 step 5b; in the dataset since 30 Dec) · `text_to_sql_learning_plan.xlsx`
