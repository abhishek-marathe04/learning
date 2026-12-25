# Stage 8 notes: error analysis

**Status:** ✅ Stage 8 done (Steps 1–6, incl. execution match and the one-time test score)
**Goal:** Compare the base model and the fine-tuned model on the same 200 dev rows, and name what changed.
**Done when:** the top 3 failure types are named, and eval/gold failures are separated from model failures.

---

## Setup decisions (25 Dec 2026)
- **Runs locally on the Mac** (`.venv`, Python 3.12, device `mps`) while the Kaggle GPU quota is used up. Checked: fresh LoRA dev loss 0.19570 and 20-row exact match 50.0% (both same as Kaggle), run 2 reload dev loss 0.0638 ✔.
- **"Before" = fresh Qwen in float32** (choice (a)), not the frozen bfloat16 baseline file. Then the only difference between the two answer files is the training. Kaggle's float32 step 0 was 51.0%.
- **"After" = run 2's best checkpoint** (`lora_best_run2.pt`, 75.5% at step 1500 on Kaggle).
- Same frozen greedy `chat_completion` for both.
- The Mac GPU rounds slightly differently from the T4, so a row or two may differ from the Kaggle scores. If so, that's the hardware, not a bug.
- **Strict** = exact match after `normalize_sql`. **Lenient** = also counts `quotes_only` misses as correct (the answer matches once the quotes around values are removed).

---

## Predictions (written before any Stage 8 result)

| # | question | my prediction | actual |
|---|---|---|---|
| 1 | which groups shrink the most? | **quotes_only** most, then **aggregate_mismatch** | ❌ quotes shrank **least** (15 → 11, −27%). Most: extra_clauses −100% (6 → 0), invalid_sql −73% (11 → 3), other −60% (42 → 17); aggregates −32% (19 → 13) |
| 2 | strict or lenient improves more? | **strict** improves more | ✅ strict +24.5 vs lenient +21.5 |
| 3 | seen vs new schema gap (vs baseline) | **about the same** | ❌ (weak) +13.4 → −2.0 points; but seen = 19 rows (1 row = 5.3 points, only 12 → 14 right). Clear part: new schemas gained +26 points |
| 4 | remaining misses: model vs gold/eval problems | **about 50 / 50** | ✅ roughly: of 30 read, model wrong in 17 (57%: 9 model only + 8 model+gold), model right but scored wrong in 13 (43%: 5 gold + 8 eval) |

Note: predictions 1 and 2 fit together. Fixing quotes raises strict but not lenient (lenient already counts quote-only misses as correct), so if quotes shrink most, strict should gain more.

Baseline (bf16, Stage 3) groups for reference: other 43 · aggregate 19 · quotes 14 · invalid 12 · extra clauses 7 · broken gold 3 · gold schema error 2 (100 misses).

---

## Step 1 result ✅ (25 Dec 2026, on the Mac)

| | before (base fp32) | after (LoRA run 2) | change |
|---|---|---|---|
| exact match, all 200 | 51.0% | **75.5%** | +24.5 |
| runs in SQLite | 93.4% | 98.5% | +5.1 |
| seen schema (19 rows) | 63.2% | 73.7% | +10.5 |
| new schema (181 rows) | 49.7% | 75.7% | +26.0 |

- Both match Kaggle exactly (step 0: 51.0%, step 1500: 75.5%), so the Mac changed nothing.
- 12/200 float32 base answers differ from the bf16 baseline file → choosing (a) mattered.
- Files frozen: `preds_base_fp32.jsonl`, `preds_lora_run2.jsonl` in `frozen/` and the Kaggle dataset (new version, 25 Dec 2026).
- First hint on prediction 3: the seen/new gap went from +13.4 (seen ahead) to −2.0. Only 19 seen rows (1 row = 5 points), so check properly in Step 2.

---

## Step 2 result ✅: before/after table

| | n | strict before → after | change | lenient before → after | change |
|---|---|---|---|---|---|
| all | 200 | 51.0 → 75.5% | +24.5 | 59.5 → 81.0% | +21.5 |
| seen | 19 | 63.2 → 73.7% | +10.5 | 63.2 → 73.7% | +10.5 |
| new | 181 | 49.7 → 75.7% | +26.0 | 59.1 → 81.8% | +22.7 |

Movement (strict): right both 93 · **fixed 58** · **broken 9** · still wrong 40 → net +49 rows.

The 9 broken rows: 5 of them copy too much of the question into the value (`notes = "team notes"`, `"482.81 km^2"`, `"Bhel, India's TG Set provider"`). One is broken gold (`SELECT 2011 FROM ...`), which the base model happened to copy exactly.

## Step 3 result ✅: triage groups before and after

| group | before | after | change | shrank by |
|---|---|---|---|---|
| other | 42 | 17 | −25 | 60% |
| invalid_sql | 11 | 3 | −8 | 73% |
| aggregate_mismatch | 19 | 13 | −6 | 32% |
| extra_clauses | 6 | 0 | −6 | 100% |
| quotes_only | 15 | 11 | −4 | 27% |
| gold_schema_error | 2 | 1 | −1 | 50% |
| broken_gold | 3 | 4 | +1 | – |
| **total** | **98** | **49** | **−49** | |

- Fixes came mostly from `other` (34 of 58), then invalid_sql 7, aggregate 7, quotes 5, extra clauses 4.
- Rows wrong both times: 40, and 36 stay in the same group. The stubborn ones: aggregate 11, quotes 10.
- `other` is a catch-all, so its big drop says "many different things got fixed", not one thing. Step 4 reads them.
- broken_gold (4) + gold_schema_error (1) = 5 misses are not the model's fault. quotes_only (11) is borderline: is `4` vs `"4"` a model mistake or a gold-consistency problem?

---

## Step 4 result ✅: 30 misses read and labelled by hand

Labels are in cell 114 (`# was:` keeps the first label). Reviewed together: same words for the same mistake, and a 4th prefix **`model+gold:`** for cards where **both** are wrong (e.g. gold has an odd `AVG`, model adds an unasked `SUM`).

| whose fault | n | % |
|---|---|---|
| model only | 9 | 30% |
| model + gold (both wrong) | 8 | 27% |
| gold only | 5 | 17% |
| eval only | 8 | 27% |

→ **model wrong in 17/30 (57%)**; **model right but scored wrong in 13/30 (43%)**.

### The discovery: the quote misses are the scorer's fault
All 7 `quotes_only` cards are on `VARCHAR` columns. Tested in SQLite: `rank = 3` and `rank = "3"` return **the same rows** (SQLite turns the number into text before comparing). So the answer is right; only the exact-text comparison says no. The training data writes it both ways (`points = 4`, `game = "2"`), so the model can't learn one rule. This explains why quotes shrank least (prediction 1).

### Top 3 failure types (Stage 8 "done when")
1. **Quote style (eval, 7/30).** Not a model error. Fix the scorer, not the model (e.g. compare results in SQLite, or the lenient score).
2. **Aggregates (model and/or gold, 7/30 + gold-only 2).** The gold's aggregates are often odd (`COUNT(cuts_made)` for "sum of cuts", `AVG(population)` for "what is the population"), and the fine-tuned model **adds unasked `SUM`s** (rows 10, 28, 80, 92, 105). It seems to have learned the dataset's noisy aggregates: a model can learn the gold's mistakes too.
3. **Wrong value: copied too much or the wrong words (model, 7/30).** `"$73"`, `"482.81 km^2"`, `"downy woodpecker coin"`, `decision = "decision"`. This is the main error **training introduced**: 5 of the 9 rows training broke are this.

### Rules vs reading
- `quotes_only` (7) → all eval. The automatic group was right about *what*, wrong about *whose fault*.
- `aggregate_mismatch` (11) → a mix: 3 gold only, 5 model+gold, 3 model only. The rule can't tell a bad gold aggregate from a bad model aggregate.
- `other` (9) → mostly model (values, order, missing column), plus 1 eval (condition order) and 1 doubtful gold.

---

## Step 5 result ✅: execution match (compare RESULTS, not text)

**How:** for each row, 5 small random databases (30 rows per table), seeded with the values both queries mention, plus one planted row per query that satisfies all its `=` conditions. Same rows on all 5 → right (order only if the gold has `ORDER BY`). If the gold returns nothing on every database, it proves nothing → only counts if it's also an exact match.

**Tests first (cell 118):** 9 known pairs all correct (quote style / order / case → same; aggregate / value / ORDER BY direction / operator → different; 2 statements / empty → error). Gold vs gold: 193 same, 4 empty (broken golds like `WHERE score = 67 - 72 - 71 - 75 = 285`, unquoted, so SQLite does arithmetic), 3 gold errors, 0 different. Answer from another row: 0 same.

Two bugs found while testing: (1) a schema that doesn't run crashed it → now a gold error; (2) the column `money___$__` wasn't recognised (`$` not in the pattern), so its planted row was missing and row 91 looked "same but empty" → fixed, now correctly different.

| | n | exact before → after | change | **exec before → after** | change |
|---|---|---|---|---|---|
| all | 200 | 51.0 → 75.5% | +24.5 | **61.5 → 81.5%** | **+20.0** |
| seen | 19 | 63.2 → 73.7% | +10.5 | 73.7 → 73.7% | +0.0 |
| new | 181 | 49.7 → 75.7% | +26.0 | 60.2 → 82.3% | +22.1 |

- **Agrees with the hand labels on all 30:** the 8 `eval:` cards → exec right; all 22 `model` / `gold` / `model+gold` cards → exec wrong.
- After: 12 exact-match misses become right (10 quote style, 1 condition order, 1 more quote case). Before: 21 do.
- **The gain shrinks (+24.5 → +20.0):** part of what training "fixed" under exact match was only quote style, which returns the same rows anyway. Execution match is the more honest measure of the skill.
- The seen-schema "gap" disappears under exec (73.7 → 73.7). With 19 rows it was never strong evidence.
- Limits: random data can make two different queries agree by chance (the hand labels found 0 such cases in 30). It can't fix bad gold: gold and model+gold misses stay misses.

---

## Step 6: test score (looked at once) ✅
- 1,000 fixed test rows (`shuffle(seed=42)`) of the **7,857** test rows. (Stage 1 printed test 7,858 → 7,857: the 3 duplicates were across the whole dataset; only 1 test row was also in train. The plan said "3 removed from test"; corrected.)
- The rebuild of the splits is checked by reproducing `dev_200` exactly before anything is generated.
- First attempt stopped at a wrong size check (expected 7,855): the check was wrong, not the data.

### Result (Kaggle version 13, 25 Dec 2026) ✅
The rebuild reproduced `dev_200` exactly; 1,000 test rows: 119 seen schema, gold status ok 976 / query_error 18 / schema_error 6.

| | dev (200) | **test (1,000)** |
|---|---|---|
| exact match, before | 51.0% ±6.9 | 50.2% ±3.1 |
| exact match, after | 75.5% ±6.0 | **75.5% ±2.7** |
| execution match, before | 61.5% ±6.7 | 58.9% ±3.0 |
| execution match, after | 81.5% ±5.4 | **80.8% ±2.4** |
| runs in SQLite, after | 98.5% | 98.1% |

- **Test agrees with dev.** Choosing the checkpoint (and run 2, and the scorer) on dev didn't flatter the dev numbers in any way we can measure.
- Seen vs new schema on test (119 vs 881 rows): exec 53.8 → 82.4% vs 59.6 → 80.6%. No real gap after training, as on dev.
- Correction: on 200 rows the 95% margin is about **±6 points**, not ±3 as I said in chat earlier; on 1,000 rows about ±2.5–3.
- Frozen: `test_1000.jsonl`, `test_preds_base_fp32.jsonl`, `test_preds_lora_run2.jsonl` (Kaggle dataset version of 25 Dec). Generating took ~30 min on the T4.
