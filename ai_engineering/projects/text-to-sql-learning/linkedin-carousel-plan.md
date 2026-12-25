# LinkedIn carousel plan: learning LLM fine-tuning by building it, with Claude as a tutor

> **Status:** first full draft built: `carousel/carousel.pdf` (rebuild with `python3 carousel/build.py`; headline scores in `carousel/numbers.json`). The slide text in the PDF is the current version; this file is the outline.
> **Format:** a carousel = a PDF uploaded as a LinkedIn "document" post. It shows as swipeable slides inside the feed, so nobody has to click a link.
> **Audience:** my connections, mostly software engineers and ML engineers. Not a job post.
> **Two stories, in this order:** (1) **how** I learned: a staged plan with Claude, long conversations until I understood each step, writing the core pieces myself; (2) **what** came out: a 0.5B model fine-tuned by hand, 59% → 81% execution match on 1,000 held-out test questions.

---

## Why a carousel
- Most people won't click a link, so everything has to live **inside the post**.
- Engineers like specifics: real code, real numbers, real bugs. Slides can show all three.
- Every example is a **real row** from the 200 dev questions, so it shows the model working without an app.

## Open decisions
- [x] **Numbers:** use the **test** numbers (1,000 untouched rows, scored once): exact 50.2% → 75.5%, execution 58.9% → 80.8%. They agree with dev.
- [ ] **Link in the first comment:** a public GitHub repo (notebook + stage notes, cleaned up) or the Kaggle notebook made public. The stage notes are a big part of the "how" story, so they're worth sharing.
- [ ] **How much Claude conversation to show:** a short real excerpt on slide 4 (a question I asked + the step-by-step answer), or just describe it.

---

## Slide by slide (10 slides)

### 1. Hook
- **Headline:** "I spent 4 weeks learning LLM fine-tuning by building it from scratch, with Claude as my tutor."
- **Sub-line:** no `Trainer`, no `peft`: LoRA written by hand. Qwen2.5-0.5B went from 59% → 81% on 1,000 held-out test questions (execution match).
- **Visual:** the two numbers large, and a small "10 stages" ladder.
- *Goal: make engineers swipe. The method is the hook, the number is the proof.*

### 2. The plan: 10 stages, each with a "done when"
Claude first wrote a 10-stage plan. Each stage had one goal, a reason, small steps, and a check that proves it's done.

| # | Stage | Done when |
|---|---|---|
| 1 | Know the data | splits made, leakage checked |
| 2 | Eval harness | gold vs gold = 100%, scorer tested with fake predictions |
| 3 | Baseline | the "before" number (zero-shot) |
| 4 | Training examples | labels mask the prompt, checked on 1,000 rows |
| 5 | Overfit one batch | 8 rows memorised word for word |
| 6 | LoRA by hand | 0.22% trainable, identical to base before training |
| 7 | Real run | dev score climbs, and I can explain the curve |
| 8 | Error analysis | top 3 failure types named |
| 9 | Library version | `peft` + a bigger model match the hand-built numbers |
| 10 | Write-up | someone else can reproduce it |

- **Visual:** the ladder, stages 1–8 ticked, 9–10 open.
- *Point: the stages go in the order things can break. You can't judge a model before you trust your scorer (2 before 3), or train for real before the code can memorise 8 rows (5 before 7).*

### 3. The working rules
1. **Predict before you run.** Write down what you expect, then compare.
2. **No library until you've done it by hand once.** Hand-written training loop, `LoRALinear`, checkpoint save/load. Libraries come in Stage 9.
3. **Claude writes the plumbing, I write the core (✍️).** I wrote the training loop, the LoRA layer swap, `dev_loss`, `dev_exact_match`, save/load. Claude reviewed and explained the fixes.
4. **I have to understand every line**, including the ones Claude wrote.
5. **Test your tests.** Break every check on purpose to prove it can fail.
- **Visual:** 5 numbered rules, large text.

### 4. What one stage actually looked like
The loop, every stage:
1. Claude sets up the stage: steps, a skeleton, what can go wrong.
2. **Long conversation until I get it.** I kept asking "explain step by step"; the answers came with tiny worked examples.
3. I write the core piece myself; Claude reviews it.
4. I write predictions, then run it on a free Kaggle T4 (notebook edited in VS Code).
5. Everything goes into a notes file for that stage.

- **Example to show (Stage 6, LoRA):** rank explained on a 4×4 matrix checked by hand (16 numbers = one column × one row) · I counted the model's 494,032,768 parameters by hand from its config (and found the tied embeddings that way) · why A starts random and B starts at zero · then the check: logits identical to the base model, max difference 0.0.
- **Number:** about 2,000 lines of my own stage notes across Stages 4–8.
- **Visual:** the 5-step loop as a circle, plus a screenshot of a stage-notes page (or one real Q&A excerpt).

### 5. Being wrong on paper taught me the most
Real predictions I wrote down before running, and what happened:

| I predicted | Actually |
|---|---|
| batch size 8 on 6,000 rows → 500 steps | **750** |
| "more steps = more GPU memory" | memory depends on **batch size**, not steps |
| rank 8 → 32 with alpha fixed halves the update | about the **same** size (scale ÷4, sum ×4) |
| gradient clipping: identical to run 1 until the spike | different from **step 2** on (step 1 was already clipped) |
| quote style would improve most | it improved **least**, because the scorer was the problem |

- **Visual:** the table with ❌ / ✅.
- *Point: a wrong prediction you wrote down sticks. A right answer you just read doesn't.*

### 6. Bugs that only testing caught
- **My `dev_loss` froze the model:** I used `requires_grad = False` (permanent) instead of `torch.no_grad()` (temporary). The loss still printed fine. An assert on the trainable-parameter count, added afterwards, now guards against it.
- **Masking bugs don't crash:** an off-by-one label mask trains happily and learns something slightly wrong. So in Stage 4 I broke it 5 ways on purpose; every check failed as it should.
- **Out of memory from re-running a cell**, which reloaded the model each time. Fixed by splitting setup and training into separate cells.
- **Claude's code had bugs too:** a cell that crashed on an error object, a scorer that didn't recognise `$` in a column name. Same rule caught them.
- **Visual:** 3–4 short bug cards: symptom → cause → the check that caught it.

### 7. Before / after on real questions
Pick **2 rows** where the fix is clearly real (not learned gold noise). Candidates:

| dev row | question | before (base) | after (fine-tuned) |
|---|---|---|---|
| 26 | What is the population density in the Brighton area? | `SELECT T1.density FROM table_140297_1 AS T1 JOIN ` Brighton ` AS T2 ON …` (made-up table) | `SELECT density FROM table_140297_1 WHERE principal_town = "Brighton"` ✅ |
| 6 | Show the title and director for all films. | `SELECT title, directed_by` (no `FROM`) | `SELECT title, directed_by FROM film` ✅ |
| 35 | List the states that have entry times of 49years, 29days | `… WHERE time_since_entry = 49 OR time_since_entry = 29` | `… WHERE time_since_entry = "49years, 29days"` ✅ |
| 9 | What visitor has February 11 as the date? | `… WHERE date = '02/11'` | `… WHERE date = "february 11"` ✅ |

- **Visual:** two cards, before ❌ (red) / after ✅ (green). Use the icons too, not only colour.
- Avoid rows like 44 ("How many points…" → gold `MIN(points_for)`): there the model "improved" by copying the dataset's odd aggregates.

### 8. The training spike (and the one-line fix)
- **Headline:** "At step 988 my model broke. One line fixed it." (loss 1.21, against an average of about 0.05 over the 50 steps before)
- **Body:** one hard batch at step 986, and AdamW's momentum carried it forward. Dev exact match fell 69% → 44%. Fix: gradient clipping at 1.0 (17% of steps clipped). No spike, and the best score went 71% → 75.5%.
- **Visual:** run 1 vs run 2 training loss, spike circled. Data: `frozen/stage7_history.json`, `frozen/stage7_history_run2.json`.

### 9. The numbers, and the twist
On **1,000 test questions** the model never saw and no decision was based on (scored once):

| | before | after |
|---|---|---|
| exact match (text) | 50.2% | 75.5% |
| **execution match (same rows returned)** | **58.9%** | **80.8%** |
| SQL that runs | 94.6% | 98.1% |

The 200-question dev set, where every choice was made, gave almost the same numbers (51.0 → 75.5%, 61.5 → 81.5%).

- On the dev set: 58 questions fixed, 9 broken, net +49 of 200.
- **The twist:** I read 30 of the remaining errors by hand: **43% weren't wrong.** Bad gold answers (17%) or a scorer too strict about text (27%: `rank = 3` vs `rank = "3"` return the same rows in SQLite). So I built a scorer that compares **results**, tested it first, and it agreed with my hand labels on all 30.
- **Visual:** the table + one bar split into model wrong 57% / bad gold 17% / scorer 27%.

### 10. What I'd tell another engineer + close
About learning this way:
1. **Ask for the plan first**, with a "done when" per stage. It turns "learn fine-tuning" into steps you can finish.
2. **Make the AI explain, not just write.** Keep asking until you could rebuild it yourself. The long conversations were the learning, not the code.
3. **Write the core yourself, and write predictions down.** That's where the understanding sticks.
4. **Trust checks, not anyone's code**, mine or Claude's.

About the results: a model learns the data's noise too (it now adds `SUM`s nobody asked for, like the gold does), and "accuracy" depends on how you score it.

- **Question to readers:** e.g. "Have you used an AI as a tutor rather than a code generator? What worked for you?"
- **Pointer:** "Plan, notebook and stage notes in the comments."
- **Next:** Stage 9: `peft`, Qwen2.5-1.5B with QLoRA, one test score per final model.

---

## Design rules
- **Size:** 1080 × 1350 px (portrait 4:5), exported as one PDF.
- **One idea per slide**, around 30–40 words. Headlines large enough to read on a phone.
- SQL and code in a monospace font. Shorten long queries with `…` rather than shrinking the text.
- **Consistent colours:** before / wrong = red + ❌, after / right = green + ✅, one neutral accent. Don't rely on colour alone.
- Slide number in a corner (1/10 …), so people know how long it is.
- 10 slides is the upper end; if it feels long, merge 5 + 6 ("wrong predictions and caught bugs") and 8 into 9.
- Tools: Google Slides, Keynote or Canva → export as PDF.

## Honesty checklist
- [x] Headline numbers are from the **1,000-row test set, scored once**; dev numbers only where a slide is about the dev analysis (fixed/broken rows, the 30 hand-read misses).
- [ ] Say the dataset is mostly simple single-table questions.
- [ ] Every example on the slides is a real row (dev row numbers noted here).
- [ ] Be clear about who wrote what: Claude wrote the plan, the skeletons and most plumbing; I wrote the ✍️ core pieces and every prediction.
- [ ] Don't claim what isn't done yet: the closed-book rebuilds (`build_example`, `LoRALinear`) are still open, and Stages 9–10 haven't started.
- [ ] No comparison with other models unless measured.

## Production steps
1. Make the open decisions above.
2. Make the visuals: the 10-stage ladder (slide 2), the loss curves (slide 8), the error breakdown (slide 9).
3. Pick the real excerpts: one Q&A from the conversations (slide 4), the predictions table (slide 5).
4. Build the slides, export to PDF, check them on a phone.
5. Write the post text (short: hook line + 2–3 lines + the question), upload the PDF as a document, give it a title.
6. Put the link in the first comment.

## Source material
- Plan and stage status: `text-to-sql-stage-plan.md`
- How each stage went (explanations, predictions, bugs): `stage-4-notes.md` … `stage-8-notes.md`
- Numbers: `stage-7-notes.md`, `stage-8-notes.md`; answer files `frozen/preds_base_fp32.jsonl`, `frozen/preds_lora_run2.jsonl`
