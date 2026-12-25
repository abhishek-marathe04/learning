# Stage 4: Turning each row into a training example (detailed notes)

Stage 4 trains nothing. It turns every dataset row (question, schema, SQL) into the exact
numbers the model will train on in Stages 5–7, and checks that they are right.

Each row becomes two lists of the **same length**:

- **`input_ids`**: the whole conversation as tokens: system prompt + user message + the SQL answer + `<|im_end|>`.
- **`labels`**: a copy of `input_ids` with every prompt position set to `-100`, so only the SQL and `<|im_end|>` remain.

PyTorch's cross-entropy loss skips every position labelled `-100`. So **the loss counts only the SQL.**

---

## 1. Cleaning train before building examples

| Step | What | Rows |
|---|---|---|
| Start | 80% split of `b-mc2/sql-create-context` | 62,861 |
| Drop broken gold | `BROKEN_GOLD` regex: SQL that selects a bare literal, e.g. `SELECT 2009 ...` | −997 → 61,864 |
| Drop gold that fails in SQLite | `check_sql`: 1,102 `query_error` + 231 `schema_error` | → 60,531 |
| Drop rows over 256 tokens | see section 2 | −29 → 60,502 |

We train only on gold SQL that actually runs, so the model never learns from broken answers.

---

## 2. Picking `max_length` (never truncate)

I measured the token length of the **full chat-templated text** (system + user + assistant SQL + end token), not just the bare prompt.

| median | p95 | p99 | max | over 256 |
|---|---|---|---|---|
| 138 | 171 | 195 | 516 | 29 rows (0.048%) |

The earlier estimate was too low because it left out the system prompt and the chat template. Those add about 90 tokens before any schema.

**Decision: `max_length = 256`, and drop the 29 longer rows.**

- **Why never truncate:** truncation cuts from the end, which is exactly where the SQL and `<|im_end|>` are. Those are the only labelled tokens. The model would learn half-finished queries and never learn to stop.
- **Why not raise the limit:** fitting the outliers needs about 516, double the worst-case sequence length and memory on the T4, to keep 0.05% of the data.
- **Headroom:** 256 is about 60 tokens above p99.

---

## 3. Special tokens (Qwen2.5)

| Token | ID | Used for |
|---|---|---|
| `<\|endoftext\|>` | 151643 | **padding** (pad token) |
| `<\|im_end\|>` | 151645 | **end of a turn** (EOS); `generate()` stops here |
| `<\|im_start\|>` | 151644 | start of a turn |

Pad and EOS are **different** tokens. That matters: if they were the same and padding were masked out of the loss, the model could also lose the signal that teaches it to stop.

What the chat template produces:

```
<|im_start|>system
 You are a SQLite expert. ...<|im_end|>
<|im_start|>user
Schema: ...  Question: ...<|im_end|>
<|im_start|>assistant
SELECT ... <|im_end|>
```

---

## 4. `build_example`, step by step

1. **Fill the user template** with the row's schema and question, the same way as at inference, so training and testing see the same format.
2. **Make the prompt messages**: system + user, no answer.
3. **Render the prompt text** with `add_generation_prompt=True`. It ends in `<|im_start|>assistant\n`, exactly where the model starts writing. This marks **where the prompt stops and the answer begins.**
4. **Make the full messages**: prompt + `{"role": "assistant", "content": gold_sql}`.
5. **Render the full text** with `add_generation_prompt=False`. The template closes the answer with `<|im_end|>`, which is how the model learns to stop.
6. **Tokenize both** with `add_special_tokens=False`. The template already added every special token, so don't add extras.
7. **Check the prefix**: `full_ids[:len(prompt_ids)] == prompt_ids`. If tokenization changed at the boundary, slicing at `len(prompt_ids)` would mask the wrong positions.
8. **Build the labels**: `[-100] * len(prompt_ids) + full_ids[len(prompt_ids):]`.
9. **Return** `input_ids`, `attention_mask` (all 1s for now; padding comes later when batching) and `labels`.

```
input_ids: [ prompt tokens ................ ]  SELECT  name  FROM  t  <|im_end|>  \n
labels:    [ -100  -100  ............. -100 ]  SELECT  name  FROM  t  <|im_end|>  \n
```

**Newline decision: keep it.** The template adds a `\n` (198) after `<|im_end|>`, so it gets a label too. That's harmless, because generation stops at `<|im_end|>` first. The checks therefore expect the graded text to be `gold SQL + "<|im_end|>\n"`.

---

## 5. Why `input_ids` contains the SQL answer

### The model can only do one thing
Given some tokens, it **guesses the next token**.

### Writing SQL is many guesses in a row
```
prompt                       → guess SELECT
prompt SELECT                → guess name
prompt SELECT name           → guess FROM
prompt SELECT name FROM      → guess t
prompt SELECT name FROM t    → guess <|im_end|>  (stop)
```
Each guess needs **the SQL written so far** as input. To practise guessing `FROM`, the model has to see `prompt SELECT name`.

### One input trains every guess at once (teacher forcing)
Instead of 5 separate inputs, we give the full sequence once. The model makes a guess at **every position** in a single forward pass. Each position is given the *correct* earlier tokens (from the dataset), not its own guesses. This is called **teacher forcing**.

So the SQL is in `input_ids` because **it's the "written so far" context for every guess after the first.**

### Labels say which guesses to grade
- `-100` means "don't grade this guess" (every prompt position: we don't want to teach the model to write system prompts or schemas).
- A real token ID means "grade this guess against this token".

The model **shifts labels by one internally**: the prediction at position *t* is compared with `labels[t+1]`. That's why `input_ids` and `labels` are the same length, and you don't shift anything yourself.

---

## 6. "Won't the model just copy the answer from its input?"

No, because of the **causal mask**. Each position can only look **left**, like reading with a card covering the rest of the line:

```
At "assistant\n":  sees [prompt]                    ████████████████  → must guess SELECT
At "SELECT":       sees [prompt] SELECT             █████████████     → must guess name
At "name":         sees [prompt] SELECT name        █████████         → must guess FROM
At "FROM":         sees [prompt] SELECT name FROM   █████             → must guess t
```

The token being guessed is always under the card. The answer is in the input, but **never where the guess is made.**

The causal mask is built into the model (Qwen is a causal LM). The `attention_mask` we return is a different thing: it only marks real tokens (1) versus padding (0).

---

## 7. Training vs using the model

At inference there is **no answer in the input**. `chat_completion` does not use `build_example`.

1. **Prompt only**: system + user with `add_generation_prompt=True`, ending in `<|im_start|>assistant\n`.
2. **`generate()` loops one token at a time**: guess a token, append it, guess again, until `<|im_end|>`. Every SQL token comes from the model's **own earlier guesses**.
3. **Decode only the new tokens**: slice off the prompt (`output_ids[len(input_ids):]`). That's the predicted SQL that `evaluate()` scores.

| | Training (`build_example`) | Inference (`chat_completion`) |
|---|---|---|
| Input | prompt + **gold SQL** | prompt **only** |
| Where the SQL tokens come from | the dataset (correct ones) | the model's own guesses |
| Can a position see its answer? | No, the causal mask hides it | No, it doesn't exist yet |
| Passes | 1 forward pass for all tokens | 1 pass per generated token |
| Goal | learn | produce an answer |

**The model never "retrieves" the answer from its input.** In training, the gold SQL is only context for the *next* guess, and the token being guessed is always hidden. At inference, there's no answer to retrieve; the model writes the whole SQL itself.

---

## 8. Checking the examples (Steps 5–7)

### What was checked
- **Step 5 (one row, by eye):** decoded the full sequence with `repr()`, printed a position / token / label table at the prompt→answer boundary and at the tail, and decoded only the graded tokens. Result: graded text == gold SQL + `<|im_end|>\n`.
- **Step 6 (`check_example(row, ex)`):** the same checks as a function that returns a list of problems (empty = correct):
  1. `input_ids`, `labels` and `attention_mask` are the same length
  2. length ≤ `max_length`
  3. the `-100`s are one solid block at the start
  4. at least one token is graded
  5. graded labels == `input_ids` at the same positions
  6. ends in `<|im_end|>` (151645), then `\n` (198)
  7. **the main one:** graded tokens decode, as text, to exactly gold SQL + `<|im_end|>\n`
- **Step 7 (1,000 random train rows):** `prefix failures: 0`, `label failures: 0`. As predicted.

### "How can this even fail?"
Some checks **can't** fail with the current code. `labels` is built by copying `full_ids` and putting `-100` in front, so checks 3 and 5 are true by construction (like writing `x = 5` and then asserting `x == 5`). They only protect against future edits, such as an off-by-one slice when padding and batching are added in Stage 5.

The real risk is in the step **before** that line. The prompt and the full text are tokenized **separately**, and we *assume* the first `len(prompt_ids)` tokens of `full_ids` are the prompt. Nothing guarantees that: a tokenizer merges characters into the longest token it knows, and the answer can **merge with the end of the prompt**.

Shown with the Qwen tokenizer:

```
"Answer: "                       → ['Answer', ':', ' ']
"Answer: " + "SELECT name..."    → ['Answer', ':', ' SELECT', ' name', ...]   ← the space merged into the SQL token
prefix ok: False

"<|im_start|>assistant\n"        → [..., 'assistant', '\n']
  + "SELECT..."                  → [..., 'assistant', '\n', 'SELECT']          ← newline doesn't merge
prefix ok: True
```

**We got 0 failures because Qwen's template ends in `\n`, which never merges with the next word.** It was luck of the template, not a guarantee. The checks are how we know.

| Check | What would break it |
|---|---|
| Prefix assert | A template or prompt ending in a space; another model's template (e.g. Llama's `[/INST] `) |
| Decoded text == gold SQL | A template that `.strip()`s messages; a tokenizer that doesn't decode back to the exact text (adds a leading space, normalises Unicode) |
| Ends in `<\|im_end\|>` | Truncation turned back on; `<\|im_end\|>` treated as plain text instead of one special token; a template that doesn't add it |
| `-100` block / labels == ids | Future edits to the masking or batching code (off-by-one slices) |

### Why bother, if the loss would tell you?
It wouldn't. **A masking bug doesn't crash anything, and the loss still goes down.** An off-by-one mask trains happily for hours and learns something slightly wrong, which might only show up as a puzzling score in Stage 8. The check costs seconds and rules that out.

### Step 8: prove the checks can fail
A check that has never failed hasn't proved anything. Break `build_example` on purpose and confirm `check_example` catches each one:
1. **No masking:** `labels = full_ids`
2. **End token masked:** set the label of `<|im_end|>` to `-100`
3. **Prompt changed by one character** in the full text only, so the prefix assert should fire

Note which check fires for each one, to see which checks actually earn their place.

---

## 9. When the checks run vs when the weights change

The checks test **the data-preparation code, not the model**. They run **once, before any training**. They don't sit inside the training loop deciding whether to update the weights.

```
Stage 4 (now)                          Stages 5–7 (later)
build_example → check_example          training loop: forward → loss → backward → update weights
      ↑                                       ↑
  checks run HERE, once,               no checks here; it trusts the saved data
  before any training exists
```

- **A check fails:** fix `build_example` and rebuild the data. No training has happened yet, so no weights are involved.
- **All checks pass:** build the full training set (Step 10) and save it. Training reads that saved data and updates the weights on every batch.

Think of proofreading the answer key before the exam, not during it.

One partial exception: the prefix `assert` lives *inside* `build_example`, so in Step 10 a broken row would crash `.map(build_example)` and could never reach the saved training set. That still happens while **building the data**, not during training.

### What actually acts on the weights: `-100`
Inside training, for every position:
- **Label is a real token ID:** it adds to the loss, so it pushes the weights.
- **Label is `-100`:** it's skipped, with zero effect on the loss or the weight update.

So **`-100` is what keeps the prompt from changing the weights**, and **the checks confirm the `-100`s were put in the right places** before training starts.

---

## 10. Steps 9–10: graded share, and building the set

### Step 9: what share of tokens is graded?
| | value |
|---|---|
| prompt tokens per row | mean 113.6, median 112 |
| graded tokens per row | mean 26.3, median 25 (min 7, max 113) |
| graded share per row | mean 18.4% (p5 13.9%, p95 23.6%) |
| **graded share of all tokens** | **18.8%** |
| fixed prompt overhead (same on every row) | 79 tokens |

- **About 81% of the compute goes into reading, not grading.** The prompt is still needed as context, but only ~1 in 5 tokens produces a gradient.
- **Without masking, the loss would mostly be about the prompt.** 79 identical tokens per row would be memorised in a few steps, and the loss would drop fast while saying almost nothing about SQL. That's the "misleading loss curve".
- **The Stage 5 loss is per SQL token**, because HF averages only over graded positions.
- **Longer SQL counts more** in a batch: a 113-token answer weighs about 16× more than a 7-token one.
- Shortening the system prompt would make training cheaper, but **the prompt must match the Stage 3 baseline token for token** to keep before and after fair. So it stays.

### Step 10: build and save
- Start: exactly **60,502** rows (asserted, so a skipped cleaning cell can't go unnoticed).
- `.map(build_example, remove_columns=...)` keeps only `input_ids` / `attention_mask` / `labels`, in the same row order. The prefix assert runs on every row, so one bad row stops the whole build.
- Built set: 60,502 rows · **max 255** · mean 139.8 tokens · `check_example` on 1,000 *built* rows: **0 failures** (Step 7 tested the function; this tests what `.map` produced).
- **No padding yet.** Each batch pads to its own longest example in Stage 5, which is cheaper than always padding to 256.

| File | Size | Why |
|---|---|---|
| `train_tokenized/` (Arrow) | 110.7 MB | Stage 5 loads it directly, no rebuild |
| `train_clean.jsonl` (text) | 15.2 MB | **Source of truth**: small, readable; `build_example` rebuilds the tokenized set exactly |

The tokenized copy is ~7× bigger than the text, because every token becomes an integer stored three times (`input_ids`, `attention_mask`, `labels`).

**Round trip checked:** reloaded first/middle/last rows equal what's in memory, and rebuilding a row from the text file gives the identical example.

⚠️ `/kaggle/working` is wiped when the session ends (unless you save a version). Download the `.jsonl` files to the project folder.

---

## 11. Gotchas I hit

- **A one-row Dataset is not a row.** `train_dataset.select(range(1))` returns a Dataset, so `row["answer"]` is a whole column object, not a string, and the assistant tokens come out as garbage. Use `train_dataset[0]` (a plain dict).
- **`truncation=True` breaks "never truncate".** Use `truncation=False` and filter long rows beforehand.
- **Measure the real text.** Length stats must use the full chat-templated string, or the system prompt and template tokens are missing.
- **`add_special_tokens=False`**, because the chat template already inserts the special tokens.
- **Saving the notebook from the editor can overwrite changes made to the file on disk.** Reload before saving.
