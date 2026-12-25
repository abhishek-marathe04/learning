# Stage 6: LoRA by hand (detailed notes)

Stage 6 builds **LoRA (Low-Rank Adaptation) myself, without `peft`**. The base model stays frozen, and only small extra matrices are trained. Building it by hand shows exactly what `peft` does for me in Stage 9.

**Done when:** trainable parameters are under 1%, the outputs match the base model before any training step, and the Stage 5 eight-example overfit still works.

**Status (23 Dec 2026): ✅ Stage 6 done.** 1,081,344 trainable (0.22%) · logits identical to base before training (max diff 0.0) · LoRA overfit: loss 0.147 → 0.0003, **8/8 generated word for word, 8/8 stopped at `<|im_end|>`** · peak memory 5.50 GB vs 10.42 GB for full fine-tuning (section 16). Remaining by the working rules: a closed-book rebuild of `LoRALinear`.

Stage 5 is closed (Step 8 memorisation check passed, see `stage-5-notes.md`).

---

## 1. The problem LoRA solves

In Stage 5 I trained **all 494M weights** (full fine-tuning). In fp32:

| | Full fine-tune (Stage 5) | LoRA (r=8, q/k/v/o) |
|---|---|---|
| Weights | 2 GB | 2 GB (frozen) |
| Gradients | 2 GB | ~4 MB |
| Adam state (2 numbers per trainable weight) | 4 GB | ~8 MB |
| **Fixed cost** | **~8 GB** | **~2 GB** |

That 8 GB is why Stage 5 needed micro-batches of 4 on the T4 (14.56 GB). LoRA frees memory for bigger batches in Stage 7.

Activations (the intermediate values saved for `backward`) do **not** shrink the same way: the data still flows through the whole model. That's an open question to think about.

---

## 2. The idea behind LoRA

### What fine-tuning does
Every linear layer holds a weight matrix **W**. Training changes it:

```
W_new = W_old + ΔW          (ΔW = "the change")
```

Full fine-tuning learns ΔW for every weight.

### The key observation
Qwen already knows English, SQL, what "how many" means and what `CREATE TABLE` looks like. My fine-tune doesn't teach it a new language. It **nudges** it: "answer in exactly this style, use COUNT here, stop after the query".

Research found that the useful changes from fine-tuning are **simple in structure**. A change that moves things along only a **few directions** works about as well as a full 896×896 change:
- Aghajanyan et al. (2020), "intrinsic dimension" of fine-tuning
- Hu et al. (2021), the LoRA paper

**LoRA's idea:** if the change is simple, don't store it as a big matrix. Store it as **two thin matrices whose product is the change**. "Low-rank" means the change moves things along only a few directions.

---

## 3. What A and B are

### A matrix is a machine
`y = W · x` takes a vector x (896 numbers) and produces y. Every output number is a mix of all the input numbers.

### Rank, with a tiny example checked by hand
A 4×4 matrix (16 numbers):

```
ΔW =  [ 3  0  1  2 ]
      [ 6  0  2  4 ]
      [ 0  0  0  0 ]
      [ 3  0  1  2 ]
```

Every row is a multiple of `[3 0 1 2]` (×1, ×2, ×0, ×1). So the whole matrix is **one column × one row**:

```
      b          a
    [ 1 ]
    [ 2 ]  ×  [ 3  0  1  2 ]   =  ΔW
    [ 0 ]
    [ 1 ]
```

That's 4 + 4 = **8 numbers instead of 16**. This matrix has **rank 1**: its output can only move along one direction.

Rank r = the sum of r such column×row pairs. Stack the r columns side by side to get **B**, and stack the r rows to get **A**:

```
ΔW  =  B  ·  A
     (out×r) (r×in)
```

### What A and B do to an input

```
x  (896 numbers)
   │
   ▼  A  (r × 896)     "squeeze": read the input, compute r summary numbers
   │
h  (r numbers, e.g. 8)
   │
   ▼  B  (896 × r)     "expand": write those r numbers back out as a correction
   │
Δy (896 numbers)  ──►  added to the frozen W·x
```

- **A is the reader.** Each of its r rows asks one question about the input ("how much of pattern #3 is in x?").
- **B is the writer.** Each of its r columns says "when pattern #3 shows up, push the output this way".
- The whole correction squeezes through **r numbers**. That narrow middle *is* the "low rank".

### The full formula

```
y = W·x  +  (B · A · x) · scale          scale = alpha / r
    ↑ frozen    ↑ trainable (A and B only)
```

### Savings at real size (one 896×896 layer, r = 8)

| | Numbers to train |
|---|---|
| Full ΔW | 896 × 896 = **802,816** |
| LoRA: A (8×896) + B (896×8) | 7,168 + 7,168 = **14,336** (56× fewer) |

---

## 4. Reading the model's numbers myself

I don't have to take anyone's numbers on trust. Every Hugging Face model ships a `config.json` describing its architecture.

### The four exercises

```python
# Exercise 1: read the config (no GPU needed)
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
print(cfg)
# fields to note: hidden_size, num_hidden_layers, num_attention_heads,
#                 num_key_value_heads, intermediate_size, vocab_size, tie_word_embeddings
```

```python
# Exercise 2: the module tree
print(train_model)
```

```python
# Exercise 3: every weight in one block, with its shape
for name, p in train_model.named_parameters():
    if name.startswith("model.layers.0."):
        print(f"{name:50s} {tuple(p.shape)}")
```

```python
# Exercise 4: count all parameters
total = sum(p.numel() for p in train_model.parameters())
print(f"{total:,}")      # 494,032,768
```

### What `print(train_model)` showed

```
Qwen2ForCausalLM(
  (model): Qwen2Model(
    (embed_tokens): Embedding(151936, 896)
    (layers): ModuleList(
      (0-23): 24 x Qwen2DecoderLayer(
        (self_attn): Qwen2Attention(
          (q_proj): Linear(in_features=896, out_features=896, bias=True)
          (k_proj): Linear(in_features=896, out_features=128, bias=True)
          (v_proj): Linear(in_features=896, out_features=128, bias=True)
          (o_proj): Linear(in_features=896, out_features=896, bias=False)
        )
        (mlp): Qwen2MLP(
          (gate_proj): Linear(in_features=896, out_features=4864, bias=False)
          (up_proj): Linear(in_features=896, out_features=4864, bias=False)
          (down_proj): Linear(in_features=4864, out_features=896, bias=False)
          (act_fn): SiLUActivation()
        )
        (input_layernorm): Qwen2RMSNorm((896,), eps=1e-06)
        (post_attention_layernorm): Qwen2RMSNorm((896,), eps=1e-06)
      )
    )
    (norm): Qwen2RMSNorm((896,), eps=1e-06)
    (rotary_emb): Qwen2RotaryEmbedding()
  )
  (lm_head): Linear(in_features=896, out_features=151936, bias=False)
```

### What Exercise 3 showed (layer 0)

```
model.layers.0.self_attn.q_proj.weight             (896, 896)
model.layers.0.self_attn.q_proj.bias               (896,)
model.layers.0.self_attn.k_proj.weight             (128, 896)
model.layers.0.self_attn.k_proj.bias               (128,)
model.layers.0.self_attn.v_proj.weight             (128, 896)
model.layers.0.self_attn.v_proj.bias               (128,)
model.layers.0.self_attn.o_proj.weight             (896, 896)
model.layers.0.mlp.gate_proj.weight                (4864, 896)
model.layers.0.mlp.up_proj.weight                  (4864, 896)
model.layers.0.mlp.down_proj.weight                (896, 4864)
model.layers.0.input_layernorm.weight              (896,)
model.layers.0.post_attention_layernorm.weight     (896,)
```

⚠️ **Trap:** PyTorch stores a Linear weight as **(out, in)**, the reverse of how it's usually said. `k_proj.weight` of shape `(128, 896)` means **896 in → 128 out**.

### The path of one token through the model

```
token ID (e.g. 4858)
  │
  ▼ embed_tokens   Embedding(151936, 896): lookup table, one 896-number row per vocab token
  │
  ▼ layers 0–23    24 identical blocks ("(0-23): 24 x" = same design repeated)
  │   ├─ input_layernorm           rescales the vector so it stays in a sensible range
  │   ├─ self_attn                 the token looks at the other tokens: q, k, v, o
  │   ├─ post_attention_layernorm
  │   └─ mlp                       each token "thinks" on its own: 896 → 4864 → 896
  │
  ▼ norm           final rescale
  ▼ lm_head        Linear(896 → 151936): a score for every possible next token
```

Details:
- **q, k, v have a bias; o doesn't.** That's a Qwen design choice.
- **Norms have only 896 numbers each.** They scale values and don't mix them.
- **The MLP widens to 4864 (about 5.4× hidden), then narrows back.** Most of the stored "knowledge" lives here.

---

## 5. Checking the total of 494,032,768 by hand

### One block

| Piece | Calculation | Parameters |
|---|---|---|
| q_proj | 896×896 + 896 bias | 803,712 |
| k_proj | 128×896 + 128 | 114,816 |
| v_proj | 128×896 + 128 | 114,816 |
| o_proj | 896×896 | 802,816 |
| **Attention** | | **1,836,160** |
| gate + up + down | 3 × (4864×896) | **13,074,432** |
| 2 norms | 2 × 896 | 1,792 |
| **One block** | | **14,912,384** |

### The whole model

| Piece | Parameters |
|---|---|
| embed_tokens: 151,936 × 896 | 136,134,656 |
| 24 blocks: 24 × 14,912,384 | 357,897,216 |
| final norm | 896 |
| lm_head: 896 × 151,936 | 136,134,656 ❓ |
| Sum **with** lm_head | 630,167,424 |
| Sum **without** lm_head | **494,032,768** ✅ matches `parameters()` |

### The surprise: tied weights
`lm_head` isn't counted because in Qwen 0.5B **`lm_head` and `embed_tokens` are the same tensor in memory**: one 151936×896 table used twice. At the input it maps "token ID → vector", and at the output "vector → score for each token". `parameters()` lists each tensor only once. This saves 136M parameters, a big deal in a small model.

```python
print(train_model.lm_head.weight is train_model.model.embed_tokens.weight)   # True
print(train_model.config.tie_word_embeddings)                                # True
```

### Where the parameters live

| | Parameters | Share |
|---|---|---|
| Embedding (shared with lm_head) | 136.1M | **27.6%** |
| Attention (24 blocks) | 44.1M | **8.9%** |
| MLP (24 blocks) | 313.8M | **63.5%** |
| Norms | ~0.04M | ~0% |

- About **28% of the model is just the vocabulary table**: a big vocabulary in a small model.
- Attention is **only 9%**, so LoRA on q/k/v/o adapts "which tokens to look at", not the bulk of the knowledge in the MLP.

---

## 6. Attention, heads and GQA (why k and v output 128)

*I asked for this answer directly. Worth re-deriving closed-book later.*

### What q, k, v and o do
Every token produces three vectors:

| | Question it answers | Example token: `count` in "how many products" |
|---|---|---|
| **q** (query) | "What am I looking for?" | "Is there a noun I should be counting?" |
| **k** (key) | "What do I contain?" | `products` → "I'm a plural noun, a thing" |
| **v** (value) | "If you pick me, here's my information" | `products` → its actual meaning |

Each token compares its **q** against every other token's **k**. A good match means "pay attention", and the token collects those tokens' **v**. **o_proj** mixes the collected information back into one 896-wide vector.

### Heads
One question at a time is limiting, so the 896 numbers of q are **split into independent pieces, called heads**. Each head asks its own question in parallel (one might track "which column?", another "which aggregate?", another "what's the WHERE value?").

### Where 128 comes from
Config: `num_attention_heads = 14`, `num_key_value_heads = 2`.

```
width of one head:   896 ÷ 14 = 64
q_proj:              14 heads × 64 = 896   → 896 → 896 ✅
k_proj, v_proj:       2 heads × 64 = 128   → 896 → 128 ✅
```

### Grouped-Query Attention (GQA)
The 14 query heads are split into 2 groups of 7, and **each group shares one key head and one value head**:

```
query heads:  [q1 q2 q3 q4 q5 q6 q7]   [q8 q9 q10 q11 q12 q13 q14]
                       │                             │
key/value:          [k1, v1]                      [k2, v2]
```

**Why:** during generation the model caches every past token's k and v (the **KV cache**). Seven times fewer k/v heads means a 7× smaller cache, and quality barely drops.

---

## 7. LoRA parameter counts

### The rule
> **A = r × in** (matches the layer's **input**) · **B = out × r** (matches its **output**) · only **r** is my choice.
> LoRA params for one layer = **r × (in + out)**.

### k_proj at r = 8

```
x (896) ──► A ──► h (8) ──► B ──► Δy (128)
```

| Matrix | Shape | Why | Numbers |
|---|---|---|---|
| A | 8 × 896 | 896 in → squeezed to 8 | 7,168 |
| B | 128 × 8 | 8 → expanded to k_proj's output of 128 | 1,024 |
| **Total** | | | **8,192** |

### All four attention layers at r = 8

| Layer | in → out | r × (in + out) | LoRA params |
|---|---|---|---|
| q_proj | 896 → 896 | 8 × 1792 | 14,336 |
| k_proj | 896 → 128 | 8 × 1024 | 8,192 |
| v_proj | 896 → 128 | 8 × 1024 | 8,192 |
| o_proj | 896 → 896 | 8 × 1792 | 14,336 |
| **One block** | | | **45,056** |
| **24 blocks** | | | **1,081,344 (0.22% of 494M)** |

### My check: down_proj (4864 → 896) at r = 8 ✅
- A = 8 × 4864 = 38,912
- B = 896 × 8 = 7,168
- **Total = 46,080**

Here **A** is the big one, because down_proj's *input* is the wide side.

---

## 8. Initialisation: why A is random and B is zero

### What we want at step 0
Before training, the wrapped model must behave **exactly** like the original Qwen. It already scores 50% on dev, so random noise from step 1 would damage a working model before it had learned anything.

```
y = W·x + B·A·x  =  W·x      → so B·A·x must be 0
```

With **B = 0**, `B·A·x = 0` whatever A is. This is the **identity check** (plan step 5): before any step, logits must equal the base model's exactly.

### Why not A = 0 as well? (single-number version)
Treat W, A, B and x as ordinary numbers: `y = W·x + B·A·x`. The gradients are:

```
dy/dB = A·x       ← B's gradient depends on A
dy/dA = B·x       ← A's gradient depends on B
```

**Both 0:** `dy/dB = 0` and `dy/dA = 0`. Neither moves, ever. Each waits for the other, the loss never changes, and **LoRA learns nothing**.

**A random (say 0.5), B = 0:**
```
step 1:  dy/dB = 0.5·x ≠ 0  → B moves ✅    dy/dA = 0 → A waits
step 2:  B ≠ 0 now, so dy/dA = B·x ≠ 0 → A moves too ✅
```

With real matrices: `dL/dB = g·(A·x)ᵀ` and `dL/dA = Bᵀ·g·xᵀ` (g = gradient arriving at Δy). Same idea: each gradient passes through the other matrix.

| Setup | Output at start | Can it learn? |
|---|---|---|
| A = 0, B = 0 | Same as Qwen ✅ | ❌ stuck forever |
| A random, B random | Random noise added ❌ | ✅ |
| **A random, B = 0** | **Same as Qwen ✅** | **✅** |
| A = 0, B random | Same as Qwen ✅ | ✅ (A moves at step 1, B at step 2) |

My check ✅: A = 0 with B random also works. **B = 0 is just the convention** (original paper and `peft`). We follow it.

---

## 9. alpha and scale

### The formula
```
y = W·x + (B·A·x) · scale          scale = alpha / r
```

### The problem: the LoRA output grows with r
One output number of the correction is a **sum of r terms**:
```
Δy₁ = B₁₁·h₁ + B₁₂·h₂ + ... + B₁ᵣ·hᵣ
```

Tiny example: after the first step each B entry has moved by about **0.01** (with Adam, the first step is about the same size whatever r is, and the terms tend to push the same way), and each h is about **1**:

| | Terms in the sum | Raw Δy, roughly |
|---|---|---|
| r = 8 | 8 × 0.01 | 0.08 |
| r = 16 | 16 × 0.01 | 0.16 |

Doubling r doubled the update with the same learning rate. Without a fix, **every new r would need a new learning rate**.

### The fix: divide by r (alpha fixed at 16)

| | Raw Δy | scale = 16 / r | Final Δy |
|---|---|---|---|
| r = 8 | 0.08 | 2 | **0.16** |
| r = 16 | 0.16 | 1 | **0.16** |

Dividing by r **cancels r out**.

### What alpha is
Once r is cancelled, **alpha is the knob for overall LoRA strength**, much like a multiplier on the learning rate for the LoRA part. Rule of thumb: **alpha = 2 × r**, so r=8 → alpha=16 → scale=2. A convention, not a law. (rsLoRA, a variant, divides by √r instead.)

### My checks
**Q: r = 8 → r = 32 but alpha left at 16?** I said scale = 0.5 ✅, but update "half the size" ❌. **It's about the same size**: the scale dropped 4× (2 → 0.5) while the raw sum grew 4× (8 → 32 terms).

| | Raw Δy | scale | Final Δy |
|---|---|---|---|
| r = 8, alpha = 16 | 0.08 | 2 | **0.16** |
| r = 32, alpha = 16 | 0.32 | 0.5 | **0.16** |
| r = 32, alpha = 64 (kept alpha = 2r) | 0.32 | 2 | **0.64** (4× bigger) |

Two ways to change r:
- **Keep alpha fixed** → the update stays the same size, and the same learning rate should still work.
- **Keep alpha = 2r** → the scale stays 2, but the update grows with r (like quietly raising the learning rate).

**Q: r = 8, alpha 16 → 32?** I said it doubles the update, like changing the learning rate ✅. So people usually fix alpha and tune only the learning rate.

> **Rule to remember:** look at the **final** update, not the scale on its own:
> final ≈ (r × term size) × (alpha / r) = **alpha × term size**. The update size depends on **alpha**, not r.

---

## 10. Which layers to wrap

LoRA can wrap **any** linear layer. It's a design decision. Choices at r = 8:

| Choice | Layers per block | LoRA params per block | × 24 | Share of 494M |
|---|---|---|---|---|
| q, v only (original LoRA paper) | 2 | 14,336 + 8,192 = 22,528 | 540,672 | 0.11% |
| **q, k, v, o (all attention)** | 4 | 45,056 | **1,081,344** | **0.22%** |
| Attention + MLP (gate, up, down) | 7 | 45,056 + 3 × 46,080 = 183,296 | 4,399,104 | 0.89% |

(gate and up are 896 → 4864, the same r × (in + out) as down_proj = 46,080.)

How to think about it:
- **Attention** decides *which tokens to look at* ("this question word maps to that schema column"). Only 9% of the model.
- **MLP** holds most of the stored knowledge (63%). Wrapping it gives LoRA more room to change behaviour.
- The QLoRA paper found that wrapping **all linear layers** usually works best for the same budget. Still under 1% here.
- **Not wrapped:** `embed_tokens` / `lm_head` (huge, and tied together), and the norms (tiny, no matrix to factor).

**Decision for this project:** start with **q, k, v, o** (as the plan says). The wrapper is generic, so adding the MLP later is a one-line change to the list of layer names. Possible Stage 7 experiment: compare attention-only vs attention + MLP on dev.

### Why not wrap `lm_head`? (my answer, corrected)
I said "it would change `embed_tokens`" and "B would be 751,936". Both half right:
- **Size:** B = out × r = **151,936 × 8 = 1,215,488**, plus A (8 × 896 = 7,168) = **1,222,656**. That's **more than all 96 attention adapters together** (1,081,344), for one layer, and mostly spent on scores for tokens that never appear in SQL.
- **Tied weights, more precisely:** during training the shared table `W` is frozen and LoRA never edits it. `B·A·x` is added only inside the `lm_head` wrapper. So `embed_tokens` does **not** change; **only the output side changes**. That's the awkward part: the model was pretrained with input and output as *one* table, and now they quietly come apart.
- **If LoRA is later merged** into the weights (`W_new = W + B·A·scale`), it writes into the shared tensor, and *then* `embed_tokens` changes too.

So: huge, wasted on irrelevant tokens, and fights the tied weights → skip it.

---

## 11. Learning rate (kept short on purpose)

I got confused by a detailed derivation, so only the part that matters is kept here:

> **LoRA needs a higher learning rate than full fine-tuning.** Stage 5 used **1e-5**; LoRA will use **2e-4**. Check whether it's right by **watching the loss**, exactly like Stage 5.

Why higher, in one sentence: LoRA trains only a few small numbers that start at zero (and pass through A's small values), so each step has less effect and needs bigger steps.

| Symptom | Meaning |
|---|---|
| Loss barely moves | lr too low, **or** a bug (B not training) |
| Loss falls steadily towards 0 | ✅ |
| Loss jumps, spikes or becomes `NaN` | lr too high |

**Telling "lr too low" from "bug" when the loss doesn't move: look at B.**

```python
print(layer.lora_b.abs().max())   # exactly 0.0 → B never trained (bug); small but non-zero → lr just too small
```

---

## 12. Writing `LoRALinear` ✍️ (Step 2)

### What the class needs
- **Receives:** the original linear layer (e.g. `q_proj`), `r`, `alpha`.
- **`__init__`:** keep the original layer (frozen) · create **A** `(r, in_features)` small random · create **B** `(out_features, r)` zeros · store `scale = alpha / r`.
- **`forward(x)`:** `base(x) + (x → A → B) × scale`.

### My first draft and the review

```python
self.lora_a = nn.Parameter(torch.randn(r, base.in_features))        # values ~1: too big
self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))       # created on the CPU
```

1. **A too big.** `torch.randn` gives values of size ~1. Invisible at step 0 (B = 0 hides A), but once B moves, each of the 8 numbers in `x @ A.T` is a sum over 896 inputs, about 30× too large, and the loss would likely spike. Fix: `* 0.01`.
2. **Wrong device.** `torch.randn`/`torch.zeros` create tensors **on the CPU in fp32**, but `base` is **on the GPU**. The first forward pass would fail with "Expected all tensors to be on the same device". Fix: create them with `device=base.weight.device, dtype=base.weight.dtype`.

### Second draft: a subtle bug ⚠️

```python
self.lora_a = nn.Parameter(torch.randn(r, base.in_features, device=device)) * 0.01     # ❌
```

Python runs it inside out: it creates a Parameter, then `* 0.01`. **Maths on a Parameter returns an ordinary tensor.** So `self.lora_a` is a plain tensor, and PyTorch only registers attributes that *are* `nn.Parameter`s:
- `model.parameters()` doesn't list A → **the optimizer never updates A**
- `.to(device)` and `state_dict()` (saving) skip it too

**No error at all.** It would train only B, silently. Fix: move `* 0.01` **inside** `nn.Parameter(...)`. Also `dtype` was computed but not used: pass `dtype=dtype` to both.

### Final version

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        device = base.weight.device
        dtype  = base.weight.dtype
        self.lora_a = nn.Parameter(torch.randn(r, base.in_features, device=device, dtype=dtype) * 0.01)
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, device=device, dtype=dtype))
        self.scale = alpha / r

    def forward(self, x):
        # 1. Pass x through the frozen base layer
        base_out = self.base(x)

        lora_out = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale

        return base_out + lora_out
```

### Why `F.linear` works
`F.linear(x, W)` computes **`x @ W.T`**, exactly what's needed:

```
x                         (batch, seq, 896)
F.linear(x, A)      →     (batch, seq, 8)        x @ A.T     A is (8, 896)
F.linear(…, B)      →     (batch, seq, 896)      … @ B.T     B is (896, 8)
× scale + base(x)   →     (batch, seq, 896)      must match base(x) to add
```

---

## 13. Testing `LoRALinear` on one layer

Test the wrapper on **one** real layer before touching the whole model:

```python
# Test LoRALinear on ONE layer before touching the whole model
layer = train_model.model.layers[0].self_attn.q_proj          # the real q_proj, 896 -> 896
lora = LoRALinear(layer, r=8, alpha=16)

# 1. Are A and B registered as parameters? (this is what catches the * 0.01 bug)
names = [n for n, _ in lora.named_parameters()]
print("1. parameters:", names)

# 2. Shapes
print("2. A:", tuple(lora.lora_a.shape), " B:", tuple(lora.lora_b.shape))

# 3. Identity check: since B = 0, the output must equal the original layer EXACTLY
x = torch.randn(2, 5, 896, device=layer.weight.device, dtype=layer.weight.dtype)   # fake batch: 2 sequences, 5 tokens
with torch.no_grad():
    same = torch.equal(lora(x), layer(x))
print("3. identical to base:", same)

# 4. Does a gradient reach BOTH A and B? (B should get one, A should get exactly zero at step 0, because B = 0)
lora(x).sum().backward()
print("4. grad A max:", lora.lora_a.grad.abs().max().item(), "  grad B max:", lora.lora_b.grad.abs().max().item())
```

### Result (matched my predictions)

```
1. parameters: ['lora_a', 'lora_b', 'base.weight', 'base.bias']
2. A: (8, 896)  B: (896, 8)
3. identical to base: True
4. grad A max: 0.0   grad B max: 4.73438024520874
```

- **1:** `lora_a` is listed, so the `* 0.01` bug is fixed. 4 names, not 3: q_proj has `bias=True`. **But `base.weight` and `base.bias` are trainable too** → full fine-tuning again unless the base is frozen (Step 1).
- **3:** B is all zeros, so the LoRA part adds exact zeros. `torch.equal` is bit-for-bit, not "close enough".
- **4:** the single-number init example on a real layer. `dL/dB` depends on `A·x` (≠ 0), `dL/dA` depends on `B` (= 0). After the first optimizer step B ≠ 0, and A starts learning.

---

## 14. Fresh model and freezing (Step 1)

### Why a fresh model
`train_model` is the **overfit** Stage 5 model (bent towards 8 rows: the MIN/MAX habit). Stage 6 starts from **clean Qwen**, so the identity check compares against the real base model and the LoRA overfit is a fair re-run of Stage 5. New name, `lora_model`, so it can't be confused with the old one. (`lora_model` is plain Qwen that LoRA goes *into*, not something to wrap.)

```python
# Stage 6, Cell A: free the Stage 5 model, then load a FRESH Qwen for LoRA.
# train_model is the overfit model (bent towards 8 rows), so LoRA must start from clean weights.
import torch
from transformers import AutoModelForCausalLM

# Free everything from Stage 5 that still holds GPU memory:
# - train_model + optimizer: the weights and Adam state (~6 GB)
# - outputs, loss, batch: tensors from the last training step (outputs.logits alone is ~0.5 GB)
# - layer, lora, x: the single-layer LoRALinear test still points at train_model's q_proj
free_gpu("train_model", "optimizer", "outputs", "loss", "batch", "batches", "layer", "lora", "x")

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
device = torch.device("cuda")

lora_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32).to(device)
lora_model.config.use_cache = False      # same as Stage 5: the KV cache only helps generation

gpu_mem("fresh lora_model loaded")
```

Result:
```
after freeing ...      allocated= 0.02 GB   peak=10.42 GB
fresh lora_model       allocated= 2.00 GB   peak=10.42 GB
```
- **0.02 GB after freeing:** everything from Stage 5 was really released. `layer` and `lora` mattered: while anything points at part of `train_model`, Python can't throw it away.
- **2.00 GB after loading** = 494M × 4 bytes ≈ 1.98 GB. Weights only.
- The old Step 0 cells that use `train_model` now raise `NameError` (expected). Change them to `lora_model` to rerun them.

### Freezing
Every parameter has a flag, `requires_grad`: `True` → gradient computed, optimizer can update it; `False` → no gradient, no Adam state (frozen).

```python
# 1. Freeze the entire base model before wrapping for lora
for param in lora_model.parameters():
    param.requires_grad = False

trainable_params = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in lora_model.parameters())
print(f"Trainable: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.2f}%)")
```

```
Trainable: 0 / 494,032,768 (0.00%)    ✅
```

(`numel()` = "number of elements": the count of numbers in a tensor.)

### Order matters: freeze first, then wrap
```
1. load fresh model
2. freeze ALL its parameters        ← one loop over model.parameters() covers every layer
3. create LoRALinear(...) for each q/k/v/o and swap it in
4. count trainable parameters
```
If I wrapped first and froze second, the loop would also find `lora_a` and `lora_b` (now inside the model) and freeze them too: **nothing would train**, and the count would print 0. Freezing first touches only the original weights; the LoRA matrices are created afterwards, trainable by default (`nn.Parameter` has `requires_grad=True`). The **class definition** can sit anywhere; what matters is when the **instances** are created.

---

## 15. Why wrap layers, not the whole model

*My question: "I thought we'd wrap the whole `lora_model` inside our instance. Why pick and replace these layers?"*

### `LoRALinear` needs ONE matrix
```
y = W·x + (B·A·x) · scale
```
A must match W's **input** size and B must match W's **output** size. So it only makes sense around **one linear layer**.

The model isn't one matrix. It's a **pipeline**:
```
token IDs → embedding lookup → [ 24 × (norm → attention → norm → MLP) ] → norm → lm_head → scores
```
Each block has 7 linear layers plus things that aren't matrices at all (norms, softmax, activations). There's no single "W of the model". `LoRALinear(lora_model)` would fail at once: the model has no `in_features` or `out_features`.

### LoRA on a model = many small adapters, one per chosen linear layer
```
block 0:   q_proj ← LoRA    k_proj ← LoRA    v_proj ← LoRA    o_proj ← LoRA    (MLP untouched)
block 1:   q_proj ← LoRA    k_proj ← LoRA    v_proj ← LoRA    o_proj ← LoRA
...
block 23:  q_proj ← LoRA    k_proj ← LoRA    v_proj ← LoRA    o_proj ← LoRA
```
4 × 24 = **96 small `LoRALinear` adapters**, each with its own A and B.

> **Analogy:** the model is a machine with hundreds of gears. Don't put one big filter in front of the machine; attach a **small adjustment knob to 96 chosen gears**. The gears (frozen W) stay the same; only the knobs (A and B) get tuned.

### Why inside, not one adapter at the start or end
One adapter at the start or end wouldn't change the model's **internal processing**. We want to change *how it thinks* at every layer (e.g. "which schema column should this question word attend to?"), and that happens inside attention.

### Why "pick and replace" is how it's done in code
PyTorch builds the model as a tree of modules. When block 0 runs, it calls `self.q_proj(x)` on whatever module is stored under the name `q_proj`. Store a `LoRALinear` there and the model calls **my** module without knowing anything changed. My module runs the original (`self.base`) and adds the LoRA part.

```
before:   self_attn.q_proj = Linear(896 → 896)
after:    self_attn.q_proj = LoRALinear( base = Linear(896 → 896),  A, B )
```

Replacing one layer is just assigning to the attribute:
```python
attn = lora_model.model.layers[0].self_attn
attn.q_proj = LoRALinear(attn.q_proj, r=8, alpha=16)
```
For all 4 names in all 24 blocks: loop over `lora_model.model.layers`, and use `getattr(obj, name)` / `setattr(obj, name, value)` to read and replace by name. That's exactly what `peft` does internally, 96 times.

---

## 16. Steps 3–6: swap, count, identity check, LoRA overfit

### Step 3: the swap ✍️

```python
for layer in lora_model.model.layers:
    layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, r=8, alpha=16)
    layer.self_attn.k_proj = LoRALinear(layer.self_attn.k_proj, r=8, alpha=16)
    layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, r=8, alpha=16)
    layer.self_attn.o_proj = LoRALinear(layer.self_attn.o_proj, r=8, alpha=16)
```

- **My first draft had `layer.self_attn.attn.q_proj`** → `AttributeError: 'Qwen2Attention' object has no attribute 'attn'`. In the example, `attn` was just a *variable name* for `self_attn`. The real path (from `print(model)`) is `layers[i] → self_attn → q_proj`.
- The right side runs first (reads the original, builds the wrapper), then the assignment stores the wrapper under the same name.
- **Don't run the swap cell twice:** it would try `LoRALinear(LoRALinear(...))` (fails at `base.weight`). If it needs rerunning, reload and freeze first. Optional guard: `assert isinstance(layer.self_attn.q_proj, nn.Linear), "already wrapped: reload the model first"`.
- **Unsure of the state? Check it read-only** instead of rerunning: `type(lora_model.model.layers[0].self_attn.q_proj).__name__` prints `Linear` (not wrapped) or `LoRALinear` (wrapped).
- VS Code gotcha: Claude reads the saved `.ipynb`, so **save (Cmd+S)** after running, or the file shows old code and old outputs.

### Step 4: count ✅

```
LoRALinear(
  (base): Linear(in_features=896, out_features=896, bias=True)
)
Trainable: 1,081,344 / 495,114,112 (0.22%)
```
- Exactly the hand-computed number (r × (in + out), section 7).
- **The total went up**: 494,032,768 + 1,081,344 = 495,114,112. The total counts every parameter, frozen or not; nothing was replaced (the originals live on as `base`).
- A and B don't show in the printout: PyTorch prints only sub-*modules*, not plain `nn.Parameter`s.

### Step 5: identity check on the whole model ✅

```python
# Step 5: identity check on the WHOLE model. Before any training, LoRA (B = 0) must change nothing.
# Compare against a fresh, unwrapped copy of the same model, on a real training example.
ref_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32).to(device)
ref_model.eval()
lora_model.eval()

ex = overfit_rows[0]                                            # one real example from Stage 5 (no padding needed)
input_ids = torch.tensor([ex["input_ids"]], device=device)      # shape (1, length)

with torch.no_grad():                                           # no training here, so don't store anything for backward
    ref_logits  = ref_model(input_ids=input_ids).logits
    lora_logits = lora_model(input_ids=input_ids).logits

print("logits shape:", tuple(lora_logits.shape))
print("identical:", torch.equal(ref_logits, lora_logits))
print("max abs difference:", (ref_logits - lora_logits).abs().max().item())

free_gpu("ref_model", "ref_logits", "lora_logits")
```

```
logits shape: (1, 196, 151936)
identical: True
max abs difference: 0.0
after freeing ref_model, ref_logits, lora_logits allocated= 2.01 GB   peak=10.42 GB
```

### Reading the logits shape `(1, 196, 151936)`
"For **1** sequence, at each of **196** positions, a score for each of **151,936** possible next tokens."

- A **logit** is a raw score ("how much does the model think token X comes next?"). **softmax** turns a position's 151,936 scores into probabilities that sum to 1.
- **A prediction at every position:** position *t* predicts token *t+1*, having seen only tokens up to *t* (causal mask). One forward pass = 196 predictions at once. This is Stage 4's "shift by one".
- **Only graded positions count:** where the next label is `-100` (the prompt), the prediction is computed and ignored. That's the 18.8% graded share from Stage 4.
- **Memory:** 196 × 151,936 × 4 bytes ≈ **119 MB for one example**, ~0.5 GB for a batch of 4, plus copies during backward. **LoRA doesn't shrink this**: it depends on batch size, length and vocabulary, not on trainable parameters.

### Step 6a: optimizer

```python
trainable_parameters = [p for p in lora_model.parameters() if p.requires_grad]
lora_optimizer = torch.optim.AdamW(trainable_parameters, lr=2e-4, weight_decay=0.0)
```
- My first draft passed `lora_model.parameters()`. To be fair, AdamW skips parameters whose `.grad` is `None` (frozen ones never get one), so it would have worked without extra memory. Passing the list is still the right habit: it **states the intent** and is a **safety net** if a frozen weight ever got a gradient by mistake.
- Sanity check: `len(trainable_parameters)` should be 192 (96 adapters × A and B).

### Step 6b: training loop (the Stage 5 loop with the model and optimizer swapped)

```python
batches = [collate(list(overfit_rows.select(range(0, 4)))),
           collate(list(overfit_rows.select(range(4, 8))))]      # rebuilt: free_gpu deleted them

# Train lora on overfit rows
lora_model.train()                                   # training mode (always set it explicitly)

num_passes = 30
torch.cuda.reset_peak_memory_stats()     # so "peak" measures THIS run, not Stage 5's 10.42 GB
step = 0
for pass_idx in range(num_passes):              # repeat the same 8 examples many times
    pass_losses = []
    for batch in batches:                       # 2 micro-batches of 4
        batch = {k: v.to(device) for k, v in batch.items()}

        outputs = lora_model(**batch)                # same as input_ids=..., attention_mask=..., labels=...
        loss = outputs.loss                     # HF shifted the labels and skipped -100 for us

        loss.backward()                         # compute gradients
        lora_optimizer.step()                        # update the weights
        lora_optimizer.zero_grad()                   # reset gradients for the next step

        pass_losses.append(loss.item())
        if step == 0:
            gpu_mem("after first step")         # Adam's state is tiny now (~8 MB, LoRA params only)
        step += 1

    print(f"pass {pass_idx + 1:2d}/{num_passes} | batch 1: {pass_losses[0]:.4f}  "
          f"batch 2: {pass_losses[1]:.4f} | mean: {sum(pass_losses) / len(pass_losses):.4f}")
```

`torch.cuda.reset_peak_memory_stats()` matters: `peak` otherwise means "since the session started" (still Stage 5's 10.42 GB), and LoRA's real peak couldn't be seen.

### Result

```
after first step               allocated= 2.49 GB   peak= 5.50 GB
pass  1/30 | batch 1: 0.2035  batch 2: 0.0900 | mean: 0.1467
pass  2/30 | batch 1: 0.1292  batch 2: 0.0390 | mean: 0.0841
pass  3/30 | batch 1: 0.0857  batch 2: 0.0188 | mean: 0.0523
pass  4/30 | batch 1: 0.0640  batch 2: 0.0094 | mean: 0.0367
pass  5/30 | batch 1: 0.0481  batch 2: 0.0048 | mean: 0.0265
pass 10/30 | batch 1: 0.0069  batch 2: 0.0011 | mean: 0.0040
pass 14/30 | batch 1: 0.0011  batch 2: 0.0008 | mean: 0.0010
pass 15/30 | batch 1: 0.0010  batch 2: 0.0006 | mean: 0.0008
pass 20/30 | batch 1: 0.0006  batch 2: 0.0003 | mean: 0.0004
pass 30/30 | batch 1: 0.0003  batch 2: 0.0002 | mean: 0.0003
```

### My predictions vs the result

| | My prediction | Result | |
|---|---|---|---|
| First loss | about the same as Stage 5 | **0.2035, exactly the same** | ✅ |
| Passes to mean < 0.001 | (not given) | **pass 15** (Stage 5: pass 10) | |
| Memory | more (more params) | **peak 5.50 GB** (Stage 5: 10.42 GB) | ❌ about half |

**1. Exactly the same first loss.** Batch 1 of pass 1 is computed *before any weight changes*. The identity check proved `lora_model` = plain Qwen bit for bit, and Stage 5 also started from plain Qwen on the same rows. Same model + same input = same loss, to every decimal.

**The batch 2 difference is the interesting part:**

| | Pass 1, batch 2 |
|---|---|
| Stage 5 (full fine-tune) | **0.7305**, a jump |
| LoRA | **0.0900**, no jump |

Stage 5's first Adam step moved **all 494M weights** by ~lr each and jolted the model. LoRA's first step only moves B a little away from 0, so behaviour changes gently. **The B = 0 start makes training begin smoothly from exact Qwen.**

**2. Slower, as expected.**

| Mean loss | Stage 5 | LoRA |
|---|---|---|
| < 0.05 | pass 3 | pass 4 |
| < 0.001 | pass 10 | pass 15 |
| Final (pass 30) | 0.0001 | 0.0003 |

Only 0.22% of the weights adjust, and each change squeezes through r = 8 directions, so it needs more steps. But it gets there: **1.08M parameters are enough to memorise 8 queries.**

**3. Less memory, not more.** Memory is driven by what each parameter needs during training, not by the total count:

| | Stage 5 (full fine-tune) | LoRA |
|---|---|---|
| Weights (all 494M, stored either way) | 2 GB | 2 GB |
| Gradients (trainable only) | 2 GB | ~4 MB |
| Adam state (trainable only) | 4 GB | ~8 MB |
| **Peak (measured)** | **10.42 GB** | **5.50 GB** |

- **Frozen weights cost only storage.** The 1.08M extra params add a few MB.
- The rest of the 5.5 GB peak (~3.5 GB beyond the weights) is mostly **activations** (values saved for `backward`, including the logits). LoRA doesn't shrink them; in Stage 7 they decide the batch size.
- The 2.49 GB "after first step" = 2 GB weights + ~0.48 GB held by `outputs` (the last batch's logits: 4 × 196 × 151,936 × 4 bytes).

### Step 6c: generation check ✅

Low loss is measured with **teacher forcing** (the model always sees the correct previous tokens). Generation is harder. Same cell as Stage 5 Step 7 with `train_model` → `lora_model` (`.eval()` and `model=lora_model`). `chat_completion` passes `use_cache=True` to `generate()`, which overrides `config.use_cache = False`, and LoRA works with the KV cache (it only caches k_proj/v_proj *outputs*).

```
--- 0 | prompt match: True | exact: True | stopped at <|im_end|>: True (59 tokens)
--- 1 | prompt match: True | exact: True | stopped at <|im_end|>: True (21 tokens)
--- 2 | prompt match: True | exact: True | stopped at <|im_end|>: True (30 tokens)
--- 3 | prompt match: True | exact: True | stopped at <|im_end|>: True (20 tokens)
--- 4 | prompt match: True | exact: True | stopped at <|im_end|>: True (17 tokens)
--- 5 | prompt match: True | exact: True | stopped at <|im_end|>: True (14 tokens)
--- 6 | prompt match: True | exact: True | stopped at <|im_end|>: True (26 tokens)
--- 7 | prompt match: True | exact: True | stopped at <|im_end|>: True (36 tokens)

prompt matches: 8/8   exact: 8/8   stopped cleanly: 8/8
```

Identical to Stage 5, down to the token counts (59, 21, 30, 20, 17, 14, 26, 36): the same 8 queries, word for word, each ending at `<|im_end|>`.

---

## 17. Decisions so far

| Setting | Value | Why |
|---|---|---|
| Layers | q_proj, k_proj, v_proj, o_proj (all 24 blocks) | The plan's choice; easy to extend to MLP |
| Rank r | 8 | SQL from a short schema is a narrow skill |
| alpha | 16 (scale = 2) | Common convention alpha = 2r |
| Init | A `randn × 0.01`, B = 0 | Start as exact Qwen, and still able to learn |
| Dropout | none | We're trying to overfit 8 examples first |
| Learning rate | 2e-4 | About 10× Stage 5's 1e-5: LoRA starts from zero and needs bigger steps |
| Precision | fp32, `.to(device)` | Same as Stage 5, so the comparison is fair |
| Expected trainable | 1,081,344 (0.22%) | Must be under 1% |

---

## 18. Plan steps (from the stage plan)

| # | Step | What it involves | Status |
|---|---|---|---|
| 1 | Freeze the base model | `requires_grad = False` on every parameter | ✅ fresh `lora_model` (2.00 GB), trainable 0 / 494,032,768 |
| 2 | Write a `LoRALinear` module ✍️ | Wraps a linear layer: `W·x + (B·A·x) · scale`, A random, **B zeros** | ✅ written by me; 2 review fixes; single-layer test passed 4/4 |
| 3 | Replace the attention projections | Swap q/k/v/o in all 24 layers for the wrapper | ✅ written by me (fix: no `.attn`) |
| 4 | Count trainable parameters | Expect 1,081,344 (0.22%) | ✅ 1,081,344 / 495,114,112 (0.22%) |
| 5 | Identity check | Logits identical to the base model before any step (because B = 0) | ✅ `torch.equal` True, max diff 0.0 |
| 6 | Rerun the Stage 5 overfit with LoRA | 8/8 memorised, each stopping at `<\|im_end\|>` | ✅ loss 0.147 → 0.0003; 8/8 exact, 8/8 stopped; peak 5.50 GB |

---

## 19. Open questions

1. ~~Will activation memory shrink as much as gradient and Adam memory?~~ **No.** Peak 5.50 GB = 2 GB weights + ~3.5 GB mostly activations; gradients and Adam dropped to MBs, but activations depend on batch × length (and the vocab-sized logits), not on trainable params.
2. ~~More or fewer passes than Stage 5?~~ **More:** mean < 0.001 at pass 15 vs pass 10; final 0.0003 vs 0.0001.
3. ~~Why would wrapping `lm_head` be awkward in this model?~~ Answered in section 10.
4. Closed-book: re-derive 896 → 128 for k_proj from the config (heads, head width, GQA).
5. **Closed-book rebuild of `LoRALinear`** (working rule for every stage).

## 20. Key takeaways

- **ΔW = B·A**: a big change stored as two thin matrices. A reads and squeezes to r numbers, B writes back out.
- **Shapes:** A = r × in, B = out × r. Params per layer = r × (in + out).
- **PyTorch weights are (out, in).** Read shapes backwards.
- **Tied weights:** Qwen 0.5B's `lm_head` *is* `embed_tokens`, which explains why `parameters()` gives 494M, not 630M.
- **GQA:** 14 query heads share 2 key/value heads, so k/v are 896 → 128 (a 7× smaller KV cache).
- **Init A random, B = 0:** starts as exact Qwen and can still learn. Both 0 = stuck forever.
- **scale = alpha / r** cancels r; the update size depends on **alpha** (≈ a learning-rate multiplier).
- r = 8 on q/k/v/o = **1,081,344 trainable params = 0.22%** of the model.
- **`nn.Parameter(x) * 0.01` is a silent bug:** maths on a Parameter returns a plain tensor, which isn't registered, so it never trains. Do the maths *inside* `nn.Parameter(...)`.
- **Create new tensors on the base layer's device and dtype**, or the first forward pass fails.
- **Test a wrapper on one layer first:** registered params, shapes, exact identity (`torch.equal`), grad A = 0 and grad B ≠ 0 at step 0.
- **Freeze first, then wrap**, or the LoRA matrices get frozen too.
- **LoRA on a model = 96 small adapters**, one per chosen linear layer, swapped in by name. Not one wrapper around the whole model.
- **LoRA learning rate ≈ 2e-4** (vs 1e-5 full fine-tune). If the loss doesn't move, check whether B is still exactly 0.
- **The first training loss equals the base model's exactly** (identity check, seen again in the training log), and LoRA has **no first-step jolt** (pass 1 batch 2: 0.09 vs 0.73 for full fine-tuning).
- **LoRA is slower per step but enough:** 15 passes vs 10 to memorise 8 rows, with 0.22% of the weights.
- **Memory follows what needs gradients, not the total count:** peak 10.42 → 5.50 GB. What's left is weights + activations, and activations (incl. ~119 MB of logits per 196-token example) don't shrink with LoRA.
- **Logits shape = (batch, positions, vocab):** one next-token prediction at every position from a single forward pass.

## References

- Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*
- Aghajanyan et al. (2020), *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning*
- Dettmers et al. (2023), *QLoRA*: wrapping all linear layers works best
- rsLoRA: scale = alpha / √r (for later)
- Qwen2.5-0.5B-Instruct `config.json` (read with `AutoConfig.from_pretrained`)
