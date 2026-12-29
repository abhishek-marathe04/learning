# Number Formats in Deep Learning: fp32, fp16, bf16, int8 and NF4

> How a model's numbers are stored, why there are so many formats, and what each one breaks. Every example is a real number computed with PyTorch, and the last sections use measured results from the text-to-SQL project (Qwen2.5-0.5B and 1.5B on a Kaggle T4).

**Mental model in one line:** exponent bits buy **range**, mantissa bits buy **precision**. fp16 is short on range, bf16 is short on precision, fp32 has plenty of both but costs twice the memory. Quantized formats (int8, NF4) aren't floats at all: they store an index plus a shared scale.

---

## Table of Contents

1. [Why Number Formats Matter](#1-why-number-formats-matter)
2. [How a Float Is Stored](#2-how-a-float-is-stored)
3. [The Three Main Float Formats](#3-the-three-main-float-formats)
4. [Precision Is Relative: the Gap Between Numbers](#4-precision-is-relative-the-gap-between-numbers)
5. [The Same Number in Each Format](#5-the-same-number-in-each-format)
6. [The Four Ways a Format Fails](#6-the-four-ways-a-format-fails)
7. [bf16 Is Literally Half of fp32](#7-bf16-is-literally-half-of-fp32)
8. [Mixed Precision and Loss Scaling](#8-mixed-precision-and-loss-scaling)
9. [Other Float Formats: tf32 and fp8](#9-other-float-formats-tf32-and-fp8)
10. [Quantized Formats: Index + Scale](#10-quantized-formats-index--scale)
11. [NF4: the QLoRA Format](#11-nf4-the-qlora-format)
12. [Double Quantization](#12-double-quantization)
13. [Storage Format vs Compute Format](#13-storage-format-vs-compute-format)
14. [Hardware Support](#14-hardware-support)
15. [Where Each Format Lives in a QLoRA Run](#15-where-each-format-lives-in-a-qlora-run)
16. [Measured in the Text-to-SQL Project](#16-measured-in-the-text-to-sql-project)
17. [Cheat Sheet](#17-cheat-sheet)
18. [Check Yourself](#18-check-yourself)

---

## 1. Why Number Formats Matter

A model is billions of numbers. How many bytes each one takes decides whether the model fits on your GPU, and how fast it runs. How *accurately* each is stored decides whether training works at all.

Qwen2.5-1.5B has **1,543,714,304** numbers. Its weights alone take:

| Stored as | Bytes per number | Qwen2.5-1.5B | A 7B model |
|---|---|---|---|
| fp32 | 4 | 6.2 GB (measured: 6.17 GB) | ~28 GB |
| fp16 / bf16 | 2 | 3.1 GB | ~14 GB |
| int8 | 1 | 1.5 GB | ~7 GB |
| NF4 (4-bit) | ~0.5 | ~0.8 GB for the Linear layers (measured total with fp32 embeddings: 1.59 GB) | ~3.9 GB |

A Kaggle T4 has ~15 GB. A 7B model doesn't fit in fp16 even before training starts; in NF4 it does. That's the whole reason QLoRA exists.

Three things are at stake whenever you choose a format:

| | Question |
|---|---|
| **Memory** | Does it fit? |
| **Speed** | Does the GPU have fast hardware for this format? |
| **Correctness** | Do small updates survive? Do big values overflow? Do tiny values vanish? |

---

## 2. How a Float Is Stored

A float is scientific notation in binary.

```
Decimal:   6.02    × 10^23
Binary:  ± 1.0101… × 2^exponent
```

It has three parts:

| Part | Controls | Decimal analogy |
|---|---|---|
| **sign** (1 bit) | + or − | the minus sign |
| **exponent** | **range**: how big or small a number can get | the "23" in 10^23 |
| **mantissa** (also called fraction or significand) | **precision**: how many digits are kept | the "6.02" |

### Worked example: decoding 0.0213 in fp32

The real bits PyTorch stores for `0.0213` in fp32:

```
0 01111001 01011100111110101010110
│ └──┬───┘ └──────────┬──────────┘
sign exponent       mantissa
(+)  (8 bits)       (23 bits)
```

1. **Sign** `0` means positive.
2. **Exponent** `01111001` = 121. fp32 subtracts a fixed *bias* of 127 so it can store negative exponents too: 121 − 127 = **−6**, giving 2⁻⁶ = 0.015625.
3. **Mantissa**: there's an implicit leading `1.`, so the value is `1.01011100111110101010110` in binary ≈ **1.3632**.
4. Multiply: 1.3632 × 0.015625 = **0.0212999992**.

It's close to 0.0213 but not exact: 0.0213 has no finite binary representation, just as 1/3 has no finite decimal one.

---

## 3. The Three Main Float Formats

```
fp32  │s│ exponent (8) │           mantissa (23)              │   32 bits
fp16  │s│ exp (5)│ mantissa (10) │                                  16 bits
bf16  │s│ exponent (8) │ mant (7)│                                  16 bits
```

| Format | Bits | Exponent | Mantissa | Largest | Smallest normal | Gap just above 1.0 ("epsilon") | ≈ decimal digits |
|---|---|---|---|---|---|---|---|
| **fp32** (float32, "single") | 32 | 8 | 23 | 3.4 × 10³⁸ | 1.2 × 10⁻³⁸ | 0.00000012 | ~7 |
| **fp16** (float16, "half") | 16 | **5** | 10 | **65,504** | **0.000061** | 0.00098 | ~3 |
| **bf16** (bfloat16, "brain float") | 16 | **8** | **7** | 3.4 × 10³⁸ | 1.2 × 10⁻³⁸ | **0.0078** | ~2 |

fp16 and bf16 are the same size but split their bits in **opposite** ways:

- **fp16** keeps more precision (10 mantissa bits) but has a tiny range (5 exponent bits). Anything above 65,504 becomes `inf`.
- **bf16** keeps fp32's **entire range** (the same 8 exponent bits) but has very little precision (7 mantissa bits).

bf16 was designed at Google Brain for deep learning, on the bet that **range matters more than precision** for neural networks. It mostly does.

---

## 4. Precision Is Relative: the Gap Between Numbers

A float doesn't have a fixed number of decimal places. It has a fixed number of **significant digits**, so the gap to the next representable number grows with the size of the number:

| Value | Next number up: fp32 | fp16 | bf16 |
|---|---|---|---|
| 0.001 | +0.000000000116 | +0.00000095 | +0.0000076 |
| 0.01 | +0.00000000093 | +0.0000076 | +0.000061 |
| 1.0 | +0.00000012 | +0.00098 | +0.0078 |
| 100 | +0.0000076 | +0.0625 | +0.5 |
| 1,000 | +0.000061 | +0.5 | **+4** |
| 60,000 | +0.0039 | +32 | +256 |

Read the bf16 column: **near 1,000, bf16 cannot tell 1,001 from 1,000**, and 1,003 is stored as 1,004. Near 1.0, it can't represent anything between 1.0 and 1.0078.

This is the key to the failure modes below: whether an addition "works" depends on how big the number you're adding to is.

---

## 5. The Same Number in Each Format

Real PyTorch values:

| True value | fp32 | fp16 | bf16 |
|---|---|---|---|
| 0.0213 | 0.0212999992 | 0.0213012695 | 0.0212402344 |
| 3.14159265 | 3.1415927 | 3.140625 | 3.140625 |
| 0.1 | 0.1000000015 | 0.0999755859 | 0.1000976562 |

### Decoding 0.0213 in fp16 and bf16

```
fp16:  0 01001 0101110100
       exponent 01001 = 9, bias 15 → 9 − 15 = −6 → 2⁻⁶
       mantissa 1 + 372/1024 = 1.36328125
       value    1.36328125 × 2⁻⁶ = 0.0213012695

bf16:  0 01111001 0101110
       exponent 121, bias 127 → −6 → 2⁻⁶         (same exponent field as fp32)
       mantissa 1 + 46/128 = 1.359375
       value    1.359375 × 2⁻⁶ = 0.0212402344
```

fp16 is wrong in the 5th significant digit; bf16 already in the 3rd. For a single weight that's harmless. The danger is in what happens when you *compute* with such numbers again and again.

---

## 6. The Four Ways a Format Fails

### Failure 1: a small update is lost (precision)

| Computation | fp32 | fp16 | bf16 |
|---|---|---|---|
| 1.0 + 0.0001 | **1.0001** | 1.0 ❌ | 1.0 ❌ |
| 1.0 + 0.001 | 1.001 | 1.00098 | 1.0 ❌ |
| 0.5, then + 0.0001 a hundred times | **0.5100** | 0.5 ❌ | 0.5 ❌ |

The last row is a training run in miniature: a weight of 0.5 receiving 100 small updates. In fp16 and bf16, **every single update rounds away** and the weight never moves. With a learning rate of 2e-4, updates of this size are normal.

> **Rule:** whatever is being *trained* (weights, LoRA A and B, optimizer state) is kept in fp32.

### Failure 2: accumulation stalls (precision, compounded)

Adding 0.01 ten thousand times should give 100:

| | fp32 | fp16 | bf16 |
|---|---|---|---|
| Sum of 0.01 × 10,000 | **100.003** | **32.0** ❌ | **4.0** ❌ |

Once the running total is 4.0, the gap between bf16 numbers near 4 is 0.03, so adding 0.01 rounds back to 4.0 every time and the sum freezes. fp16 freezes at 32 for the same reason.

This is why GPUs **accumulate matrix multiplications in fp32** even when the inputs are fp16 or bf16 (a dot product is thousands of additions), and why losses, softmax and norms are computed in fp32.

### Failure 3: overflow (range)

| Computation | fp32 | fp16 | bf16 |
|---|---|---|---|
| 300 × 300 | 90,000 | **inf** ❌ | 90,112 (imprecise, but alive) |
| 70,000 | 70,000 | **inf** ❌ | 70,144 |

Activations and attention scores inside a transformer can exceed 65,504. In fp16 they become `inf`, and `inf − inf` or `0 × inf` gives `nan`, which then spreads through every later computation. A single overflow ruins the whole step.

> **Symptom:** training loss suddenly becomes `nan`. With fp16 compute, always check `torch.isfinite(loss)`.

### Failure 4: underflow (range)

| Computation | fp32 | fp16 | bf16 |
|---|---|---|---|
| 0.0001² | 0.00000001 | **0.0** ❌ | 0.00000001 |
| a gradient of 1e-8 | 1e-8 | **0.0** ❌ | 1e-8 |

The Adam optimizer keeps a running average of **gradient²** for every parameter. A gradient of 0.0001 squares to 1e-8, which is below fp16's smallest number (~6e-8), so it becomes 0. Adam then divides by √0 + ε ≈ ε, and the update explodes.

### Summary

| Failure | fp32 | fp16 | bf16 |
|---|---|---|---|
| 1. Small update lost | ✅ safe | ❌ | ❌ worse |
| 2. Accumulation stalls | ✅ safe | ❌ | ❌ worse |
| 3. Overflow | ✅ safe | ❌ **above 65,504** | ✅ safe |
| 4. Underflow | ✅ safe | ❌ **below ~6e-8** | ✅ safe |

**fp16 fails on range. bf16 fails on precision. fp32 fails on neither but costs 2× the memory.**

---

## 7. bf16 Is Literally Half of fp32

The real bit patterns for 0.0213:

```
fp32:  0 01111001 01011100111110101010110
bf16:  0 01111001 0101110                   ← the first 16 bits of fp32
fp16:  0 01001    0101110100                ← different exponent size: must be recomputed
```

bf16 is fp32 with the last 16 bits cut off (with rounding). Consequences:

| Conversion | What happens |
|---|---|
| fp32 → bf16 | Trivial and cheap. Range never breaks; only precision is lost. |
| **bf16 → fp32** | **Exact.** Pad with zeros. No information is added, and none is lost. |
| fp32 → fp16 | Can overflow (>65,504 becomes `inf`) or underflow (tiny values become 0). |

### Why this matters in practice

Most modern open models are **published in bf16**. Both Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct have `torch_dtype: bfloat16` in their configs.

So loading Qwen "in fp32" gives **exactly the same weights**, padded with zeros. What fp32 changes is the **computation**: every intermediate result inside the network keeps ~7 digits instead of ~2–3.

That difference is visible. In the text-to-SQL project, the same 0.5B model in bf16 and in fp32 gave **different answers on 12 of 200 dev questions** (50.0% vs 51.0% exact match). The weights were identical; only the rounding during computation differed. Over 24 layers, it occasionally flipped which token was most likely.

---

## 8. Mixed Precision and Loss Scaling

"Mixed precision" means each part of the computation uses the format that suits it:

| Part | Format | Why |
|---|---|---|
| Master copy of the weights being trained | fp32 | small updates must survive (failure 1) |
| Matrix multiplications | fp16 or bf16 | speed and memory |
| Accumulation inside the multiplications | fp32 | sums must not stall (failure 2) |
| Loss, softmax, normalization layers | fp32 | sensitive to rounding |
| Optimizer state (Adam's averages) | fp32 | gradient² must not underflow (failure 4) |

### Loss scaling: how fp16 training survives underflow

With fp16 compute, small gradients underflow to 0. The fix is to **multiply the loss by a big number before the backward pass**, so every gradient is scaled up too, then divide them back down in fp32 before the optimizer step.

A real example:

```
gradient 1e-8 stored in fp16                       → 0.0           (lost)
loss × 65,536 → gradient 1e-8 × 65,536 in fp16     → 0.000655      (representable)
convert to fp32, then ÷ 65,536                     → 0.0000000099  (recovered)
```

PyTorch's `torch.cuda.amp.GradScaler` does this automatically, and lowers the scale whenever it sees an overflow.

**bf16 doesn't need loss scaling**, because it has fp32's range. That's the main reason bf16 has become the default on GPUs that support it.

---

## 9. Other Float Formats: tf32 and fp8

| Format | Layout (exponent / mantissa) | What it is |
|---|---|---|
| **tf32** | 8 / 10 (19 bits used) | Not a storage format. A *mode* on Ampere and newer GPUs (A100, H100, RTX 30xx+) where fp32 matrix multiplications run internally with a 10-bit mantissa. You store fp32 and get roughly fp16 speed. Enable with `torch.backends.cuda.matmul.allow_tf32 = True`. |
| **fp8 E4M3** | 4 / 3 | Max 448. More precision, less range: used for weights and activations. |
| **fp8 E5M2** | 5 / 2 | Max 57,344. More range, less precision: used for gradients. |

fp8 is supported on the newest GPUs (H100 and later) and is used to train very large models. It's the same range-vs-precision trade-off as fp16 vs bf16, pushed to the extreme with only 8 bits.

---

## 10. Quantized Formats: Index + Scale

Quantized formats aren't floats. Each weight stores a **small integer index**, and a group of weights shares **one scale** stored in higher precision:

```
real value ≈ level[index] × scale
```

The weights are split into **blocks** (for example 64 weights), and each block gets its own scale: its largest absolute value, called the **absmax**.

### int8 example (256 evenly spaced levels)

Block: `[0.020, −0.050, 0.010, 0.080]`, absmax = 0.080. The levels are −127 … +127, so scale = 0.080 / 127 = 0.00063.

| | w1 | w2 | w3 | w4 |
|---|---|---|---|---|
| original | 0.020 | −0.050 | 0.010 | 0.080 |
| ÷ scale → round | 32 | −79 | 16 | 127 |
| rebuilt (× 0.00063) | 0.02016 | −0.04976 | 0.01008 | 0.080 |

With 256 levels, the error is under 1%.

### Is it reversible?

Only approximately. You can rebuild a value close to the original, but the precision inside each step is gone for good. The errors are small, random in sign, and largely average out across the thousands of products in a matrix multiplication. That's why quantized models work surprisingly well.

### int4: 16 evenly spaced levels

With 4 bits there are only 16 levels. Spaced evenly between −1 and +1, they waste precision: neural-network weights are **bell-shaped** (most near 0, few large), so the outer levels are rarely used while the crowded middle gets too few. NF4 fixes exactly that.

---

## 11. NF4: the QLoRA Format

**NF4 (NormalFloat 4)** keeps 16 levels but places them at the **quantiles of a normal distribution**: densely near 0, where most weights are, and sparsely near ±1.

### The 16 NF4 levels (exact values from bitsandbytes)

| Index | Level | | Index | Level |
|---|---|---|---|---|
| 0 | −1.0000 | | 8 | +0.0796 |
| 1 | −0.6962 | | 9 | +0.1609 |
| 2 | −0.5251 | | 10 | +0.2461 |
| 3 | −0.3949 | | 11 | +0.3379 |
| 4 | −0.2844 | | 12 | +0.4407 |
| 5 | −0.1848 | | 13 | +0.5626 |
| 6 | −0.0911 | | 14 | +0.7230 |
| 7 | **0.0000** | | 15 | +1.0000 |

Things to notice:

- **The gaps grow outward**: 0.08 between neighbouring levels near zero, 0.30 between the last two (0.72 → 1.0). Precision is spent where the weights are.
- **It's asymmetric**: 7 negative levels, 1 zero, 8 positive levels. 16 is even, and the designers wanted an **exact zero**, so one side gets an extra level.
- **±1.0 are both levels**, so the weight that *is* the block's absmax is always stored exactly.

### How a block is quantized (blocks of 64 in practice)

1. Find the block's absmax. Store it as the block's **scale**.
2. Divide every weight by it, so all values fall in [−1, +1].
3. Replace each value with the **index of the nearest NF4 level** (4 bits).
4. To use the weights: **level[index] × scale**.

### Worked example (a block of 4 instead of 64)

Block `[0.020, −0.050, 0.010, 0.080]`, absmax 0.080:

| | w1 | w2 | w3 | w4 |
|---|---|---|---|---|
| original | 0.020 | −0.050 | 0.010 | 0.080 |
| ÷ 0.080 | 0.25 | −0.625 | 0.125 | 1.0 |
| nearest NF4 level | 0.2461 | −0.6962 | 0.1609 | 1.0 |
| **stored index** | **10** | **1** | **9** | **15** |
| rebuilt (level × 0.080) | 0.0197 | −0.0557 | 0.0129 | 0.0800 |
| error | 1.5% | 11% | 29% | 0% |

Compare with int8 above (errors under 1%). That's the price of 4 bits.

### The outlier problem: one big weight ruins its block

Same block, but the last weight is **0.800** instead of 0.080:

| | w1 | w2 | w3 | w4 |
|---|---|---|---|---|
| original | 0.020 | −0.050 | 0.010 | **0.800** |
| ÷ 0.800 | 0.025 | −0.0625 | 0.0125 | 1.0 |
| nearest NF4 level | **0** | −0.0911 | **0** | 1.0 |
| stored index | 7 | 6 | 7 | 15 |
| rebuilt | **0.0000** | −0.0728 | **0.0000** | 0.800 |

The big absmax squashes every other value towards zero, where NF4 has only a few levels (−0.091, 0, +0.080). **Two of the three small weights become exactly 0**, and the third is off by 46%.

Real LLMs do contain outlier weights. This is why blocks are **small (64)**: an outlier damages only its own 63 neighbours, not a whole row of 1,536.

### NF4 vs int4 on bell-shaped weights (simulation)

2.4 million random normal weights (std 0.03, the size of a 1536 × 1536 matrix), quantized in blocks of 64:

| | Mean error (relative to a typical weight) | Weights rounded to exactly 0 |
|---|---|---|
| int4, 15 evenly spaced levels | 11.5% | 14.8% |
| **NF4** | **9.1%** | **8.8%** |

How often each level gets used tells the story:

```
int4: [ 28k  33k  65k 115k 183k 259k 323k 349k 321k 260k 183k 115k  65k  33k  28k]
NF4:  [ 44k 103k 138k 167k 191k 208k 219k 209k 192k 184k 173k 157k 137k 113k  85k  41k]
```

int4 piles most weights into its middle levels and barely uses its outer ones. NF4 spreads the weights much more evenly across its 16 levels, which is exactly what "placing levels at the quantiles" means: each level covers roughly the same share of weights. More levels in real use means less information lost.

### Measured on a real matrix (Qwen2.5-1.5B, layer 0 `q_proj`, 1536 × 1536)

| Measurement | Value |
|---|---|
| Stored as | `uint8`, shape (1,179,648, 1) = 1536 × 1536 / 2 bytes (two 4-bit indices per byte) |
| Mean \|weight\| | 0.0331 |
| Mean \|error\| after NF4 | 0.0032 (**9.6%** of a typical weight) |
| Weights that became exactly 0 | **10.0%** (0% in the original) |
| Error in the 10% of blocks with the smallest absmax | 9.2% |
| Error in the 10% of blocks with the largest absmax | 10.4% |

The real matrix behaves almost exactly like the simulation. The outlier effect is real but mild here, because blocks of 64 contain it.

---

## 12. Double Quantization

Every block of 64 weights needs its own scale. Stored in fp32, that's:

```
32 bits per scale ÷ 64 weights = 0.5 extra bits per weight → 4.5 bits per weight in total
```

**Double quantization** (introduced with QLoRA) quantizes the scales too: they're stored in 8 bits, in groups of 256 blocks, with one fp32 scale per group:

```
8 bits ÷ 64 weights                 = 0.125 bits per weight
32 bits ÷ (64 × 256) weights        = 0.002 bits per weight
total overhead                      ≈ 0.127 bits per weight → ~4.13 bits per weight
```

Saving 0.37 bits per weight sounds small, but on a 7B model it's about 0.3 GB.

In code (Hugging Face `transformers` + `bitsandbytes`):

```python
from transformers import BitsAndBytesConfig

BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",             # the 16 normal-quantile levels (vs "fp4")
    bnb_4bit_use_double_quant=True,        # scales stored in 8 bits too
    bnb_4bit_compute_dtype=torch.float16,  # what weights are dequantized TO for each matmul
)
```

---

## 13. Storage Format vs Compute Format

A GPU can't multiply 4-bit indices directly. So a quantized format is a **storage** format, and every forward pass does this, one layer at a time:

```
4-bit indices + scales ──dequantize──► fp16 weights (temporary) ──► x · W ──► output
                                              │
                                              └── discarded right after the multiply
```

- Only **one layer's** weights exist in fp16 at any moment, and only briefly. The full model is never in fp16 at once, which is how the memory stays small.
- The backward pass dequantizes the same way, so gradients can flow *through* the frozen layer to earlier ones. The quantized weights themselves never receive a gradient.

| Format | Storage | Compute |
|---|---|---|
| fp32 | ✅ | ✅ (slow on many GPUs) |
| fp16 / bf16 | ✅ | ✅ fast with tensor cores |
| tf32 | ❌ | ✅ (internal mode) |
| int8 / NF4 | ✅ | ❌: must be dequantized first |

---

## 14. Hardware Support

| Hardware | fp32 | fp16 | bf16 | Notes |
|---|---|---|---|---|
| **NVIDIA T4** (2018, Turing; Kaggle, Colab) | yes, ~8 TFLOPS | **fast**: tensor cores, ~65 TFLOPS | **no hardware support**: runs, but slowly | use fp16 for compute |
| A100 / H100 (Ampere, Hopper) | yes, + tf32 | fast | **fast**: the usual default | H100 adds fp8 |
| RTX 30xx / 40xx | yes, + tf32 | fast | fast | |
| Apple Silicon (MPS) | yes | yes | yes, on recent macOS | `bitsandbytes` 4-bit is **CUDA-only** |

The T4 row explains a measured result. In the project, the 0.5B model trained in **fp32** at 0.54 s/step, while the **3× larger** 1.5B in NF4, with fp16 compute, trained at **0.65 s/step**. The fp16 tensor cores are roughly 8× faster than the T4's fp32 path, which outweighed the model being 3× bigger and needing dequantization.

---

## 15. Where Each Format Lives in a QLoRA Run

Every part of a QLoRA training step, with its format:

| Component | Format | Why |
|---|---|---|
| Frozen Linear layers (q, k, v, o, gate, up, down) | **NF4** | ~85% of the weights; never updated, so 4-bit storage is fine |
| Per-block scales | 8-bit (double quantization) | memory |
| Token embeddings and the tied `lm_head` | 16-bit or fp32 | not Linear layers, so not quantized by default |
| Normalization weights (RMSNorm) | fp32 | tiny and sensitive |
| Dequantized weights during a matmul | **fp16** (T4) or bf16 (newer GPUs) | the compute dtype |
| Matmul accumulation | fp32 (inside the GPU) | sums must not stall |
| **LoRA A and B** | **fp32** | they are trained: updates must survive |
| Gradients of A and B | fp32 | |
| **AdamW state** (two averages per trainable number) | **fp32** | gradient² must not underflow |
| Activations, residual stream | fp32 here, or fp16/bf16 | **not quantized**: they grow with model size and batch |

Memory measured for Qwen2.5-1.5B QLoRA on a T4 (batch 4, sequence up to 256, r = 8):

| | Memory |
|---|---|
| Model as loaded (NF4 Linear layers + fp32 embeddings and norms) | ~1.6 GB |
| LoRA A and B: 2,179,072 numbers × 4 bytes | ~9 MB |
| AdamW state: 2 × 2,179,072 × 4 bytes | ~17 MB |
| Peak during training | **~6.2 GB**, mostly activations and the 151,936-way logits |

Quantization shrinks the **weights**, not the **activations**. A bigger model has bigger activations, so peak memory grows even though the weights shrink.

---

## 16. Measured in the Text-to-SQL Project

Real results from fine-tuning Qwen2.5 for text-to-SQL on 200 dev questions (exact match, ±6 points of noise at 200 rows):

| Model and format | Dev loss | Exact match | Answers wrapped in ```` ``` ```` fences | Exact match with fences stripped |
|---|---|---|---|---|
| 0.5B base, bf16 compute | — | 50.0% | — | — |
| 0.5B base, fp32 | 0.1957 | 51.0% | 1/200 | 51.0% |
| 1.5B base, fp32 | 0.2051 | 49.5% | 51/200 | 64.0% |
| **1.5B base, NF4** (fp16 compute) | **0.2698** | **0.0%** | **200/200** | 60.5% |
| 1.5B NF4 + LoRA (QLoRA), trained | 0.0491 | **79.5%** | 0/200 | 79.5% |

Lessons that only show up in measurements:

1. **bf16 vs fp32 compute changed 12 of 200 answers** with identical weights (section 7).
2. **NF4 cost the base model ~3.5 points** (64.0% → 60.5% with fences stripped), within noise. Dev loss rose from 0.205 to 0.270.
3. **NF4 also changed behaviour**: the 4-bit model wrapped *every* answer in a markdown fence, against the prompt's instructions. A strict scorer reported 0%. Quantization error doesn't only lower accuracy; it can shift style and instruction-following.
4. **Training on top of the 4-bit base fixed both**: QLoRA learned the output format (0 fences) and reached the best score of the project. This is the QLoRA paper's central claim, that LoRA compensates for quantization error, observed directly.
5. **Speed depends on the hardware's fast path**: fp16 tensor cores made a 3× larger model train only 1.2× slower (section 14).

---

## 17. Cheat Sheet

```
              range      precision   memory   main risk
fp32          huge       ~7 digits   4 B      none (just big and slow)
bf16          huge       ~2 digits   2 B      small updates and sums lost
fp16          ±65,504    ~3 digits   2 B      overflow (inf/nan), underflow (→ 0)
int8          per block  256 levels  1 B      needs dequantization
NF4           per block  16 levels   ~0.5 B   outliers, ~10% error per weight
```

**Rules of thumb**

1. **Store frozen weights as small as quality allows**: fp16/bf16 for inference, NF4 for QLoRA.
2. **Compute in the fastest 16-bit format your GPU supports**: bf16 on Ampere and newer, fp16 on the T4.
3. **Keep everything that's updated in fp32**: trained weights, LoRA A and B, optimizer state.
4. **Keep sensitive operations in fp32**: loss, softmax, norms, accumulation.
5. **With fp16, watch for `nan`** and use loss scaling. bf16 doesn't need it.
6. **Loading a bf16 checkpoint in fp32 adds no information**, but it does change the computation.
7. **After quantizing, measure the base model**, and read some of its answers, not just its score.

---

## 18. Check Yourself

<details>
<summary>1. Why is bf16 preferred over fp16 for training, even though fp16 is more precise?</summary>

bf16 has fp32's range (8 exponent bits), so gradients don't underflow and activations don't overflow, and no loss scaling is needed. fp16's extra precision matters less than its range problems, and in mixed precision the precision-critical parts stay in fp32 anyway.
</details>

<details>
<summary>2. A weight of 0.5 receives an update of +0.0001. What happens in fp32, fp16 and bf16?</summary>

fp32: 0.5001. fp16: the gap near 0.5 is ~0.0005, so it rounds back to 0.5. bf16: the gap is ~0.004, so it rounds back to 0.5. The update is lost in both 16-bit formats.
</details>

<details>
<summary>3. Why does loading a bf16 model in fp32 not make it "more accurate", yet still change its answers?</summary>

bf16 → fp32 is exact padding with zeros, so the weights are identical. But every computation then keeps ~7 digits instead of ~2–3, so intermediate results round differently, which sometimes changes which token wins.
</details>

<details>
<summary>4. In an NF4 block with absmax 0.08, one weight changes to 0.8. What happens to the others?</summary>

The scale becomes 0.8. The other weights, divided by 0.8, land very close to 0, where NF4 has only a few levels (−0.091, 0, +0.080). Most of them round to exactly 0. Small blocks (64) keep that damage local.
</details>

<details>
<summary>5. Why does NF4 have 7 negative levels and 8 positive ones?</summary>

16 levels are an even count, and the format includes an exact 0, so one side has to get the extra level.
</details>

<details>
<summary>6. QLoRA stores the base in 4 bits. Why doesn't peak training memory drop by 4× too?</summary>

Only the frozen weights are quantized. Activations, logits, the residual stream, LoRA weights and optimizer state are not, and the activations, which dominate the peak, grow with model size.
</details>

<details>
<summary>7. Why are A and B kept in fp32 when they're tiny?</summary>

They're what gets updated. In 16 bits, small updates round away and Adam's gradient² can underflow. Because they're tiny (~2M numbers), fp32 costs only ~9 MB, so it's nearly free safety.
</details>

---

## Related Notes

- [Fine-tuning, LoRA and QLoRA guide](../specializations/finetuning_lora_qlora_guide.md): section 9 covers quantization at a higher level
- [Transformer internals](./transformer-internals.md): where the Linear layers that get quantized sit
- Project: `projects/text-to-sql-learning/` (Stage 9, Step 4 is the QLoRA run these measurements come from)
