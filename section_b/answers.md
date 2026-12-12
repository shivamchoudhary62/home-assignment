# Section B: answers

Model: hidden size 2048, 16 layers, 32 query heads, 8 key/value heads, head size 64, MLP size 8,192, r = 32,
alpha = 32. LoRA is applied to the q, k, v, o, gate, up and down projections (no biases).

## Q1. Trainable LoRA parameters per layer and in total

LoRA replaces the update of a weight W (d_out × d_in) with B·A, where A is r × d_in and B is d_out × r.
The number of trainable parameters for one projection is therefore

    r · d_in + d_out · r = r · (d_in + d_out)

Projection sizes:

* Query output = 32 heads × 64 = 2048.
* Key and value outputs = 8 KV heads × 64 = **512**. The model uses grouped-query attention, so k and v are smaller.
* The attention output o maps 2048 to 2048.
* The MLP: gate and up map 2048 to 8192, and down maps 8192 to 2048.

| Projection | d_in | d_out | r · (d_in + d_out) |
|---|---|---|---|
| q_proj | 2048 | 2048 | 32 × 4096 = 131,072 |
| k_proj | 2048 | 512 | 32 × 2560 = 81,920 |
| v_proj | 2048 | 512 | 32 × 2560 = 81,920 |
| o_proj | 2048 | 2048 | 32 × 4096 = 131,072 |
| gate_proj | 2048 | 8192 | 32 × 10240 = 327,680 |
| up_proj | 2048 | 8192 | 32 × 10240 = 327,680 |
| down_proj | 8192 | 2048 | 32 × 10240 = 327,680 |
| **Per layer** | | | **1,409,024** |

Per layer: 2 × 131,072 + 2 × 81,920 + 3 × 327,680 = 262,144 + 163,840 + 983,040 = **1,409,024**.

Total over 16 layers: 16 × 1,409,024 = **22,544,384** trainable parameters (about 22.5 M).

## Q2. Scaling factors

The adapter output is multiplied by a scaling factor: h = W·x + s · B·A·x.

* Standard LoRA: s = alpha / r = 32 / 32 = **1.0**
* rsLoRA: s = alpha / √r = 32 / √32 = √32 ≈ **5.657**

rsLoRA divides by √r instead of r. With alpha / r, the update shrinks as r grows, so a high rank learns slowly.
The √r version keeps the size of the update stable across ranks. Here, at r = 32, rsLoRA scales the update
about 5.66 times more than standard LoRA.

## Q3. Why divide attention scores by √d_k, and the standard deviation of q·k

The score is q·k = Σ_{i=1..d_k} q_i k_i.

1. If q_i and k_i are independent with mean 0 and variance 1, each product q_i k_i has mean 0 and variance
   E[q_i²] E[k_i²] = 1 · 1 = 1.
2. The d_k terms are independent, so their variances add: Var(q·k) = d_k.
3. Head size d_k = 64, so Var(q·k) = 64 and the standard deviation is √64 = **8**.

A simulation of 20,000 random draws gives a standard deviation of 7.998.

**Why scale:** with a standard deviation of 8, scores often differ by 10–20. Softmax then puts almost all its
weight on one key. Its gradients become close to 0 (saturation), so training becomes slow and unstable.
Dividing by √d_k = 8 brings the scores back to variance 1 for any head size, so the softmax stays in a range
where it can still spread attention and pass gradients.

## Q4. Why B starts at zero, and what merge_and_unload() does

**B = 0 at the start.**

* A is initialised randomly (Kaiming-uniform in PEFT) and B with zeros, so the update B·A = 0 at step 0.
  The adapted model therefore starts as exactly the pretrained model. Fine-tuning starts from the model's
  existing skill, not from a randomly disturbed copy.
* Only one of the two matrices may be zero. The gradient for B is (∂L/∂h)·(A·x)ᵀ, which is non-zero
  because A is random, so B starts learning on the first step. A then learns once B becomes non-zero.
* If both were zero, both gradients would be zero and nothing would learn. If both were random, the model
  would start with a random change to its weights.

**merge_and_unload()**

1. For every adapted layer, it folds the adapter into the base weight: W' = W + (alpha / r) · B · A.
2. It removes the LoRA modules and wrappers and returns a plain transformers model.

The merged model has the same architecture and speed as the original, with no extra matrix multiplications
when it runs, and can be saved or served like any normal model.

Trade-offs:

* The adapter can no longer be switched off or swapped. Keep a copy of the adapter if you need that.
* With a quantised (4-bit) base, the weights must be dequantised before merging.

In `predict.py`, the adapter is merged after loading so that inference is as fast as with the base model.
