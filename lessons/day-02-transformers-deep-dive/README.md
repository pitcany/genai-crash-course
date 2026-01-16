# Day 2 – Transformers (Deep Dive)

> **Notion Source:** [Day 2 – Transformers (Deep Dive)](https://www.notion.so/8cfe04b37f6b435198ad39e6a2b59dd2)

## 🎯 Learning Objectives

By the end of today, you will:
- Understand self-attention and why it's the core of transformers
- Implement multi-head attention from scratch
- Explain positional encodings and their alternatives
- Understand residual connections, LayerNorm, and feedforward blocks
- Build a working transformer decoder in PyTorch

---

## 🧠 Core Concepts

### The Transformer Architecture

**Why transformers replaced RNNs:**
- **Parallelization:** Process entire sequences simultaneously (RNNs are sequential)
- **Long-range dependencies:** Attention connects distant tokens directly (RNNs have vanishing gradients)
- **Scalability:** Transformers scale to billions of parameters efficiently

**Core components:**
1. **Self-attention:** Learn which tokens attend to which
2. **Multi-head attention:** Multiple attention patterns in parallel
3. **Positional encoding:** Inject sequence order information
4. **Feedforward networks:** Token-wise transformations
5. **Residual connections:** Enable deep networks
6. **LayerNorm:** Stabilize training

---

### Self-Attention: The Core Mechanism

**Intuition:** For each token, compute a weighted sum of all tokens in the sequence. Weights are learned based on relevance.

**Mathematical Definition:**

Given input sequence $\mathbf{X} \in \mathbb{R}^{n \times d}$ (n tokens, d-dimensional embeddings):

$$
\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right) \mathbf{V}
$$

Where:
- $\mathbf{Q} = \mathbf{X}\mathbf{W}^Q$ are **queries**
- $\mathbf{K} = \mathbf{X}\mathbf{W}^K$ are **keys**
- $\mathbf{V} = \mathbf{X}\mathbf{W}^V$ are **values**
- $d_k$ is the key/query dimension
- The scaling factor $\sqrt{d_k}$ prevents gradients from vanishing

**Step-by-step:**
1. **Project** input $\mathbf{X}$ into queries, keys, values
2. **Compute** attention scores: $\mathbf{Q}\mathbf{K}^T$ (how much each token should attend to others)
3. **Scale** by $\sqrt{d_k}$ to control variance
4. **Softmax** to get probabilities (each row sums to 1)
5. **Weighted sum** of values using attention probabilities

**Intuition:**
- **Query:** "What am I looking for?"
- **Key:** "What do I contain?"
- **Value:** "What do I communicate?"
- If query $i$ matches key $j$, then token $i$ attends strongly to token $j$'s value

> 💡 **Why This Works**
>
> Self-attention lets the model dynamically route information. In "The cat sat on the mat," the model learns that "cat" should attend to "sat" (subject-verb agreement). This is learned, not hard-coded.

---

### Multi-Head Attention

**Problem:** Single attention focuses on one type of relationship. We want multiple.

**Solution:** Run $h$ attention heads in parallel, each with different learned projections.

$$
\text{MultiHead}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) \mathbf{W}^O
$$

Where each head is:

$$
\text{head}_i = \text{Attention}(\mathbf{X}\mathbf{W}^Q_i, \mathbf{X}\mathbf{W}^K_i, \mathbf{X}\mathbf{W}^V_i)
$$

**Intuition:** Different heads learn different patterns:
- Head 1 might focus on syntactic structure
- Head 2 might focus on semantic similarity
- Head 3 might focus on positional adjacency

---

### Positional Encodings

**Problem:** Self-attention is permutation-invariant. The model doesn't know token order.

**Solution:** Add positional information to embeddings.

**Original Transformer (Vaswani et al., 2017) uses sinusoidal encodings:**

$$
\text{PE}(pos, 2i) = \sin\left(\frac{pos}{10000^{2i/d}}\right)
$$

$$
\text{PE}(pos, 2i+1) = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

**Modern alternatives:**
- **Learned positional embeddings:** Treat positions as a lookup table (used in GPT)
- **Rotary Position Embedding (RoPE):** Rotate queries and keys in complex space (used in LLaMA)
- **ALiBi:** Add position-dependent bias to attention scores (used in BLOOM)

> 🏗 **System Design Consideration**
>
> Sinusoidal encodings generalize to longer sequences than seen in training. Learned embeddings do not. If you need to handle variable-length inputs longer than training context, use RoPE or ALiBi.

---

### Residual Connections & LayerNorm

**Residual (Skip) Connections:**

$$
\mathbf{X}_{out} = \mathbf{X}_{in} + \text{Sublayer}(\mathbf{X}_{in})
$$

**LayerNorm:**

$$
\text{LayerNorm}(\mathbf{x}) = \gamma \odot \frac{\mathbf{x} - \mu}{\sigma + \epsilon} + \beta
$$

**Pre-norm vs. Post-norm:**
- **Post-norm (original):** $\mathbf{X} + \text{LN}(\text{Sublayer}(\mathbf{X}))$
- **Pre-norm (modern):** $\mathbf{X} + \text{Sublayer}(\text{LN}(\mathbf{X}))$
- Pre-norm is more stable and used in GPT-3, LLaMA

---

### Feedforward Networks

After attention, each token passes through a position-wise feedforward network:

$$
\text{FFN}(\mathbf{x}) = \text{GeLU}(\mathbf{x} \mathbf{W}_1 + \mathbf{b}_1) \mathbf{W}_2 + \mathbf{b}_2
$$

Where typically $d_{ff} = 4d$ (expand then compress).

---

## 🧑‍💻 Hands-On Labs

This lesson includes practical coding exercises. See:
- [`lab_tiny_transformer.py`](./lab_tiny_transformer.py) - Implement a tiny transformer from scratch
- [`lab_attention_visualization.py`](./lab_attention_visualization.py) - Visualize attention patterns
- [exercises.md](./exercises.md) for additional practice problems

**Lab Overview:**

### Lab: Implement a Tiny Transformer

**Objective:** Build a decoder-only transformer from scratch in PyTorch.

**What This Demonstrates:**
- Complete transformer implementation with all components
- Causal masking for autoregressive generation
- Multi-head attention from scratch
- Pre-norm architecture (modern standard)

**Failure Modes:**
- **Vanishing attention:** If $d_k$ is large, softmax saturates. Use scaling $\sqrt{d_k}$.
- **Memory explosion:** Attention is $O(n^2)$ in sequence length. Long sequences are expensive.
- **Unstable training:** Without proper initialization and normalization, gradients explode.

**Production Considerations:**
- Use **Flash Attention** (Dao et al., 2022) for efficient attention computation
- Implement **gradient checkpointing** to trade compute for memory
- Use **KV caching** during generation to avoid recomputing past keys/values

---

## ⚠️ Failure Modes

**1. Quadratic Complexity**
- Attention is $O(n^2)$ in memory and compute
- Long sequences (>8K tokens) are expensive
- Solutions: Sparse attention, linear attention, chunking

**2. Positional Encoding Limits**
- Learned embeddings don't extrapolate beyond training length
- Solutions: Relative positions (RoPE, ALiBi)

**3. Attention Dilution**
- In very long contexts, attention weights become uniform
- Solutions: Sliding window attention, hierarchical attention

**4. Training Instability**
- Deep transformers can have exploding/vanishing gradients
- Solutions: Pre-norm, gradient clipping, careful initialization

---

## 🏗 System Design Notes

**Choosing Model Size:**

| Use Case | Params | Layers | Heads | d_model |
|----------|--------|--------|-------|---------|
| Toy/Prototype | ~1M | 2-4 | 2-4 | 64-128 |
| Small Production | ~100M | 6-12 | 8-12 | 512-768 |
| Medium Production | ~1B | 12-24 | 12-16 | 1024-2048 |
| Large Research | ~10B+ | 24-96 | 32-128 | 4096-12288 |

**Inference Optimizations:**
- **KV Cache:** Store past keys/values to avoid recomputation (critical for generation)
- **Flash Attention:** Kernel fusion for 2-4x speedup
- **Quantization:** INT8 or INT4 weights for smaller memory footprint
- **Speculative Decoding:** Use small model to draft, large model to verify

**Memory Estimation:**

For a transformer with $L$ layers, $h$ heads, $d$ dimensions, and batch size $b$, sequence length $n$:
- **Parameters:** $\approx 12Ld^2$ (attention + FFN)
- **Activations:** $\approx bnd \cdot L$ (per layer)
- **KV Cache:** $\approx 2bndL$ (keys + values)

---

## 📚 Additional Resources

### Papers
- Vaswani et al. (2017): "Attention Is All You Need" (original transformer)
- Dao et al. (2022): "Flash Attention: Fast and Memory-Efficient Exact Attention"
- Su et al. (2021): "RoFormer: Enhanced Transformer with Rotary Position Embedding"
- Press et al. (2021): "Train Short, Test Long: Attention with Linear Biases" (ALiBi)

### Questions to Explore
- How do different positional encodings affect extrapolation?
- What do attention heads learn? Can we interpret them?
- How does attention compare to convolution and recurrence?

### Course Resources
- [Course Overview](../../README.md)
- [Notion Page](https://www.notion.so/8cfe04b37f6b435198ad39e6a2b59dd2)
- [Exercises](./exercises.md)

---

## ⏭️ Next Steps

1. Read through the core concepts above
2. Complete the hands-on labs ([lab_tiny_transformer.py](./lab_tiny_transformer.py), [lab_attention_visualization.py](./lab_attention_visualization.py))
3. Try the exercises in [exercises.md](./exercises.md)
4. Experiment with different architectural choices

---

**Tomorrow:** Tokenization, embeddings, and vector search—the foundation of semantic retrieval.

---

**Source:** Notion lesson - Day 2 – Transformers (Deep Dive)
