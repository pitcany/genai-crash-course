# Day 1 – What GenAI Actually Is

> **Notion Source:** [Day 1 – What GenAI Actually Is](https://www.notion.so/a67cedf202144b62b35b4bbfec5809a2)

## 🎯 Learning Objectives

By the end of today, you will:
- Understand what makes foundation models fundamentally different from traditional ML
- Grasp the empirical scaling laws that drive modern LLM development
- Explain emergence and why it matters for system design
- Distinguish between capabilities and alignment
- Inspect token-level behavior and logit distributions programmatically

---

## 🧠 Core Concepts

### Foundation Models: A Paradigm Shift

**Traditional ML:** Task-specific models trained on curated datasets for narrow objectives.

**Foundation Models:** Models pretrained on massive, broad data that can be adapted to many downstream tasks without retraining from scratch.

> **💡 Key Insight**
>
> Foundation models learn **representations** that transfer across tasks. This is not feature engineering—it's learned compression of the data distribution. The model discovers latent structure that generalizes.

---

### Representation Learning

Foundation models learn to map inputs (text, images, etc.) into high-dimensional vector spaces where semantic similarity corresponds to geometric proximity.

**Why this matters:**
- Transfer learning becomes feasible
- Few-shot learning emerges naturally
- Retrieval and search become semantic, not syntactic

**Mathematical Framing:**

$$
\text{Encoder: } f_\theta: \mathcal{X} \to \mathbb{R}^d
$$

Where:
- $\mathcal{X}$ is the input space (e.g., text tokens)
- $\theta$ are the model parameters
- $d$ is the embedding dimension (typically 768 to 12,288 for modern LLMs)
- $f_\theta$ is learned via pretraining

The representation $\mathbf{h} = f_\theta(x)$ encodes semantic information. Similar inputs map to nearby points in $\mathbb{R}^d$.

---

### Scaling Laws

**Empirical observation:** Model performance scales predictably with compute, data, and parameters.

**Kaplan et al. (2020) and Hoffmann et al. (2022) scaling laws:**

$$
L(N, D) \approx \left(\frac{N_c}{N}\right)^{\alpha_N} + \left(\frac{D_c}{D}\right)^{\alpha_D} + L_\infty
$$

Where:
- $L$ is the loss (e.g., cross-entropy)
- $N$ is the number of model parameters
- $D$ is the dataset size (number of tokens)
- $N_c, D_c$ are scaling constants
- $\alpha_N, \alpha_D$ are power-law exponents (empirically ~0.076 and ~0.095)
- $L_\infty$ is the irreducible loss (Bayes error)

**Intuition:** Doubling compute yields a predictable reduction in loss. This is why companies invest billions in larger models.

**Chinchilla Result (Hoffmann et al.):** For compute-optimal training, model size $N$ and dataset size $D$ should scale equally. Many early models were "over-parameterized and under-trained."

> **🏗 System Design Implication**
>
> Scaling laws let you forecast performance and cost. If your application requires loss $L < L_{\text{target}}$, you can estimate required compute budget. This informs decisions about model selection vs. fine-tuning vs. prompting.

---

### Emergence

**Definition:** Capabilities that appear suddenly at scale, not present in smaller models.

**Examples:**
- Chain-of-thought reasoning
- In-context learning (few-shot)
- Instruction following
- Arithmetic ability

**Mathematical framing:** Emergence is a phase transition in the loss landscape. Below a threshold scale, the model hasn't "learned" the capability. Above it, performance jumps discontinuously.

$$
P(\text{success} \mid N) \approx \begin{cases}
\epsilon & N < N_{\text{critical}} \\
1 - \delta & N \geq N_{\text{critical}}
\end{cases}
$$

Where $\epsilon \ll 1$ (near-random performance) and $\delta \ll 1$ (near-perfect performance).

> **⚠️ Pitfall: Emergence is Unpredictable**
>
> You cannot reliably forecast **which** capabilities will emerge at **which** scale. This makes it hard to plan: a 7B model may fail at a task where a 70B model succeeds, but you can't know in advance.

---

### Capabilities vs. Alignment

**Capabilities:** What the model *can* do (reasoning, generation, translation).

**Alignment:** What the model *should* do (helpful, harmless, honest).

Pretraining maximizes likelihood on internet text. This gives capabilities but not alignment. Models learn to predict text, including toxic, false, or harmful text.

**Why this matters for systems:**
- Raw pretrained models are not production-ready
- Alignment techniques (RLHF, DPO) are required
- Even aligned models can be jailbroken or hallucinate

---

### Why LLMs Work At All

**The Core Mystery:** Why does next-token prediction on internet text produce models that can reason, follow instructions, and generalize?

**Partial Explanations:**
1. **Compression hypothesis:** To predict well, the model must learn a compressed world model. Prediction requires understanding.
2. **Task diversity:** Internet text contains examples of nearly every cognitive task (math problems, code, arguments, translations).
3. **Scale:** Enough parameters to memorize patterns + enough data to generalize beyond memorization.

**Mathematical Intuition:**

Maximizing log-likelihood under the data distribution:

$$
\theta^* = \arg\max_\theta \mathbb{E}_{x \sim p_{\text{data}}} \left[ \log p_\theta(x) \right]
$$

Where:
- $p_{\text{data}}$ is the true data distribution
- $p_\theta(x)$ is the model's predicted distribution
- $\theta$ are model parameters

For autoregressive models:

$$
\log p_\theta(x) = \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})
$$

Where:
- $x = (x_1, \ldots, x_T)$ is a sequence
- $x_{<t} = (x_1, \ldots, x_{t-1})$ is the context

**Why this works:** The model learns $p_\theta(x_t \mid x_{<t})$ by compressing patterns in the training data. To minimize loss, it must discover latent structure (syntax, semantics, world knowledge).

---

## 🧑‍💻 Hands-On Labs

This lesson includes practical coding exercises. See:
- [`lab_token_inspection.py`](./lab_token_inspection.py) - Inspect token-level behavior and logit distributions
- [`lab_prompt_sensitivity.py`](./lab_prompt_sensitivity.py) - Explore prompt sensitivity and probability changes
- [exercises.md](./exercises.md) for additional practice problems

**Lab Overview:**

### Lab 1: Inspect Token-Level Behavior

**Objective:** Load a pretrained model, tokenize input, and inspect logits to understand how LLMs assign probability to next tokens.

**What This Demonstrates:**
- Tokenization converts text to integer IDs
- The model outputs raw logits (unnormalized scores)
- Softmax converts logits to a probability distribution
- The model is most confident about common continuations (e.g., "Paris")

**Failure Modes:**
- **Long-tail vocabulary:** Most tokens have near-zero probability. The distribution is highly peaked.
- **Context dependency:** Change the input slightly, and the distribution shifts dramatically.
- **Calibration:** High probability ≠ correctness. The model can be confidently wrong.

**Production Considerations:**
- Logit inspection is useful for debugging prompt engineering
- You can bias or mask specific tokens (e.g., block profanity)
- Entropy tells you when the model is uncertain—useful for triggering fallbacks

### Lab 2: Prompt Sensitivity

**Task:** Modify the input prompt and observe how token probabilities change.

**Expected Observation:** The model's confidence varies by phrasing. Declarative statements ("The capital of France is") yield higher confidence for "Paris" than questions.

---

## ⚠️ Failure Modes

**1. Distribution Shift**
- Models fail on inputs far from training distribution
- Example: Asking GPT-2 about events after 2019

**2. Overconfident Predictions**
- Models assign high probability to plausible but incorrect completions
- No built-in uncertainty quantification

**3. Tokenization Artifacts**
- Rare words split into subwords → model "sees" fragments
- Example: "SolidGoldMagikarp" token in GPT-3 caused bizarre behavior

**4. Context Window Limits**
- Models have finite context (GPT-2: 1024 tokens)
- Information beyond the window is invisible

---

## 🏗 System Design Notes

**When to use foundation models:**
- You need generalization across diverse inputs
- You have limited task-specific training data
- You can tolerate occasional errors (with guardrails)

**When NOT to use foundation models:**
- You need provable correctness (use symbolic methods)
- You have abundant task-specific data (train a specialist)
- Latency/cost are prohibitive (use smaller models or classical ML)

**Key tradeoffs:**
- **Model size vs. latency:** Larger models are slower
- **Generality vs. reliability:** General models are less predictable
- **Pretrain vs. fine-tune:** Pretraining is expensive; fine-tuning is cheap but requires data

---

## 📚 Additional Resources

### Papers
- Kaplan et al. (2020): "Scaling Laws for Neural Language Models"
- Hoffmann et al. (2022): "Training Compute-Optimal Large Language Models" (Chinchilla)
- Wei et al. (2022): "Emergent Abilities of Large Language Models"
- Bommasani et al. (2021): "On the Opportunities and Risks of Foundation Models"

### Questions to Explore
- What is the relationship between perplexity and downstream task performance?
- How do scaling laws change for multimodal models?
- Can we predict emergence theoretically, or is it purely empirical?

### Course Resources
- [Course Overview](../../README.md)
- [Notion Page](https://www.notion.so/a67cedf202144b62b35b4bbfec5809a2)
- [Exercises](./exercises.md)

---

## ⏭️ Next Steps

1. Read through the core concepts above
2. Complete the hands-on labs ([lab_token_inspection.py](./lab_token_inspection.py), [lab_prompt_sensitivity.py](./lab_prompt_sensitivity.py))
3. Try the exercises in [exercises.md](./exercises.md)
4. Experiment with different models and prompts

---

**Tomorrow:** We dive deep into the transformer architecture—the engine behind modern LLMs.

---

**Source:** Notion lesson - Day 1 – What GenAI Actually Is
