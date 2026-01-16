# Day 4 – Training, Fine-Tuning & Alignment

> **Notion Source:** [Day 4 – Training, Fine-Tuning & Alignment](https://www.notion.so/7f1726550abf464c91022914b72930e9)

## 🎯 Learning Objectives

By the end of today, you will:
- Understand pretraining objectives and why they work
- Distinguish between supervised fine-tuning (SFT), RLHF, and DPO
- Implement a simplified preference optimization algorithm
- Grasp reward modeling and its challenges
- Understand why alignment is fundamentally hard

---

## 🧠 Core Concepts

### The Three-Stage Training Pipeline

Modern LLMs undergo three training stages:
1. **Pretraining:** Learn language from massive unlabeled corpora
2. **Supervised Fine-Tuning (SFT):** Learn to follow instructions from labeled examples
3. **Alignment (RLHF/DPO):** Learn human preferences for helpfulness, safety, honesty

Each stage serves a different purpose and requires different data.

---

### Stage 1: Pretraining

**Objective:** Learn general language understanding by predicting text.

**Autoregressive Language Modeling (GPT-style):**

$$
\mathcal{L}_{\text{LM}} = -\mathbb{E}_{x \sim \mathcal{D}} \left[ \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t}) \right]
$$

Where:
- $\mathcal{D}$ is the pretraining corpus
- $x = (x_1, \ldots, x_T)$ is a sequence
- $p_\theta(x_t \mid x_{<t})$ is the model's predicted probability of token $x_t$ given previous tokens
- $\theta$ are model parameters

**Why this works:**
- Forces the model to compress patterns in data
- Learns syntax, semantics, world knowledge, reasoning
- Emergent capabilities appear at scale

**Data scale:**
- GPT-3: 300B tokens (~500GB text)
- LLaMA-2: 2T tokens
- Modern models: 5-10T tokens

> 💡 **Insight: Pretraining is Compression**
>
> To minimize next-token prediction loss, the model must learn a compressed representation of the world. Poor compression = poor prediction. This is why LLMs "know" facts—they're encoded in the compression.

---

### Stage 2: Supervised Fine-Tuning (SFT)

**Objective:** Teach the model to follow instructions and respond helpfully.

**Data format:** (instruction, response) pairs.

**Training objective:** Same as pretraining (next-token prediction), but on curated instruction-response data.

$$
\mathcal{L}_{\text{SFT}} = -\mathbb{E}_{(x, y) \sim \mathcal{D}_{\text{SFT}}} \left[ \sum_{t=1}^{|y|} \log p_\theta(y_t \mid x, y_{<t}) \right]
$$

Where:
- $x$ is the instruction
- $y$ is the desired response
- $\mathcal{D}_{\text{SFT}}$ is the instruction dataset (typically 10K–100K examples)

**Why SFT is necessary:**
- Pretrained models can complete text but don't "follow instructions"
- SFT teaches the instruction-following format
- Relatively cheap (requires ~100K examples, not trillions of tokens)

---

### Stage 3: Alignment via RLHF

**Problem:** SFT models can still:
- Generate toxic content
- Produce false information confidently (hallucinate)
- Give unhelpful responses

**Solution:** Align model behavior with human preferences using reinforcement learning.

**RLHF has three steps:**

#### Step 3a: Collect Preference Data

Show humans pairs of model outputs for the same input. Ask: "Which response is better?"

#### Step 3b: Train a Reward Model

**Training objective (Bradley-Terry model):**

$$
\mathcal{L}_{\text{RM}} = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}_{\text{pref}}} \left[ \log \sigma\left( r_\phi(x, y_w) - r_\phi(x, y_l) \right) \right]
$$

Where:
- $y_w$ is the preferred (winning) response
- $y_l$ is the less preferred (losing) response
- $r_\phi(x, y)$ is the reward for generating response $y$ to input $x$

#### Step 3c: Optimize Policy with RL

$$
\max_\theta \mathbb{E}_{x \sim \mathcal{D}, y \sim p_\theta(\cdot \mid x)} \left[ r_\phi(x, y) - \beta \cdot D_{\text{KL}}\left( p_\theta(y \mid x) \| p_{\text{SFT}}(y \mid x) \right) \right]
$$

Where the KL penalty prevents the model from exploiting the reward model.

> ⚠️ **Pitfall: Reward Hacking**
>
> The model can learn to exploit flaws in the reward model. Example: Generate verbose but vacuous responses if the reward model favors length. Always validate with humans.

---

### Direct Preference Optimization (DPO)

**Problem with RLHF:** Training a reward model + RL is complex and unstable.

**DPO Insight:** Skip the reward model. Directly optimize preferences.

**DPO Loss:**

$$
\mathcal{L}_{\text{DPO}} = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\left( \beta \log \frac{p_\theta(y_w \mid x)}{p_{\text{SFT}}(y_w \mid x)} - \beta \log \frac{p_\theta(y_l \mid x)}{p_{\text{SFT}}(y_l \mid x)} \right) \right]
$$

**Why DPO is better:**
- No reward model needed
- Simpler training (just a classification loss)
- More stable than PPO
- Used in Llama-2, Mistral, many modern models

> 💡 **Insight: DPO is Maximum Likelihood with a Twist**
>
> DPO increases the likelihood of preferred responses and decreases the likelihood of dispreferred responses, **relative to the SFT baseline**. It's supervised learning, not RL.

---

### Why Alignment is Hard

**1. Preference Ambiguity**
- Different humans have different preferences
- Preferences are context-dependent

**2. Goodhart's Law**
- "When a measure becomes a target, it ceases to be a good measure"
- Optimizing for any reward leads to exploitation

**3. Outer vs. Inner Alignment**
- **Outer alignment:** Reward model matches human intent
- **Inner alignment:** Model actually optimizes for reward (not some proxy)

**4. Distributional Shift**
- Preference data is collected on a specific model
- When you update the model, preferences may change

**5. Long-term Consequences**
- Reward models can't assess long-term impact

---

## 🧑‍💻 Hands-On Labs

This lesson includes practical coding exercises. See:
- [`lab_dpo_training.py`](./lab_dpo_training.py) - Implement DPO from scratch
- [`lab_reward_hacking.py`](./lab_reward_hacking.py) - Demonstrate reward model exploits
- [exercises.md](./exercises.md) for additional practice problems

**Lab Overview:**

### Lab: Simulate Preference Optimization

**Objective:** Implement a simplified DPO training loop.

**What This Demonstrates:**
- Complete DPO implementation from scratch
- Policy vs. reference model comparison
- Bradley-Terry preference modeling
- Measurable improvement in preference accuracy during training

**Why This Exists:**
- DPO is the state-of-the-art alignment method
- Simpler and more stable than RLHF
- Used in production systems (Llama-2, Mistral, Claude)

---

## ⚠️ Failure Modes

**1. Reward Model Misspecification**
- Reward model optimizes for surface features (length, formatting)

**2. Mode Collapse**
- Model generates a narrow distribution of "safe" responses
- Loses diversity and creativity

**3. Catastrophic Forgetting**
- During fine-tuning, model forgets pretraining knowledge

**4. Data Contamination**
- Test data appears in training data

**5. Preference Annotation Quality**
- Annotators disagree or make mistakes

---

## 🏗 System Design Notes

**Training Compute Requirements:**

| Stage | Data Size | GPU-Hours (7B model) | Cost Estimate |
|-------|-----------|---------------------|---------------|
| Pretraining | 1-10T tokens | ~500K-5M | $1M-$10M |
| SFT | 10K-100K examples | ~100-1K | $1K-$10K |
| RLHF/DPO | 10K-100K comparisons | ~500-5K | $5K-$50K |

**When to Fine-Tune vs. Prompt:**
- **Prompt only:** Task can be described in a few examples, no private data
- **SFT:** Task is well-defined, you have 1K+ labeled examples
- **RLHF/DPO:** You need to shift model behavior globally (safety, tone)
- **Pretraining:** You have domain-specific corpus and >$100K budget

---

## 📚 Additional Resources

### Papers
- Ouyang et al. (2022): "Training language models to follow instructions with human feedback" (InstructGPT)
- Rafailov et al. (2023): "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (DPO)
- Bai et al. (2022): "Constitutional AI: Harmlessness from AI Feedback" (Claude)
- Schulman et al. (2017): "Proximal Policy Optimization Algorithms" (PPO)

### Questions to Explore
- How do you scale preference collection to millions of examples?
- Can LLMs generate their own preference data (self-alignment)?
- What is the relationship between model size and alignment difficulty?

### Course Resources
- [Course Overview](../../README.md)
- [Notion Page](https://www.notion.so/7f1726550abf464c91022914b72930e9)
- [Exercises](./exercises.md)

---

## ⏭️ Next Steps

1. Read through the core concepts above
2. Complete the hands-on labs
3. Try the exercises in [exercises.md](./exercises.md)
4. Experiment with different alignment techniques

---

**Tomorrow:** Inference and decoding—sampling strategies, prompt engineering, and tool schemas.

---

**Source:** Notion lesson - Day 4 – Training, Fine-Tuning & Alignment
