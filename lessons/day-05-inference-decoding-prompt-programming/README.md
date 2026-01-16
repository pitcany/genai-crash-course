# Day 5 – Inference, Decoding & Prompt Programming

> **Notion Source:** [Day 5 – Inference, Decoding & Prompt Programming](https://www.notion.so/3264e589886f44f9857f1ab8e6b37911)

## 🎯 Learning Objectives

By the end of today, you will:
- Understand decoding strategies and their tradeoffs
- Implement temperature, top-k, and top-p sampling
- Master prompt engineering principles
- Build structured prompt systems with few-shot examples
- Understand tool schemas and function calling

---

## 🧠 Core Concepts

### Inference: From Logits to Text

**The generation loop:**
1. Encode prompt into tokens
2. Forward pass → get logits for next token
3. Apply decoding strategy to select next token
4. Append token to sequence
5. Repeat until stopping condition

**Key insight:** The decoding strategy dramatically affects output quality, diversity, and reliability.

---

### Greedy Decoding

**Strategy:** Always select the highest-probability token.

$$
x_{t+1} = \arg\max_{x} p_\theta(x \mid x_{<t})
$$

**Pros:**
- Deterministic (same input → same output)
- Fast
- Often produces coherent text

**Cons:**
- No diversity
- Prone to repetition
- Can get stuck in loops

**When to use:** Deterministic tasks (classification, extraction, translation)

---

### Temperature Sampling

**Strategy:** Sample from the distribution, but control randomness via temperature.

$$
p_T(x_i) = \frac{\exp(z_i / T)}{\sum_{j} \exp(z_j / T)}
$$

Where $T$ is the temperature parameter:
- $T = 1$: Original distribution
- $T \to 0$: Approaches greedy (peaked distribution)
- $T \to \infty$: Uniform distribution (maximum randomness)

> 💡 **Insight: Temperature Controls Creativity**
>
> - $T = 0.0$ → Greedy (deterministic)
> - $T = 0.3$ → Focused, reliable (good for factual tasks)
> - $T = 0.7$ → Balanced (default for most uses)
> - $T = 1.0$ → More creative
> - $T = 1.5$ → Very creative, less coherent
> - $T > 2.0$ → Chaotic

---

### Top-k Sampling

**Strategy:** Sample from the top $k$ most probable tokens (set others to zero probability).

**Typical values:** $k = 40$ to $k = 100$

**Pros:**
- Prevents sampling very low-probability (nonsensical) tokens
- More diverse than greedy

**Cons:**
- Fixed $k$ doesn't adapt to distribution shape

---

### Top-p (Nucleus) Sampling

**Strategy:** Sample from the smallest set of tokens whose cumulative probability exceeds $p$.

**Typical value:** $p = 0.9$ (top-p 90%)

**Pros:**
- Adaptive: large nucleus when distribution is flat, small when peaked
- More natural than top-k
- Used in GPT-3, GPT-4

> 🏗 **System Design: Combining Strategies**
>
> Production systems often combine temperature + top-p:
> 1. Apply temperature to logits
> 2. Apply top-p to select nucleus
> 3. Sample from nucleus

---

### Prompt Engineering

**Definition:** Designing input text to elicit desired model behavior.

**Anatomy of a good prompt:**
```
[System message] You are a helpful assistant.

[Context] Here is background information: ...

[Examples] (few-shot)
Q: What is 2+2?
A: 4

[Task] Q: What is 7+3?
A:
```

---

### Few-Shot Learning

**Core idea:** Provide examples in the prompt to teach the task.

**Selection strategy:**
- **Diverse:** Cover edge cases
- **Representative:** Match test distribution
- **Clear:** Unambiguous input-output pairs

> ⚠️ **Pitfall: Example Order Matters**
>
> Models are sensitive to example order. Recency bias means later examples have more influence.

---

### Tool Schemas and Function Calling

**Problem:** LLMs can't execute code, query databases, or access real-time information.

**Solution:** Define tools the model can "call."

**Why this matters:** Extends LLM capabilities to:
- Database queries
- API calls
- Computation
- Retrieval (RAG)

---

## 🧑‍💻 Hands-On Labs

This lesson includes practical coding exercises. See:
- [`lab_decoding_strategies.py`](./lab_decoding_strategies.py) - Implement all decoding strategies
- [`lab_prompt_system.py`](./lab_prompt_system.py) - Build structured prompt system
- [`lab_temperature_explorer.py`](./lab_temperature_explorer.py) - Experiment with temperature
- [exercises.md](./exercises.md) for additional practice problems

**Lab Overview:**

### Lab: Build a Structured Prompt System

**Objective:** Implement decoding strategies and a few-shot prompt system with function calling.

**What This Demonstrates:**
- All major decoding strategies implemented from scratch
- Structured prompt building with few-shot examples
- Function calling system with tool schemas
- Production-ready architecture

**Production Considerations:**
- Cache prompts that don't change (save compute)
- Validate tool call arguments before execution
- Implement timeouts for tool execution
- Log all prompts and outputs for debugging

---

## ⚠️ Failure Modes

**1. Repetition Loops**
- Model generates "I am a I am a I am a..."
- Solution: Use repetition penalty, increase temperature, use nucleus sampling

**2. Prompt Injection**
- User input contains instructions that override system prompt
- Solution: Input sanitization, prompt guards, instruction hierarchy

**3. Context Overflow**
- Prompt + generation exceeds context window
- Solution: Track token count, implement sliding window

**4. Inconsistent Few-Shot Performance**
- Model sometimes ignores examples
- Solution: Use more examples (5-10), ensure diversity

**5. Tool Hallucination**
- Model invents tools that don't exist
- Solution: Explicit tool list in prompt, validate tool names

**6. Format Drift**
- Model breaks expected output format
- Solution: Constrained decoding, retry with format examples

---

## 🏗 System Design Notes

**Decoding Strategy Selection:**

| Task Type | Strategy | Temperature | Top-p |
|-----------|----------|-------------|-------|
| Code generation | greedy or top-p | 0.0-0.2 | 0.9 |
| Factual Q&A | top-p | 0.3-0.5 | 0.9 |
| Conversational | top-p | 0.7-0.9 | 0.9-0.95 |
| Creative writing | top-p | 1.0-1.3 | 0.95 |
| Brainstorming | temperature | 1.2-1.5 | N/A |

---

## 📚 Additional Resources

### Papers
- Holtzman et al. (2020): "The Curious Case of Neural Text Degeneration" (nucleus sampling)
- Brown et al. (2020): "Language Models are Few-Shot Learners" (GPT-3, in-context learning)
- Wei et al. (2022): "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"
- Schick et al. (2023): "Toolformer: Language Models Can Teach Themselves to Use Tools"

### Questions to Explore
- How does prompt length affect generation quality?
- Can you automatically optimize prompts via gradient descent?
- How do you prevent prompt injection attacks?

### Course Resources
- [Course Overview](../../README.md)
- [Notion Page](https://www.notion.so/3264e589886f44f9857f1ab8e6b37911)
- [Exercises](./exercises.md)

---

## ⏭️ Next Steps

1. Read through the core concepts above
2. Complete the hands-on labs
3. Try the exercises in [exercises.md](./exercises.md)
4. Experiment with different decoding strategies and prompts

---

**Tomorrow:** RAG, tools, and agents—building systems that combine retrieval, reasoning, and action.

---

**Source:** Notion lesson - Day 5 – Inference, Decoding & Prompt Programming
