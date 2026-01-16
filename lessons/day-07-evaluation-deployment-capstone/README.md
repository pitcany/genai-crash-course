# Day 7 – Evaluation, Deployment & Capstone

> **Notion Source:** [Day 7 – Evaluation, Deployment & Capstone](https://www.notion.so/97ea4d9a33824c96bc3c930deff3ee8d)

## 🎯 Learning Objectives

By the end of today, you will:
- Understand LLM evaluation methods (automated and human)
- Implement hallucination detection
- Build guardrails for safety and quality
- Design cost-effective production systems
- Understand caching and observability
- Complete a capstone project

---

## 🧠 Core Concepts

### The Evaluation Challenge

**Problem:** How do you measure LLM quality when outputs are open-ended?

**Traditional ML:**
- Classification: Accuracy, F1
- Regression: MSE, R²
- Clear ground truth ✓

**LLM Generation:**
- No single correct answer
- Subjective quality
- Context-dependent correctness

**Evaluation hierarchy:**
1. **Automated metrics** (cheap, imperfect)
2. **LLM-as-judge** (moderate cost, correlates with humans)
3. **Human evaluation** (expensive, gold standard)

---

### Automated Metrics

**1. Exact Match**
- Output exactly matches reference
- Use case: Structured output (code, JSON, SQL)

**2. BLEU (Bilingual Evaluation Understudy)**
- Measures n-gram overlap
- Originally for machine translation

**3. ROUGE**
- Measures recall of n-grams
- Used for summarization

**4. BERTScore**
- Embedding similarity between generated and reference
- Better correlation than BLEU/ROUGE

> ⚠️ **Pitfall: Metrics Don't Capture Everything**
>
> High BLEU doesn't mean good output. A nonsensical sentence can have high n-gram overlap. Always validate with human eval.

---

### LLM-as-Judge

**Concept:** Use a strong LLM (GPT-4) to evaluate outputs from a weaker model.

**Advantages:**
- Scalable (cheaper than humans)
- Consistent (same criteria)
- Fast turnaround

**Disadvantages:**
- Biased toward verbose outputs
- Can't evaluate harmful content reliably
- Expensive for large-scale eval

**Best practices:**
- Use pairwise comparison (A vs B) instead of absolute scoring
- Average over multiple judge prompts
- Validate against human judgments on subset

---

### Hallucination Detection

**Definition:** Model generates false or unsupported information confidently.

**Types:**
1. **Factual hallucination:** False facts
2. **Contextual hallucination:** Contradicts provided context (in RAG)
3. **Intrinsic hallucination:** Self-contradictory output

**Detection methods:**

**1. Entailment Checking**
Use NLI (Natural Language Inference) model to check if answer is entailed by context.

**2. Self-Consistency**
Generate multiple answers, check for agreement. Low consistency → likely hallucination.

**3. Attribution Checking**
For RAG: Verify each claim is supported by retrieved documents.

**4. Uncertainty Quantification**
High entropy → model is uncertain → higher hallucination risk.

> 💡 **Insight: Hallucinations Are Features, Not Bugs**
>
> Models are trained to be helpful and fluent, not necessarily accurate. They'll generate plausible-sounding text even without knowledge. Design systems assuming hallucination will happen.

---

### Guardrails

**Purpose:** Prevent harmful, low-quality, or off-topic outputs.

**Types of guardrails:**

**1. Input Guardrails (Pre-LLM)**
- Detect toxic input
- Block prompt injection
- Validate input format

**2. Output Guardrails (Post-LLM)**
- Filter toxic content
- Check factuality
- Validate format (JSON, etc.)

**3. Behavioral Guardrails (During Generation)**
- Constrained decoding
- Token filtering
- Real-time monitoring

---

### Cost Control

**LLM inference costs:**
- Input tokens: $X per 1M tokens
- Output tokens: $Y per 1M tokens (typically 2-3x input cost)

**Cost optimization strategies:**

**1. Prompt Compression**
- Remove unnecessary tokens
- Use shorter examples

**2. Model Selection**
- Small model for simple tasks
- Large model only when necessary

**3. Caching**
- Cache identical prompts
- Cache prompt prefixes (system message + context)

**Prompt caching savings:** 90% cost reduction on repeated calls with same prefix.

**4. Batching**
- Batch multiple queries in single API call
- Amortize fixed costs

**5. Streaming**
- Start showing results before full completion
- Reduces perceived latency (not actual cost)

---

### Observability

**Key metrics to track:**

**1. Latency**
- Time to first token (TTFT)
- Time per output token
- End-to-end latency

**2. Quality**
- User ratings (thumbs up/down)
- LLM-as-judge scores
- Task-specific metrics

**3. Reliability**
- Error rate
- Timeout rate
- Guardrail rejection rate

**4. Cost**
- Tokens per query
- Cost per query
- Daily/monthly spend

**Observability platforms:**
- **LangSmith** (LangChain)
- **Weights & Biases**
- **Helicone**
- **Custom:** Datadog, Grafana

---

## 🧑‍💻 Hands-On Labs

This lesson includes practical coding exercises. See:
- [`lab_production_system.py`](./lab_production_system.py) - Build complete production system
- [`lab_hallucination_detection.py`](./lab_hallucination_detection.py) - Implement hallucination detection
- [exercises.md](./exercises.md) for additional practice problems

**Lab Overview:**

### Lab: Production-Ready System

**Objective:** Build a complete production system with evaluation, guardrails, caching, and observability.

**What This Demonstrates:**
- Production-ready architecture
- All components integrated (guardrails, caching, logging, cost tracking)
- Error handling and validation
- Performance optimization

---

## 🧪 Capstone Project

**Choose one of the following to build:**

### Option 1: Research Copilot
- RAG over research papers
- Summarization tool
- Citation extraction
- Question answering

### Option 2: Coding Agent
- Code generation from natural language
- Code explanation
- Bug detection
- Refactoring suggestions

### Option 3: Data Analysis Assistant
- Natural language to SQL
- Chart generation suggestions
- Statistical analysis recommendations
- Report generation

**Requirements:**
1. RAG or tool calling
2. Guardrails
3. Evaluation metrics
4. Cost tracking
5. Caching
6. Error handling

---

## 📚 Final Deliverables

### Mastery Checklist

**Foundation Models:**
- [ ] Explain scaling laws and their implications
- [ ] Describe emergence and provide examples
- [ ] Distinguish capabilities from alignment

**Transformers:**
- [ ] Implement self-attention from scratch
- [ ] Explain positional encodings and alternatives
- [ ] Debug transformer training issues

**Tokenization & Embeddings:**
- [ ] Compare BPE, WordPiece, Unigram
- [ ] Build semantic search with FAISS
- [ ] Choose appropriate embedding models

**Training & Alignment:**
- [ ] Explain SFT, RLHF, DPO
- [ ] Implement preference optimization
- [ ] Identify reward hacking

**Inference & Prompting:**
- [ ] Implement all decoding strategies
- [ ] Design effective few-shot prompts
- [ ] Build tool-calling systems

**RAG & Agents:**
- [ ] Build end-to-end RAG pipeline
- [ ] Implement agent loop
- [ ] Design memory systems

**Production:**
- [ ] Implement guardrails
- [ ] Set up observability
- [ ] Optimize costs
- [ ] Evaluate model outputs

---

### GenAI System Design Checklist

**Planning Phase:**
- [ ] Define success metrics
- [ ] Estimate costs
- [ ] Identify failure modes
- [ ] Plan evaluation strategy

**Development Phase:**
- [ ] Choose base model
- [ ] Design prompt structure
- [ ] Implement RAG if needed
- [ ] Build tool integrations
- [ ] Add guardrails

**Deployment Phase:**
- [ ] Set up monitoring
- [ ] Implement caching
- [ ] Configure rate limiting
- [ ] Deploy staging environment
- [ ] A/B test changes
- [ ] Gradual rollout

**Maintenance Phase:**
- [ ] Monitor cost trends
- [ ] Track quality metrics
- [ ] Collect user feedback
- [ ] Iterate on prompts
- [ ] Update knowledge base
- [ ] Retrain/update models periodically

---

### Common Mistakes

**1. Over-engineering**
- Starting with complex agent loops when simple prompting works

**2. Ignoring Failure Modes**
- Not testing edge cases, adversarial inputs, or errors

**3. No Evaluation Strategy**
- Deploying without metrics or baseline

**4. Prompt Instability**
- Prompts that work inconsistently across inputs

**5. Cost Blindness**
- Not tracking or optimizing token usage

**6. Hallucination Naivety**
- Assuming LLM outputs are factual

**7. Context Window Mismanagement**
- Exceeding context limits, inefficient token usage

**8. Poor Error Handling**
- No fallbacks for API failures, timeouts, or bad outputs

**9. Security Oversights**
- Vulnerable to prompt injection, data leakage

**10. No Observability**
- Can't debug issues or understand system behavior

**11. Premature Optimization**
- Optimizing latency/cost before validating quality

**12. Ignoring the Human Loop**
- Fully automated with no human oversight

---

### Reading List

**Foundational Papers:**
- Vaswani et al. (2017): "Attention Is All You Need"
- Kaplan et al. (2020): "Scaling Laws for Neural Language Models"
- Brown et al. (2020): "Language Models are Few-Shot Learners" (GPT-3)
- Ouyang et al. (2022): "InstructGPT"
- Rafailov et al. (2023): "Direct Preference Optimization"
- Lewis et al. (2020): "Retrieval-Augmented Generation"
- Yao et al. (2023): "ReAct"

### 30-Day Deepening Roadmap

**Week 1-2: Deep Dive into Architectures**
- Advanced transformer variants
- Model training and distributed training
- Multimodal models
- Efficiency & optimization

**Week 3-4: Production Systems & Advanced Topics**
- Advanced RAG
- Agent systems
- Evaluation & safety
- Capstone project

---

## 🎓 Conclusion

You've completed a comprehensive tour of modern generative AI systems. You now understand:

✅ **Foundations:** How transformers work, why they scale, what emergence means
✅ **Engineering:** Tokenization, embeddings, vector search, retrieval
✅ **Training:** Pretraining, SFT, RLHF, DPO, and alignment
✅ **Inference:** Decoding strategies, prompt engineering, tool calling
✅ **Systems:** RAG pipelines, agent loops, memory systems
✅ **Production:** Evaluation, guardrails, cost control, observability

**What's next?**
1. **Build:** Start with the capstone project. Ship something.
2. **Iterate:** Deploy, collect feedback, improve.
3. **Share:** Write about your learnings, contribute to open source.
4. **Deepen:** Follow the 30-day roadmap, explore advanced topics.

**Remember:**
- Start simple, add complexity only when needed
- Measure everything, optimize what matters
- Design for failure, not just success
- Production systems are 10% ML, 90% engineering

**The field moves fast.** What you learned this week will evolve. The principles—rigorous thinking, systematic evaluation, production-first mindset—will remain.

**Now go build something amazing.** 🚀

---

**Source:** Notion lesson - Day 7 – Evaluation, Deployment & Capstone
