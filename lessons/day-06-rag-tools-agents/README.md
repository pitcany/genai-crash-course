# Day 6 – RAG, Tools & Agents

> **Notion Source:** [Day 6 – RAG, Tools & Agents](https://www.notion.so/cbfb26ceefa3423f94daa653e446e51e)

## 🎯 Learning Objectives

By the end of today, you will:
- Understand Retrieval-Augmented Generation (RAG) architecture
- Implement chunking and retrieval strategies
- Build a reranking pipeline
- Design tool-calling systems
- Implement agent loops with memory
- Understand when to use RAG vs. fine-tuning

---

## 🧠 Core Concepts

### Retrieval-Augmented Generation (RAG)

**Problem:** LLMs have:
- **Fixed knowledge cutoff** (no information after training)
- **Hallucination** (confidently generate false information)
- **No access to private data** (your documents, databases)

**Solution:** Retrieve relevant context, inject into prompt.

**RAG Pipeline:**
```
User Query
    ↓
1. Retrieval: Find relevant documents
    ↓
2. Reranking (optional): Reorder by relevance
    ↓
3. Context injection: Insert into prompt
    ↓
4. Generation: LLM produces answer
```

**Why RAG works:**
- **Grounding:** Model answers based on retrieved facts
- **Attribution:** Can cite sources
- **Dynamic:** Updated knowledge without retraining
- **Privacy:** Keep data out of model weights

**When to use RAG:**
- Private knowledge bases
- Frequently updated information
- Need for citations
- Hallucination is unacceptable

**When NOT to use RAG:**
- Knowledge fits in fine-tuning
- No need for citations
- Latency is critical (retrieval adds overhead)

---

### Chunking Strategies

**Problem:** Documents are too long for LLM context. Need to split into chunks.

**Better: Sentence-based chunking with overlap**

**Why overlap matters:**
- Prevents information loss at boundaries
- Improves retrieval recall
- Typical overlap: 10-20% of chunk size

**Advanced: Semantic chunking**
- Split at topic boundaries
- Use embedding similarity to detect transitions
- More expensive but better quality

---

### Retrieval Strategies

**1. Dense Retrieval (embedding-based)**
- Embed query and documents
- Find nearest neighbors by cosine similarity
- Fast with ANN indices (FAISS, Milvus)

**2. Sparse Retrieval (keyword-based)**
- BM25, TF-IDF
- Token overlap scoring

**3. Hybrid Retrieval**
- Combine dense + sparse
- Weighted fusion of scores

**Reciprocal Rank Fusion (RRF):**

$$
\text{score}(d) = \sum_{r \in \text{rankers}} \frac{1}{k + r(d)}
$$

Where $r(d)$ is the rank of document $d$ in ranker $r$.

---

### Reranking

**Problem:** Initial retrieval returns 100s of documents. LLM context is limited.

**Solution:** Rerank top-k candidates with a more expensive model.

**Pipeline:**
1. **Stage 1 (Retrieval):** Fast, retrieve top 100 from millions
2. **Stage 2 (Reranking):** Slow, rerank top 100 → top 5

**Reranking models:**
- Cross-encoder (BERT-based): More accurate than embedding similarity
- Too slow for first-stage retrieval

---

### Tool Calling

**Concept:** LLMs generate structured requests for external functions.

**Tool schema design principles:**
1. **Clear descriptions:** LLM needs to understand when to use the tool
2. **Type constraints:** Specify expected types, enums
3. **Required vs. optional:** Mark required parameters
4. **Error handling:** Tools should return structured errors

---

### Agent Loops

**Agent:** An LLM that can reason, act, and iterate.

**ReAct Framework (Reason + Act):**
```
Thought: I need to find the weather
Action: get_weather(location="Paris")
Observation: 18°C, cloudy

Thought: Now I can answer the user
Action: final_answer("The weather in Paris is 18°C and cloudy")
```

**Termination conditions:**
- Max iterations (prevent infinite loops)
- "Final Answer" keyword
- Tool returns termination signal
- User timeout

> ⚠️ **Pitfall: Runaway Agents**
>
> Agents can loop indefinitely if they don't converge. Always implement:
> - Maximum iteration limit (e.g., 10)
> - Timeout
> - Cost monitoring (API calls add up)

---

### Memory Systems

**Types of memory:**

**1. Short-term (working) memory**
- Current conversation context
- Stored in prompt
- Limited by context window

**2. Long-term (episodic) memory**
- Past conversations
- Stored in vector database
- Retrieved when relevant

**3. Semantic memory**
- Facts, knowledge
- RAG retrieval from documents

---

## 🧑‍💻 Hands-On Labs

This lesson includes practical coding exercises. See:
- [`lab_rag_agent.py`](./lab_rag_agent.py) - Build a complete RAG agent with tools
- [`lab_chunking_comparison.py`](./lab_chunking_comparison.py) - Compare chunking strategies
- [exercises.md](./exercises.md) for additional practice problems

**Lab Overview:**

### Lab: Build a RAG Agent

**Objective:** Implement a complete RAG system with tool calling and agent loop.

**What This Demonstrates:**
- Complete RAG pipeline with vector search
- Tool registry and execution
- Agent loop with ReAct framework
- Memory/history tracking

**Why This Exists:**
- RAG is the most common GenAI pattern in production
- Combines retrieval, reasoning, and action
- Real-world systems are built on these patterns

**Failure Modes:**
- **Retrieval failure:** No relevant documents found
- **Context overflow:** Retrieved docs + prompt exceed context window
- **Tool errors:** Malformed arguments, API failures
- **Agent loops:** Fails to converge to answer
- **Hallucination:** Model ignores context, generates from parameters

**Production Considerations:**
- **Caching:** Cache embeddings, retrieval results
- **Monitoring:** Track retrieval quality, tool errors, iteration counts
- **Fallbacks:** Handle empty retrievals, tool timeouts
- **Cost:** Each LLM call costs money. Minimize iterations.
- **Concurrency:** Parallelize retrieval and reranking

---

## ⚠️ Failure Modes

**1. Retrieval-Generation Mismatch**
- Retrieved docs don't answer the question
- Model hallucinates despite having context
- Solution: Reranking, better chunking, prompt engineering

**2. Context Window Overflow**
- Too many retrieved chunks
- Solution: Limit retrieved docs, compress context, use longer-context models

**3. Attribution Errors**
- Model cites wrong source
- Solution: Structured output format, post-processing validation

**4. Agent Loops**
- Agent repeats same action
- Solution: Track action history, prevent duplicates

**5. Tool Call Formatting**
- LLM generates invalid JSON or wrong schema
- Solution: Constrained decoding, retry logic, format examples in prompt

---

## 🏗 System Design Notes

**RAG Architecture Patterns:**

**1. Simple RAG**
```
Query → Retrieve → Augment Prompt → Generate
```

**2. Iterative RAG**
```
Query → Retrieve → Generate → 
  If insufficient → Reformulate Query → Retrieve → Generate
```

**3. Agentic RAG**
```
Query → Plan → Retrieve → Reason → Act → 
  Repeat until done
```

**Performance Metrics:**

| Metric | Definition | Target |
|--------|-----------|--------|
| Retrieval Recall@k | % queries with answer in top k | >0.9 |
| Retrieval Precision@k | % retrieved docs relevant | >0.7 |
| Answer Accuracy | % correct answers | >0.85 |
| Latency | Time to answer | <3s |
| Cost per query | API + compute costs | <$0.01 |

---

## 📚 Additional Resources

### Papers
- Lewis et al. (2020): "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (RAG)
- Yao et al. (2023): "ReAct: Synergizing Reasoning and Acting in Language Models"
- Shuster et al. (2021): "Retrieval Augmentation Reduces Hallucination in Conversation"
- Khattab & Zaharia (2020): "ColBERT: Efficient and Effective Passage Search"

### Questions to Explore
- How does RAG compare to fine-tuning for domain adaptation?
- Can you use RAG to reduce hallucination?
- What is the optimal chunk size for different document types?
- How do you handle temporal information (doc freshness)?

### Advanced Topics
- **HyDE (Hypothetical Document Embeddings):** Generate hypothetical answer, use it for retrieval
- **Self-RAG:** Model decides when to retrieve
- **Multi-hop reasoning:** Chain multiple retrievals
- **GraphRAG:** Use knowledge graphs instead of vector search

### Course Resources
- [Course Overview](../../README.md)
- [Notion Page](https://www.notion.so/cbfb26ceefa3423f94daa653e446e51e)
- [Exercises](./exercises.md)

---

## ⏭️ Next Steps

1. Read through the core concepts above
2. Complete the hands-on labs
3. Try the exercises in [exercises.md](./exercises.md)
4. Build your own RAG system for a specific domain

---

**Tomorrow:** Evaluation, deployment, and capstone—building production-ready GenAI systems.

---

**Source:** Notion lesson - Day 6 – RAG, Tools & Agents
