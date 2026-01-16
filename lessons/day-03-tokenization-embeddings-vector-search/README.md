# Day 3 – Tokenization, Embeddings & Vector Search

> **Notion Source:** [Day 3 – Tokenization, Embeddings & Vector Search](https://www.notion.so/4812b27c2f574f63b71a6b9a1be20edd)

## 🎯 Learning Objectives

By the end of today, you will:
- Understand tokenization algorithms (BPE, WordPiece, Unigram)
- Grasp embedding geometry and why it matters
- Implement similarity metrics for semantic search
- Build an approximate nearest neighbor (ANN) search system
- Understand failure modes of tokenization and retrieval

---

## 🧠 Core Concepts

### Tokenization: From Text to Tokens

**Why tokenization matters:** LLMs operate on discrete tokens, not characters or words. The tokenization scheme affects:
- Vocabulary size (memory, compute)
- Representation granularity (rare words, multilingual support)
- Model performance (OOV handling, compositionality)

**Three major approaches:**
1. **Byte-Pair Encoding (BPE)** — GPT family
2. **WordPiece** — BERT family
3. **Unigram Language Model** — T5, ALBERT

---

### Byte-Pair Encoding (BPE)

**Core idea:** Start with characters, iteratively merge the most frequent pair.

**Algorithm:**
```
1. Initialize vocabulary with all characters (or bytes)
2. Repeat until vocabulary reaches target size:
   a. Count all adjacent token pairs in corpus
   b. Merge the most frequent pair into a new token
   c. Update corpus with new token
3. To tokenize new text, greedily apply merges in learned order
```

**Mathematical formulation:**

Let $V$ be the vocabulary and $C$ be the corpus.
At each iteration $t$:

$$
(s_i, s_j)^* = \arg\max_{(s_i, s_j)} \text{freq}(s_i s_j \mid C)
$$

Where:
- $(s_i, s_j)$ is a pair of adjacent tokens
- $\text{freq}(s_i s_j \mid C)$ is the frequency of the pair in the corpus
- The new token $s_{\text{new}} = s_i \circ s_j$ (concatenation) is added to $V$

**Why BPE works:**
- Balances vocabulary size vs. sequence length
- Handles rare words via subword composition
- No out-of-vocabulary (OOV) tokens if using byte-level BPE

> ⚠️ **Pitfall: Tokenization is Lossy**
>
> "SolidGoldMagikarp" was a rare token in GPT-3 that caused bizarre behavior because it appeared rarely in training. The model never learned meaningful representations for it. Always inspect your tokenizer's behavior on domain-specific text.

---

### WordPiece

**Difference from BPE:** Instead of frequency, merges maximize likelihood.

At each iteration, merge the pair that maximizes:

$$
(s_i, s_j)^* = \arg\max_{(s_i, s_j)} \frac{P(s_i s_j)}{P(s_i) P(s_j)}
$$

Where:
- $P(s_i s_j)$ is the probability of the merged token
- $P(s_i), P(s_j)$ are probabilities of individual tokens
- This is the pointwise mutual information (PMI)

**Intuition:** Merge tokens that appear together more often than chance.

**Used by:** BERT, DistilBERT

---

### Unigram Language Model

**Approach:** Start with a large vocabulary, iteratively remove tokens that minimize loss increase.

**Objective:** Find vocabulary $V$ that maximizes corpus likelihood:

$$
\mathcal{L} = \sum_{i=1}^{N} \log P(x_i \mid V)
$$

Where:
- $x_i$ is the $i$-th sentence
- $P(x_i \mid V)$ is the probability of all possible segmentations of $x_i$ using $V$

**Algorithm:**
1. Start with large vocabulary (e.g., all substrings)
2. For each token, compute loss increase if removed
3. Remove tokens with smallest loss increase (keep top $k$)
4. Repeat until target vocabulary size

**Used by:** SentencePiece (T5, mT5, ALBERT)

---

### Embedding Geometry

**Embeddings map discrete tokens to continuous vectors:**

$$
E: V \to \mathbb{R}^d
$$

Where:
- $V$ is the vocabulary (size $|V|$)
- $d$ is the embedding dimension (typically 768–12288)
- $E$ is learned during pretraining

**Geometric properties:**
- **Similarity:** Semantically similar tokens are nearby in $\mathbb{R}^d$
- **Composition:** Vector arithmetic captures relationships (e.g., "king" - "man" + "woman" ≈ "queen")
- **Clustering:** Synonyms cluster together

**Why geometry matters:**
- Retrieval depends on distance metrics
- Similar embeddings should retrieve similar content
- Geometry reflects learned semantic structure

---

### Similarity Metrics

**1. Cosine Similarity**

$$
\text{sim}_{\text{cos}}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|} = \frac{\sum_{i=1}^d u_i v_i}{\sqrt{\sum_{i=1}^d u_i^2} \sqrt{\sum_{i=1}^d v_i^2}}
$$

Where:
- $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$
- Range: $[-1, 1]$ (1 = identical direction, -1 = opposite, 0 = orthogonal)

**When to use:** Normalized embeddings, semantic similarity (most common in NLP).

**2. Euclidean Distance**

$$
d_{\text{L2}}(\mathbf{u}, \mathbf{v}) = \|\mathbf{u} - \mathbf{v}\|_2 = \sqrt{\sum_{i=1}^d (u_i - v_i)^2}
$$

**When to use:** When magnitude matters (less common in semantic search).

**3. Dot Product**

$$
\text{sim}_{\text{dot}}(\mathbf{u}, \mathbf{v}) = \mathbf{u} \cdot \mathbf{v} = \sum_{i=1}^d u_i v_i
$$

**When to use:** Fast approximation when embeddings are pre-normalized.

> 💡 **Insight: Cosine vs. Dot Product**
>
> If embeddings are L2-normalized ($\|\mathbf{u}\| = 1$), then cosine similarity equals dot product. Many systems pre-normalize embeddings and use dot product for speed.

---

### Approximate Nearest Neighbor (ANN) Search

**Problem:** Given query $\mathbf{q}$ and database $\{\mathbf{v}_1, \ldots, \mathbf{v}_N\}$, find $k$ nearest neighbors.

**Naive approach:** Compute distance to all $N$ vectors → $O(Nd)$ time.

**Production reality:** $N$ can be millions or billions. Naive search is too slow.

**ANN approaches:**

**1. Locality-Sensitive Hashing (LSH)**
- Hash similar vectors to same buckets
- Search only within bucket
- Trade accuracy for speed

**2. Hierarchical Navigable Small World (HNSW)**
- Build a graph where edges connect similar vectors
- Navigate graph to find neighbors
- Used by FAISS, Milvus, Weaviate

**3. Product Quantization (PQ)**
- Compress vectors via quantization
- Search in compressed space
- 10-100x memory reduction

**4. Inverted File Index (IVF)**
- Cluster vectors, search nearest clusters
- Combine with PQ for IVFPQ (used in FAISS)

**Typical production stack:**
- **FAISS** (Facebook AI Similarity Search) — fast, scalable
- **Milvus** — distributed vector database
- **Pinecone, Weaviate, Qdrant** — managed vector databases

---

## 🧑‍💻 Hands-On Labs

This lesson includes practical coding exercises. See:
- [`lab_semantic_search.py`](./lab_semantic_search.py) - Build a semantic search engine with FAISS
- [`lab_tokenization_comparison.py`](./lab_tokenization_comparison.py) - Compare tokenization strategies
- [exercises.md](./exercises.md) for additional practice problems

**Lab Overview:**

### Lab: Build a Semantic Search Engine

**Objective:** Tokenize documents, generate embeddings, build an ANN index, and perform semantic search.

**What This Demonstrates:**
- Complete semantic search pipeline
- FAISS integration for efficient ANN search
- Cosine similarity via normalized inner product
- Production-ready structure (add documents incrementally)

**Why This Exists:**
- Foundation for RAG systems (Day 6)
- Real-world search applications (documentation, customer support)
- Understanding retrieval quality is critical for GenAI pipelines

**Failure Modes:**
- **Poor chunking:** Long documents split badly → poor retrieval
- **Domain mismatch:** General-purpose embeddings fail on specialized domains (legal, medical)
- **Ambiguous queries:** "Apple" → fruit or company?
- **Embedding drift:** Model updates change embedding space

**Production Considerations:**
- **Scalability:** FAISS supports billions of vectors with clustering (IVFPQ)
- **Latency:** IndexFlatIP is exact but slow for large corpora. Use HNSW for speed.
- **Memory:** Product quantization reduces memory 10-100x
- **Updates:** Rebuilding index is expensive. Use incremental updates or versioning.

---

## ⚠️ Failure Modes

**1. Tokenization Artifacts**
- **Problem:** Rare tokens have poor embeddings (seen infrequently in training)
- **Example:** "SolidGoldMagikarp" in GPT-3
- **Solution:** Inspect tokenizer output, fine-tune on domain data

**2. Chunking Strategies**
- **Problem:** Splitting long documents at arbitrary boundaries loses context
- **Bad:** Split at 512 tokens regardless of content
- **Better:** Split at paragraph or sentence boundaries
- **Best:** Sliding window with overlap

**3. Embedding Staleness**
- **Problem:** Embeddings change if model is updated
- **Impact:** Previously indexed documents have incompatible embeddings
- **Solution:** Version embeddings, reindex when model changes

**4. Cross-lingual Gaps**
- **Problem:** Multilingual embeddings perform poorly on low-resource languages
- **Solution:** Use language-specific models or mBERT/XLM-R

**5. ANN Approximation Errors**
- **Problem:** HNSW/IVF trade accuracy for speed
- **Impact:** Top-k results may miss true nearest neighbors
- **Solution:** Tune recall vs. latency (ef parameter in HNSW)

**6. Curse of Dimensionality**
- **Problem:** High-dimensional spaces are sparse. All points are "far" from each other.
- **Impact:** Similarity scores become less meaningful as dimensions increase
- **Solution:** Use models with proven embedding quality, avoid naive distance metrics

---

## 🏗 System Design Notes

**Choosing an Embedding Model:**

| Use Case | Model | Dimension | Speed |
|----------|-------|-----------|-------|
| General semantic search | all-MiniLM-L6-v2 | 384 | Fast |
| High quality, general | all-mpnet-base-v2 | 768 | Medium |
| Code search | CodeBERT | 768 | Medium |
| Multilingual | paraphrase-multilingual-mpnet-base-v2 | 768 | Medium |
| Long documents | Longformer | 768 | Slow |

**FAISS Index Types:**

| Index Type | Use Case | Search Time | Memory |
|------------|----------|-------------|--------|
| IndexFlatIP | Exact, small datasets (<1M) | O(N) | High |
| IndexHNSWFlat | Fast, exact-ish, medium datasets | O(log N) | High |
| IndexIVFFlat | Fast, large datasets | O(√N) | Medium |
| IndexIVFPQ | Very large datasets (>10M) | O(√N) | Low |

---

## 📚 Additional Resources

### Papers
- Sennrich et al. (2016): "Neural Machine Translation of Rare Words with Subword Units" (BPE)
- Kudo & Richardson (2018): "SentencePiece: A simple and language independent approach to subword tokenization"
- Johnson et al. (2017): "Google's Multilingual Neural Machine Translation System" (WordPiece)
- Malkov & Yashunin (2018): "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs" (HNSW)
- Jégou et al. (2011): "Product Quantization for Nearest Neighbor Search" (PQ)

### Questions to Explore
- How does tokenization affect downstream task performance?
- What is the optimal chunk size for RAG?
- How do you evaluate embedding quality?
- Can you learn task-specific embeddings via fine-tuning?

### Advanced Topics
- **ColBERT:** Late interaction for better retrieval
- **Dense Passage Retrieval (DPR):** Learned retrieval for QA
- **SPLADE:** Sparse embeddings for interpretability
- **Matryoshka embeddings:** Variable-dimension embeddings

### Course Resources
- [Course Overview](../../README.md)
- [Notion Page](https://www.notion.so/4812b27c2f574f63b71a6b9a1be20edd)
- [Exercises](./exercises.md)

---

## ⏭️ Next Steps

1. Read through the core concepts above
2. Complete the hands-on labs ([lab_semantic_search.py](./lab_semantic_search.py), [lab_tokenization_comparison.py](./lab_tokenization_comparison.py))
3. Try the exercises in [exercises.md](./exercises.md)
4. Experiment with different embedding models and chunking strategies

---

**Tomorrow:** Training paradigms—pretraining, fine-tuning, RLHF, DPO, and alignment.

---

**Source:** Notion lesson - Day 3 – Tokenization, Embeddings & Vector Search
