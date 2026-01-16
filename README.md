# Generative AI Crash Course (For a PhD Statistician)

> **A 1-week intensive course** designed for learners with a strong foundation in probability theory, optimization, linear algebra, inference, statistical modeling, and experimental design.

This repository contains all course materials, labs, and exercises from the Generative AI Crash Course. The content focuses exclusively on **modern generative AI systems, architectures, tooling, and production engineering**.

## 🎯 Course Philosophy

- **Assume high intelligence.** No hand-holding. No introductory ML.
- **Tradeoffs** over absolutes
- **Failure modes** over success stories
- **System-level thinking** over component-level knowledge
- **Production realities** over academic ideals
- **Building over theory** — Every concept includes complete, runnable code

## 📚 Course Structure

Each day includes:
- 🎯 **Learning objectives** — What you'll master
- 🧠 **Core concepts** — The ideas that matter
- 🧮 **Math intuition** — Complete LaTeX with explanations
- 🧑‍💻 **Hands-on lab** — Runnable code you can deploy
- 🧪 **Mini-experiment** — Empirical exploration
- ⚠️ **Failure modes** — What breaks and why
- 🏗 **System design notes** — Production considerations

## 📖 Course Outline

| Day | Topic | Key Concepts |
|-----|-------|--------------|
| **Day 1** | [What GenAI Actually Is](lessons/day-01-what-genai-actually-is/) | Foundation models, scaling laws, emergence, alignment |
| **Day 2** | [Transformers (Deep Dive)](lessons/day-02-transformers-deep-dive/) | Self-attention, multi-head attention, positional encoding |
| **Day 3** | [Tokenization, Embeddings & Vector Search](lessons/day-03-tokenization-embeddings-vector-search/) | BPE, embeddings, FAISS, semantic search |
| **Day 4** | [Training, Fine-Tuning & Alignment](lessons/day-04-training-finetuning-alignment/) | Pretraining, SFT, RLHF, DPO |
| **Day 5** | [Inference, Decoding & Prompt Programming](lessons/day-05-inference-decoding-prompt-programming/) | Sampling strategies, prompt engineering, tool calling |
| **Day 6** | [RAG, Tools & Agents](lessons/day-06-rag-tools-agents/) | Retrieval-augmented generation, agent loops, memory |
| **Day 7** | [Evaluation, Deployment & Capstone](lessons/day-07-evaluation-deployment-capstone/) | Metrics, guardrails, production systems, capstone project |

## 🚀 Quick Start

### Prerequisites

**Required:**
- Python 3.11+
- macOS (scripts optimized for macOS, but adaptable to Linux)
- 8GB+ RAM
- GPU recommended for some labs (not required)

**Required Knowledge:**
- Doctorate-level understanding of statistics
- Proficiency in Python
- Basic understanding of neural networks (helpful)

### Setup

1. **Clone the repository:**
```bash
git clone <repository-url>
cd genai-crash-course
```

2. **Bootstrap the environment:**
```bash
make bootstrap
```

This will:
- Install `uv` package manager (if needed)
- Create a virtual environment
- Install all dependencies
- Set up pre-commit hooks

3. **Activate the environment:**
```bash
source .venv/bin/activate
```

4. **Verify installation:**
```bash
make test
```

### Alternative Manual Setup

If you prefer manual setup:

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create and activate virtual environment
uv venv
source .venv/bin/activate

# Install dependencies
uv pip install -e ".[dev]"
```

## 🧑‍💻 Usage

### Running a Lesson

```bash
make run-lesson MODULE=day-01-what-genai-actually-is LESSON=token-inspection
```

### Sync from Notion

To pull the latest updates from the Notion course:

```bash
make sync-notion
```

### Format and Lint

```bash
make fmt      # Format code with black and ruff
make lint     # Run linters
```

### Run Tests

```bash
make test     # Run all tests
```

## 📁 Repository Structure

```
genai-crash-course/
├── README.md                          # This file
├── .gitignore                         # Git ignore patterns
├── .env.example                       # Environment variables template
├── pyproject.toml                     # Python project configuration
├── Makefile                           # Automation commands
│
├── course_manifest/                   # Course structure and metadata
│   └── manifest.json                  # Structured course content from Notion
│
├── lessons/                           # Course lessons organized by day
│   ├── day-01-what-genai-actually-is/
│   │   ├── README.md                  # Lesson content and theory
│   │   ├── exercises.md               # Practice exercises
│   │   └── lab_token_inspection.py    # Runnable code
│   ├── day-02-transformers-deep-dive/
│   ├── day-03-tokenization-embeddings-vector-search/
│   ├── day-04-training-finetuning-alignment/
│   ├── day-05-inference-decoding-prompt-programming/
│   ├── day-06-rag-tools-agents/
│   └── day-07-evaluation-deployment-capstone/
│
├── src/genai_crash_course/            # Shared library code
│   ├── __init__.py
│   ├── embeddings/                    # Embedding utilities
│   ├── prompting/                     # Prompt engineering tools
│   ├── agents/                        # Agent frameworks
│   ├── rag/                           # RAG utilities
│   ├── evals/                         # Evaluation tools
│   └── utils/                         # Common utilities
│
├── scripts/                           # Utility scripts
│   ├── bootstrap_macos.sh             # macOS environment setup
│   ├── sync_from_notion.py            # Sync content from Notion
│   ├── generate_from_manifest.py      # Generate lessons from manifest
│   └── check.sh                       # Health check script
│
├── tests/                             # Test suite
├── notebooks/                         # Jupyter notebooks for exploration
├── prompts/                           # Prompt templates
├── apps/                              # Full applications
└── docs/                              # Additional documentation
```

## 🔧 Development

### Code Quality

This repository uses:
- **ruff** — Fast Python linter
- **black** — Code formatter
- **pytest** — Testing framework
- **mypy** — Type checking (optional)

### Pre-commit Hooks

Pre-commit hooks are automatically set up during `make bootstrap`. They run:
- Code formatting
- Linting
- Type checking

To run manually:
```bash
git commit  # Hooks run automatically
```

## 🔄 Syncing with Notion

The course content is maintained in Notion and can be synced to this repository:

```bash
# Sync all content from Notion
make sync-notion

# Regenerate lessons from updated manifest
make gen-from-manifest
```

**How it works:**
1. `sync_from_notion.py` queries the Notion MCP server
2. Extracts course structure and content
3. Updates `course_manifest/manifest.json`
4. `generate_from_manifest.py` creates/updates lesson files

**Note:** Syncing will not overwrite your local code changes. It updates documentation and adds new content.

## 🧪 Running Experiments

Each lesson includes mini-experiments. Example:

```bash
cd lessons/day-01-what-genai-actually-is
python lab_token_inspection.py
```

Or use the Makefile:

```bash
make run-lesson MODULE=day-01-what-genai-actually-is LESSON=token-inspection
```

## 📊 Capstone Projects

Day 7 includes capstone project options:

1. **Research Copilot** — RAG over research papers
2. **Coding Agent** — Code generation and explanation
3. **Data Analysis Assistant** — Natural language to SQL

See [`lessons/day-07-evaluation-deployment-capstone/`](lessons/day-07-evaluation-deployment-capstone/) for details.

## 🎓 What You'll Build

By the end of this week, you will have implemented:

- ✅ Transformers from scratch
- ✅ Semantic search with FAISS
- ✅ Direct Preference Optimization (DPO)
- ✅ Multi-strategy decoding systems
- ✅ RAG pipelines with reranking
- ✅ Agent loops with memory
- ✅ Production guardrails and evaluation systems
- ✅ A complete capstone project

## 📚 Additional Resources

### Papers
- **Scaling Laws:** Kaplan et al. (2020), Hoffmann et al. (2022)
- **Transformers:** Vaswani et al. (2017), Dao et al. (2022)
- **Alignment:** Ouyang et al. (2022), Rafailov et al. (2023)
- **RAG:** Lewis et al. (2020)
- **Agents:** Yao et al. (2023)

See [Day 7 Reading List](lessons/day-07-evaluation-deployment-capstone/README.md#reading-list) for complete bibliography.

### Tools & Frameworks
- **Transformers:** Hugging Face
- **Vector Search:** FAISS, Milvus, Pinecone
- **Agents:** LangChain, LlamaIndex
- **Evaluation:** LangSmith, Weights & Biases

## 🤝 Contributing

This is a course repository, but improvements are welcome:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests and linters
5. Submit a pull request

## 📄 License

[Specify your license here]

## 🙏 Acknowledgments

Course materials synthesized from:
- Original Notion course: "Generative AI Crash Course (For a PhD Statistician)"
- Research papers from OpenAI, Anthropic, Meta, Google
- Open-source community contributions

---

**Ready to start?** Jump to [Day 1](lessons/day-01-what-genai-actually-is/) and begin building.
