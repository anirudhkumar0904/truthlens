# 🔍 HalluciNet — RAG Hallucination Detector

Upload any PDF, ask questions about it, and every claim in the AI's answer gets **fact-checked against the actual document** — flagged as ✅ Supported, ⚠️ Partial, or ❌ Hallucinated.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-orange)

## Why This Exists

Every company using LLMs has a hallucination problem. HalluciNet is a working system that catches it — it uploads any PDF, answers questions using RAG, and **verifies every single claim** against the source. Think of it as a fact-checker for AI.

## Architecture

```
PDF Upload
    │
    ▼
┌─────────────┐
│  Extractor   │  PyPDF2 — page-by-page text extraction
└──────┬──────┘
       ▼
┌─────────────┐
│   Chunker    │  500-word overlapping chunks
└──────┬──────┘
       ▼
┌─────────────┐
│ Vector Store │  sentence-transformers → ChromaDB embeddings
└──────┬──────┘
       ▼
   User asks a question
       │
       ▼
┌─────────────┐
│  Retriever   │  Top-k semantic search from ChromaDB
└──────┬──────┘
       ▼
┌─────────────┐
│  LLM #1     │  Generates answer grounded in retrieved chunks
│ (Generator)  │
└──────┬──────┘
       ▼
┌─────────────┐
│  LLM #2     │  Breaks answer into claims, checks each against
│(Fact-Checker)│  source chunks → SUPPORTED / PARTIAL / HALLUCINATED
└──────┬──────┘
       ▼
   Trust Score + Claim-by-Claim Verdicts
```

## Quick Start

### Option A: Ollama (Free, Local — Recommended)

```bash
# 1. Install Ollama (https://ollama.ai)
ollama pull llama3.1

# 2. Clone and install
git clone https://github.com/YOUR_USERNAME/HalluciNet.git
cd HalluciNet
pip install -r requirements.txt

# 3. Run
streamlit run app.py
```

### Option B: OpenAI API

```bash
# 1. Clone and install
git clone https://github.com/YOUR_USERNAME/HalluciNet.git
cd HalluciNet
pip install -r requirements.txt

# 2. Run with OpenAI
HalluciNet_PROVIDER=openai OPENAI_API_KEY=sk-... streamlit run app.py
```

The app opens at `http://localhost:8501`. Upload a PDF and start asking questions.

## Project Structure

```
HalluciNet/
├── app.py                    # Streamlit UI
├── pipeline/
│   ├── __init__.py           # Package exports
│   ├── extractor.py          # PDF → text (PyPDF2)
│   ├── chunker.py            # Text → overlapping chunks
│   ├── vectorstore.py        # ChromaDB + sentence-transformers
│   ├── generator.py          # LLM #1 — answer generation
│   └── factchecker.py        # LLM #2 — claim verification
├── requirements.txt
└── README.md
```

## Configuration

All settings are available in the Streamlit sidebar:

| Setting | Default | Description |
|---------|---------|-------------|
| LLM Provider | ollama | `ollama` or `openai` |
| Model | llama3.1 | Any Ollama or OpenAI model |
| Chunk Size | 500 words | Size of text chunks for embedding |
| Chunk Overlap | 50 words | Overlap between consecutive chunks |
| Top-k | 5 | Number of chunks retrieved per query |

## How the Dual-LLM Architecture Works

The key insight: **don't let the model grade its own homework.**

- **LLM #1 (Generator)** receives retrieved chunks + user question and produces an answer. It's prompted to only use information from the provided context.

- **LLM #2 (Fact-Checker)** receives the answer + the same source chunks and acts as an independent verifier. It:
  1. Decomposes the answer into atomic claims
  2. Checks each claim against the source text
  3. Assigns a verdict: SUPPORTED / PARTIAL / HALLUCINATED
  4. Explains its reasoning

The **Trust Score** is computed as: `(supported × 1.0 + partial × 0.5) / total_claims`

## Tech Stack

| Component | Technology |
|-----------|-----------|
| PDF Parsing | PyPDF2 |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector Store | ChromaDB (in-memory) |
| LLM | Ollama (local) or OpenAI API |
| Frontend | Streamlit |

## Example

Upload a research paper about climate change and ask: *"What are the main findings?"*

| Claim | Verdict | Source |
|-------|---------|--------|
| "Global temperatures rose by 1.2°C" | ✅ SUPPORTED | Page 3 |
| "Sea levels rose by 20cm" | ⚠️ PARTIAL | Paper says 15-20cm |
| "50 million people were displaced" | ❌ HALLUCINATED | Not in document |

**Trust Score: 0.50**

## License

MIT
