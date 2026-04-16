# Local RAG: Semantic Q&A Over Your Notes

- A fully **free, local, offline Retrieval-Augmented Generation (RAG) pipeline** for personal notes.
- Supports **Markdown, Text, PDF, and Word** files. Built with **Python**, **FAISS**, and **BGE embeddings**, optimized for CPU and small laptops.

---

## Features

- Ingest local documents (`.txt`, `.md`, `.pdf`, `.docx`)
- Paragraph-aware **chunking with overlap** for better retrieval
- Semantic search using **FAISS** (auto-selects flat or IVFPQ based on dataset size)
- **Cross-encoder reranking** for improved relevance
- Ask questions using a **local LLM** (Mistral 7B Instruct GGUF): no API keys
- **Streaming Gradio UI** with chat history, source viewer, and ingestion panel
- CLI interface for power users
- 100% offline after first model download

---

## Key Engineering Decisions

**FAISS index auto-selection**
- Below ~3,900 chunks, IVFPQ underperforms flat search: the quantization overhead costs more than it saves at small scale.
- The system detects dataset size on ingest and selects the appropriate index automatically.

**Two-stage retrieval**
- FAISS retrieves the top-50 candidate chunks by vector similarity.
- A cross-encoder reranker then rescores each chunk against the actual question in context: not just as embeddings.
- The top-5 reranked results measurably outperform raw FAISS top-5 on ambiguous queries, at the cost of ~1-2s additional latency on CPU.

**Paragraph-aware chunking**
- Chunks respect paragraph boundaries and include overlap between adjacent chunks.
- This prevents context from being cut mid-sentence and improves retrieval quality on longer passages.

## Why Not Just Use LangChain or LlamaIndex?
- LangChain and LlamaIndex are excellent frameworks, but they hide the details: you chain components together without necessarily understanding what each one does. 
- This project was built from scratch deliberately: each component (chunking, embedding, FAISS indexing, reranking, prompt construction) is implemented individually so the full pipeline is transparent and debuggable. 
- There are no hidden defaults, no black-box retrieval methods, and no framework doing things behind the scenes. Everything is clear. If something goes wrong, you can trace the exact step in the pipeline where it failed.

*Streaming answer with source chunks shown below: ask, then see exactly which documents it used*
![Gradio UI: Q&A with source chunks](LocalRag.png)

## Project Structure

```
local-rag/
├── app.py              # Gradio web UI
├── main.py             # CLI interface: ingest, search, ask
├── config.py           # Configuration: chunk size, model names, top-k
├── embed.py            # BGE embedding utilities
├── ingest.py           # Document ingestion + FAISS indexing
├── search.py           # Semantic search over FAISS index
├── rerank.py           # Cross-encoder reranking
├── rag.py              # RAG pipeline: search + rerank + LLM
├── llm.py              # LLM generation (Mistral 7B via llama-cpp-python)
├── utils/
│ ├── __init__.py
│ ├── chunking.py       # Paragraph-aware chunking with overlap
│ └── text_clean.py     # Text normalization
├── loaders/
│ ├── __init__.py
│ ├── base.py
│ ├── text_loader.py    # .txt with encoding fallback
│ ├── markdown_loader.py
│ ├── pdf_loader.py
│ └── docx_loader.py    # Extracts paragraphs + tables
├── models/             # Place your GGUF model here
├── data/
│ └── notes/            # Place your documents here
├── index/              # FAISS index + metadata (auto-created on ingest)
└── requirements.txt
```

---

## Requirements

- **Python 3.11** (3.13 has compatibility issues with several dependencies)
- Windows / Linux / macOS
- ~6GB RAM minimum (16GB recommended for comfortable use)

---

## Installation

### 1. Clone the repo

```bash
git clone https://github.com/rampalliprakhar/Local-RAG.git
cd local-rag
```

2. Create Python 3.11 virtual environment
```bash
py -3.11 -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux/macOS
```

Verify:
```bash
python --version   # Should print Python 3.11.x
```
- Windows note: Use python after activating the venv, not py. The py launcher always points to the system default Python, not the venv.

3. Install llama-cpp-python (pre-built binary)
llama-cpp-python is a C++ extension. Use the pre-built CPU wheel to avoid needing a compiler:
```bash
pip install llama-cpp-python --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

4. Install remaining dependencies
```bash
pip install -r requirements.txt
```

5. Download the LLM model:
- Download a GGUF model and place it in the models folder.
- **Recommended**: Mistral 7B Instruct v0.2 Q4_K_M
- Expected path:
```bash
models/mistral-7b-instruct-v0.2.Q4_K_M.gguf
```
- If your filename differs, update model_path in llm.py.


## Usage
### Option A: Gradio Web UI
```bash
python app.py
```
- Opens at http://127.0.0.1:7860. Two tabs:

- Ask: type a question, get a streamed answer with source chunks shown below
- Ingest: enter a folder path and index your documents
- The Top K slider in the sidebar controls how many source chunks are used per answer.

### Option B - CLI:

1. Ingest documents
```bash
python main.py ingest data/notes
```
- Walks through your folder recursively
- Extracts text from .txt, .md, .pdf, .docx
- Performs smart chunking
- Embeds text with BGE-small
- Builds FAISS IVFPQ index
- Saves metadata and index in index/

2. Semantic Search
```bash
python main.py search "your query here"
```
- Returns top 5 matching chunks from your notes

3. Ask a question over notes (RAG)
```bash
python main.py ask "Explain the key points of Sorting?"
```
- Retrieves relevant chunks
- Optionally reranks them
- Passes context to local LLM
- Returns answer

## Configuration

Edit config.py to adjust:
```bash
CHUNK_SIZE = 400                        # words per chunk
CHUNK_OVERLAP = 80                      # overlap between chunks
TOP_K_RETRIEVE = 50                     # candidate chunks to fetch from FAISS
TOP_K_FINAL = 5                         # top chunks after rerank
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
```

## Supported File Types

| Format	|   Library	        |   Notes                                       |
|-----------|-------------------|-----------------------------------------------|
| .txt	    |   built-in	    |   Cleaned whitespace                          |
| .md       |   markdown + bs4	|   Strips formatting                           |
| .pdf	    |   pdfplumber	    |   Handles paragraphs, removes headers/footers |
| .docx	    |   python-docx	    |   Extracts paragraphs                         |

- All libraries are free and local: no APIs needed.

## Performance Notes:
- First run is slow: the LLM (~4GB) is loaded into RAM once and cached for the session. Subsequent questions are faster.
- Generation speed: ~5–10 tokens/second on CPU
- Reduce TOP_K_FINAL to 3 in config.py for faster answers
- Reduce batch_size in embed.py if RAM is limited during ingestion
- FAISS automatically uses a flat index for small datasets (<3900 chunks) and IVFPQ for large ones

## Hardware Notes
- Tested on HP Envy x360, 16GB RAM
- Works fully offline after initial model/embedding downloads
- BGE-small embedding model: ~130MB
- Mistral 7B Q4_K_M: ~4GB RAM

## License
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

## Tips & Best Practices
- Keep notes in data/notes/ organized by topic
- Chunking helps improve retrieval quality
- Incremental indexing can be added later
- Reranker improves relevance but increases CPU usage
- LLM answer quality depends on context length and chunking
