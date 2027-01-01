# Advanced RAG.

A set of small, runnable Python scripts that show advanced Retrieval-Augmented Generation (RAG) techniques, one technique per script. Every script works on the same sample knowledge base (HR policies, a product guide, FAQs, finance data) so you can compare how each technique changes what gets retrieved and answered.

The chat model and the embeddings run locally through [Ollama](https://ollama.com).

## Techniques covered

| Folder | Script | What it shows |
|---|---|---|
| `src/advanced_chunking/` | `recursive_chunking.py` | Splitting on blank lines, then newlines, then sentences, then spaces |
| | `semantic_chunking.py` | Starting a new chunk where the meaning between neighbouring sentences changes (cosine similarity breakpoint) |
| | `structure_aware_chunking.py` | Using Markdown headings as section boundaries and labelling each chunk with its heading path |
| `src/hybrid_retrieval/` | `dense_retrieval.py` | Vector search with FAISS |
| | `sparse_retrieval.py` | Keyword search with BM25 |
| | `hybrid_retrieval.py` | Merging FAISS and BM25 results with Reciprocal Rank Fusion (RRF) |
| `src/multi_query_retrieval/` | `multi_query_retrieval.py` | Asking the LLM for 3 rephrasings of a question and searching with each |
| `src/hyde/` | `hyde_retrieval.py` | HyDE: generating a hypothetical answer passage and searching with it |
| `src/context_compression/` | `relevance.filtering.py` | Letting the LLM keep or drop each retrieved passage |
| | `llm_extraction.py` | Letting the LLM copy only the helpful sentences from each passage |
| `src/long_context_rag/` | `long_context_retrieval.py` | Retrieving more passages and keeping only what fits a token budget |
| | `context_ordering.py` | Reordering passages so the strongest ones sit at the start and end of the prompt (lost-in-the-middle) |

`notes.md` and `src/advanced_chunking/notes.md` explain the problem each technique solves, how it works, and its trade-offs.

## Tech stack

- Python
- LangChain (`langchain`, `langchain-core`, `langchain-community`, `langchain-text-splitters`, `langchain-ollama`)
- Ollama: `mistral` as the chat model, `nomic-embed-text` for embeddings
- FAISS (vector store) and `rank-bm25` (keyword search)
- `pypdf`, `docx2txt` for loading PDF and Word files
- `tiktoken`, `numpy`, `sentence-transformers`, `python-dotenv`

## Project structure

```
Advanced-RAG/
├── config.py            # Paths, model names, chunk sizes, top-k and other settings
├── llm_client.py        # Creates the Ollama chat model and embeddings
├── rag_utils.py         # Shared helpers: load documents, split, build FAISS, print results
├── notes.md             # Notes on long-context RAG
├── requirements.txt
├── data/
│   ├── documents/       # Sample knowledge base (.txt, .pdf, .docx, .csv)
│   └── metadata/
│       └── documents.json   # Title, department, year, category and source for each file
└── src/                 # One folder per technique (see the table above)
```

Every file in `data/documents/` needs an entry in `data/metadata/documents.json`. The loader merges that metadata into each document so retrieved results show where they came from.

## Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/adhil-pc/Advanced-RAG.git
   cd Advanced-RAG
   ```
2. Create a virtual environment and install the dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate      # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Install Ollama and pull the two models:
   ```bash
   ollama pull mistral
   ollama pull nomic-embed-text
   ```
4. Create a `.env` file in the project root with the address of your Ollama server:
   ```
   OLLAMA_BASE_URL=http://localhost:11434
   ```

## How to run

Run any technique from the project root, for example:

```bash
python src/hybrid_retrieval/hybrid_retrieval.py
python src/multi_query_retrieval/multi_query_retrieval.py
python src/long_context_rag/context_ordering.py
```

Each script loads the documents, builds an in-memory FAISS index, prints the retrieved passages with their metadata, and (for the LLM-based techniques) prints the model's answer.

## Settings

All tunable values are in `config.py`, including `CHUNK_SIZE` (800), `CHUNK_OVERLAP` (120), `TOP_K` (4), `RRF_K` (60), `LONG_CONTEXT_TOP_K` (8), `TOKEN_BUDGET` (2200) and `SIMILARITY_BREAKPOINT_PERCENTILE` (30).
