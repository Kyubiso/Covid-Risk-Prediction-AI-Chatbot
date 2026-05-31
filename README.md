# COVID Epidemiological Risk Prediction System

Educational prototype for estimating COVID-related epidemiological risk using structured data, explainable machine learning, MCP tools, and an agent interface.

Planned retrieval layer: `ChromaDB` as the vector store for medical document search.

## Current Status

This repository currently contains the initial project skeleton aligned with the requirements from `docs/codex_initial_instructions/`.

Already prepared:

- target folder structure
- starter CLI files for training, prediction, explanation, RAG indexing, MCP server, and Streamlit UI
- relative-path utilities for local and UCloud execution
- dataset preparation script for the Kaggle Mexico COVID dataset
- `requirements.txt`, `.env.example`, and `.gitignore`

Not implemented yet:

- XGBoost training pipeline
- SHAP explanations
- FastMCP production tools
- LangGraph reasoning flow
- RAG indexing and retrieval with `ChromaDB`

## Architecture Overview

- `src/tools/` contains ML-facing scripts
- `src/rag/` contains document indexing and retrieval logic
- `src/agents/` contains the agent orchestration layer
- `src/app/` contains the Streamlit user interface
- `src/utils/` contains shared helpers, especially path handling
- `server.py` is the entry point for the MCP/FastMCP server
- `vector_store/` will store the local `ChromaDB` persistence files

## Folder Structure

```text
src/
  tools/
  rag/
  app/
  agents/
  utils/
docs/
  phase_logs/
  lesson_notes/
data/
knowledge_base/
trained_models/
vector_store/
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Recommended interpreter: Python `3.11`

## Command-Line Entry Points

Training placeholder:

```bash
python -m src.tools.train_model
```

Dataset preparation:

```bash
python -m src.tools.prepare_dataset
```

Clinical variant with `PNEUMONIA` kept as a feature:

```bash
python -m src.tools.prepare_dataset --include-pneumonia
```

RAG index placeholder:

```bash
python -m src.rag.build_index
```

MCP server placeholder:

```bash
python server.py
```

Streamlit UI placeholder:

```bash
streamlit run src/app/streamlit_app.py
```

## UCloud Notes

- The project uses relative paths only.
- Large datasets, trained models, and vector stores are kept out of Git.
- The planned vector store is `ChromaDB`, persisted locally inside `vector_store/`.
- Before full deployment, UCloud still needs Python dependencies installed and access to the selected Ollama model.
