# 🧭 ResearchPilot – AI-Powered Document Research Assistant

> **"Your Intelligent Research Companion"**  
> A production-minded Retrieval-Augmented Generation (RAG) system built with **Python 3.11+**, **Streamlit**, **PyPDF**, **Sentence Transformers**, **ChromaDB**, and **Google Gemini LLM**.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Vector Store - ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-purple.svg)](https://www.trychroma.com/)
[![LLM - Google Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-orange.svg)](https://ai.google.dev/)
[![Streamlit UI](https://img.shields.io/badge/UI-Streamlit-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 1. Project Overview & Problem Statement

### The Problem
Large Language Models (LLMs) are extraordinarily capable at reasoning and synthesis, but they suffer from two critical limitations in research and enterprise workflows:
1. **Parametric Knowledge Cut-offs & Domain Blindspots:** Standard LLMs do not know about proprietary internal documents, fresh research publications, or specific PDFs uploaded by a user.
2. **Hallucinations:** When asked about niche or unfamiliar topics, LLMs tend to generate plausible-sounding but factually ungrounded claims with fabricated citations.

### The Solution: ResearchPilot
**ResearchPilot** addresses this gap by implementing an end-to-end, transparent **Retrieval-Augmented Generation (RAG)** architecture. Instead of relying solely on the LLM's parametric weights, ResearchPilot:
- Ingests multi-page PDF documents page by page.
- Splits text into semantic chunks with a configurable sliding-window overlap.
- Converts chunks into high-dimensional vector embeddings using **Sentence Transformers (`all-MiniLM-L6-v2`)**.
- Stores and indexes vectors in a **persistent local ChromaDB** instance.
- Conducts **cosine semantic search** when a user asks a question, enforcing similarity thresholds to filter out weak matches.
- Supplies only the verified retrieved passages into a strict grounding prompt sent to **Google Gemini**.
- Generates transparent answers accompanied by **exact document citations, page numbers, and verifiable passages**.

---

## 2. Key Features

- **Multi-Document PDF Ingestion:** Upload multiple PDFs simultaneously with validation against file size limits and corrupted formats.
- **Page-Level Provenance:** Preserves exact page numbers throughout text extraction and chunking.
- **Scanned & Empty PDF Safeguards:** Automatically detects non-extractable or rasterized PDFs and alerts the user that OCR is required.
- **Configurable Sliding-Window Chunking:** Customize chunk sizes (~500 characters) and overlap (~100 characters) to prevent context slicing.
- **Persistent ChromaDB Vector Store:** Embeddings survive application restarts and are stored locally in `data/chroma_db/`.
- **Duplicate Detection & Isolated Deletion:** Prevents duplicate embeddings and allows single-document deletion without affecting other collections.
- **Anti-Hallucination Grounding Prompt:** Gemini is instructed to refuse ungrounded questions and strictly cite document names and pages.
- **Verified Source Citations:** Every response displays expandable citation cards showing the document name, page, relevance score, and raw passage.
- **Multi-Session Conversation Management:** Switch between chat sessions, retain conversation context, or clear chats on demand.
- **Document Query Scoping:** Query across the entire database or filter queries to specific selected documents.
- **Automated RAG Evaluation Suite:** Measures quantitative Information Retrieval metrics (**Precision@K**, **Recall@K**, **Mean Reciprocal Rank (MRR)**, and latency) against benchmark datasets.
- **Modern SaaS Dashboard:** Clean, professional interface with light themes, subtle blue & violet accents, and interactive tabs.

---

## 3. Technology Stack

| Layer | Component | Technical Justification |
| :--- | :--- | :--- |
| **Language** | Python 3.11+ | Modern typing, high performance, and broad ML ecosystem support. |
| **User Interface** | Streamlit | Rapid interactive prototyping with clean state management and responsive widgets. |
| **PDF Extraction** | PyPDF | Lightweight, pure-Python PDF reader that preserves page boundaries without external binaries. |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`) | Compact (384-dim), fast, and reliable dense vector representations. |
| **Vector DB** | ChromaDB | Persistent on-disk vector database using HNSW indexing for rapid cosine similarity queries. |
| **LLM Provider** | Google Gemini (`gemini-1.5-flash`, `gemini-1.5-pro`) | High-speed, large-context reasoning with strict instruction-following capabilities. |
| **Configuration** | `python-dotenv` | Clean 12-factor application configuration isolating API credentials from code. |

---

## 4. System Architecture & RAG Workflow

```mermaid
flowchart TD
    subgraph INGESTION["1. Document Ingestion Pipeline"]
        A["Uploaded PDF Documents"] --> B["PyPDF Page Extraction"]
        B --> C["Validation & Scanned PDF Detection"]
        C --> D["Sliding Window Text Chunker<br>(500 chars, 100 overlap)"]
        D --> E["Sentence Transformers<br>(all-MiniLM-L6-v2)"]
        E --> F[("Persistent ChromaDB<br>(data/chroma_db)")]
    end

    subgraph RETRIEVAL["2. Semantic Retrieval Pipeline"]
        G["User Question"] --> H["Query Embedding Generation"]
        H --> I["HNSW Cosine Search in ChromaDB"]
        F -.-> I
        I --> J["Top-K Candidate Retrieval"]
        J --> K{"Similarity Score Threshold<br>(score >= 0.35?)"}
        K -- "No" --> L["Polite Refusal: Insufficient Context"]
        K -- "Yes" --> M["Structured Context Assembly<br>[Doc, Page, Passage]"]
    end

    subgraph GENERATION["3. Grounded Answer Synthesis"]
        M --> N["Gemini Prompt Construction<br>(Strict Anti-Hallucination Instructions)"]
        N --> O["Google Gemini LLM<br>(gemini-1.5-flash / pro)"]
        O --> P["Synthesized Answer"]
        P --> Q["Interactive UI with Verified Citations & Expandable Passages"]
    end
```

---

## 5. Technical Concepts Explained (Interview Guide)

### What are Embeddings and Why are They Required for Semantic Search?
- **Lexical vs Semantic Search:** Traditional search engines rely on keyword matching (e.g., BM25, TF-IDF). If a document says *"The company's quarterly revenue surged"* and the user asks *"Was the firm profitable?"*, lexical search often fails because the exact words do not overlap.
- **Dense Vector Representations:** Sentence Transformers convert sentences into dense numerical vectors (e.g. 384 floating-point numbers). Concepts with similar contextual meanings map to vectors located geometrically close to one another in this high-dimensional hyperspace.
- **Cosine Proximity:** When vectors are normalized to unit length, the dot product between two vectors equals their cosine similarity ($\cos(\theta) = \mathbf{A} \cdot \mathbf{B}$). Values near 1.0 indicate high semantic alignment.

### Why is Text Chunking and Overlap Necessary?
1. **Information Dilution:** Embedding a 40-page document into a single vector averages out all fine-grained facts into a vague representation. Smaller chunks preserve precise facts.
2. **Context Window Limits:** Embedding models and LLMs operate on finite token budgets. Chunks allow us to retrieve only the top 3-5 relevant paragraphs rather than feeding hundreds of pages.
3. **Boundary Continuity:** Fixed-size chunking can sever a sentence in half, splitting a critical subject from its predicate. A sliding overlap (e.g., 100 characters) ensures that context spanning chunk boundaries is preserved in at least one chunk.

### Why Persistent ChromaDB?
ChromaDB utilizes an embedded **HNSW (Hierarchical Navigable Small World)** graph index to execute approximate nearest neighbor search in sub-millisecond times. Using persistent storage (`chromadb.PersistentClient`) ensures that once documents are processed and indexed, embeddings survive application restarts without wasting time or compute re-embedding files.

---

## 6. Project Structure

```text
ResearchPilot/
│
├── app.py                      # Main Streamlit web application entrypoint
├── config.py                   # Centralized configuration and environment settings
├── requirements.txt            # Python dependencies
├── README.md                   # Comprehensive documentation and technical guide
├── .env.example                # Template for environment variables
├── .gitignore                  # Git ignore rules for secrets and temporary files
│
├── core/                       # Core modular RAG pipeline
│   ├── __init__.py
│   ├── pdf_processor.py        # PyPDF text extraction, page tracking, validation
│   ├── text_chunker.py         # Boundary-aware sliding-window chunking
│   ├── embedding_manager.py    # Sentence Transformers / ONNX embedding generator
│   ├── vector_store.py         # Persistent ChromaDB client and CRUD operations
│   ├── retriever.py            # Cosine semantic retrieval & threshold filtering
│   ├── llm_service.py          # Google Gemini SDK integration & grounding prompts
│   └── rag_pipeline.py         # Unified orchestrator coordinating all layers
│
├── components/                 # Streamlit UI visual components
│   ├── __init__.py
│   ├── sidebar.py              # Branding, conversation list, settings, document manager
│   ├── upload_section.py       # Hero onboarding banner, multi-file uploader
│   ├── chat_interface.py       # Conversational chat view & input box
│   ├── source_display.py       # Verified citation cards with expandable passages
│   └── analytics.py            # Diagnostic retrieval viewer & benchmark runner
│
├── evaluation/                 # RAG Evaluation Suite
│   ├── __init__.py
│   ├── test_dataset.json       # Benchmark questions with ground-truth docs and pages
│   ├── metrics.py              # Precision@K, Recall@K, MRR implementations
│   └── evaluate_retrieval.py   # Automated evaluation script
│
├── scripts/                    # Helper and generator scripts
│   └── generate_sample_pdf.py  # Generates compliant sample PDF primer
│
├── data/
│   ├── documents/              # Local storage for raw PDF documents
│   └── chroma_db/              # Persistent ChromaDB vector database files
│
└── tests/                      # Automated unit and integration tests
    ├── __init__.py
    ├── test_pdf_processor.py   # Tests for validation, page extraction, corruption
    ├── test_chunker.py         # Tests for sliding window, overlap, boundary handling
    ├── test_retriever.py       # Tests for score filtering and threshold logic
    └── test_rag_pipeline.py    # Tests for end-to-end RAG workflows
```

---

## 7. Installation & Setup Instructions

### Prerequisites
- Python 3.11, 3.12, 3.13, or 3.14
- Git

### Step 1: Clone the Repository
```bash
git clone https://github.com/your-username/ResearchPilot.git
cd ResearchPilot
```

### Step 2: Create and Activate a Virtual Environment
On Windows (PowerShell):
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
On macOS / Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Open `.env` and set your Google Gemini API key:
```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL_NAME=gemini-1.5-flash
```

> **How to get a free Gemini API Key:**
> 1. Visit [Google AI Studio](https://aistudio.google.com/app/apikey).
> 2. Sign in with your Google account.
> 3. Click **Create API Key**.
> 4. Copy the key and paste it into `.env` (or directly into the ResearchPilot sidebar settings).

---

## 8. Running the Application

Launch the Streamlit dashboard:
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 9. Running Automated Tests & Evaluation

### Run Unit & Integration Tests
```bash
pytest tests/ -v
```

### Run Retrieval Quality Benchmark Script
```bash
python evaluation/evaluate_retrieval.py
```
This benchmarks retrieval against `evaluation/test_dataset.json` and outputs:
- **Mean Precision@4**
- **Mean Recall@4**
- **Mean Reciprocal Rank (MRR)**
- **Average Retrieval Latency (ms)**

You can also run this benchmark interactively inside the application under the **"📊 Evaluation & Analytics"** tab!

---

## 10. Sample Questions to Try

With the included `sample_rag_primer.pdf`:
1. *"What is the primary objective of Retrieval-Augmented Generation?"*
2. *"Why is text chunking with overlap necessary for vector databases?"*
3. *"How does sentence-transformers generate dense vector embeddings?"*
4. *"What happens when an uploaded PDF is a scanned image without digitized text?"*
5. *"Explain quantum entanglement in superconductors."* *(Notice how ResearchPilot correctly refuses to answer because this information does not exist in the uploaded documents!)*

---

## 11. Known Limitations & Future Improvements

### Current Limitations
- **No OCR for Scanned PDFs:** The current version detects scanned PDFs and warns the user, but does not extract text from pure bitmap images.
- **Text-Only Extraction:** Mathematical formulas and complex multi-column tables are extracted as raw text streams without layout preservation.
- **Local Single-Node ChromaDB:** Persistent ChromaDB runs on the local filesystem, meaning multi-instance cloud deployments require a shared persistent volume or a hosted vector DB (e.g., Pinecone/Qdrant/Weaviate).

### Future Improvements
1. **Multimodal RAG:** Integrate vision models (e.g. Gemini Vision) to process charts, diagrams, and figures inside PDFs.
2. **Hybrid Search (Sparse + Dense):** Combine BM25 lexical keyword matching with dense vector embeddings using Reciprocal Rank Fusion (RRF).
3. **Re-ranking Stage:** Implement a Cross-Encoder re-ranker (e.g. `bge-reranker-large`) after initial ChromaDB retrieval to improve top-1 accuracy.
4. **Agentic Query Transformation:** Automatically decompose multi-hop questions into sub-queries.

---

## 12. Deployment Guide

### Deploying to Streamlit Community Cloud
1. Push this repository to GitHub (ensure `.env` and `data/chroma_db` are excluded via `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and connect your repository.
3. In **App Settings > Secrets**, add your environment variables:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key"
   GEMINI_MODEL_NAME = "gemini-1.5-flash"
   ```
4. Click **Deploy**. Note that Streamlit Community Cloud resets local ephemeral disks on container restarts; for permanent persistence, connect an external managed vector database.
