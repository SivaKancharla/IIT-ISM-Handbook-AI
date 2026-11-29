# IIT (ISM) Handbook & Placement Policy AI (RAG)

An AI-powered Knowledge Base Retrieval (RAG) application built with **Python, FastAPI, LangChain, ChromaDB, Groq API, and React.js** to answer student queries regarding campus rules and placement policies with zero hallucinations.

## Architecture

1. **Document Ingestion Pipeline (`backend/rag_pipeline.py`)**:
   - `process_all_pdfs`: Loads institutional PDFs using LangChain's `PyPDFLoader`.
   - `split_documents`: Splits pages into overlapping chunks (`chunk_size=1000`, `chunk_overlap=200`) using `RecursiveCharacterTextSplitter`.
   - `EmbeddingManager`: Generates 384-dimensional dense embeddings using `all-MiniLM-L6-v2` (`SentenceTransformer`).
   - `VectorStore`: Persists chunks and embeddings in **ChromaDB** (`cosine` similarity).
   - `RAGRetriever` & `GroqLLM`: Retrieves top-k relevant chunks and generates strictly context-grounded answers with page-level citations via **Groq** (`ChatGroq`).

2. **FastAPI Backend (`backend/main.py`)**:
   - `GET /api/health` – Health and Groq configuration check
   - `GET /api/status` – Indexed chunk count and loaded PDFs
   - `POST /api/upload` – Upload PDFs and trigger ingestion
   - `POST /api/ingest` – Re-index PDFs in `backend/data/`
   - `POST /api/query` – Semantic retrieval + grounded LLM answer + citations

3. **React.js Frontend (`frontend/`)**:
   - Clean chat interface with PDF upload, re-indexing, sample questions, confidence scores, and expandable source citations.

## Local Setup

### 1. Backend
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
cp .env.example .env     # Add your GROQ_API_KEY
uvicorn main:app --reload
```

### 2. Frontend
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.
