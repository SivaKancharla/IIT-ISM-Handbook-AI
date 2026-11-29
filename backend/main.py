"""
FastAPI server exposing the Campus Rules & Placement Policy RAG pipeline.
"""

import os
import shutil
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_pipeline import (
    EmbeddingManager,
    GroqLLM,
    RAGRetriever,
    VectorStore,
    process_all_pdfs,
    rag_advanced,
    split_documents,
)

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"

app = FastAPI(
    title="IIT (ISM) Handbook & Placement Policy RAG API",
    description="AI-powered Knowledge Base Retrieval API for campus rules and placement policies.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-initialized shared components
embedding_manager: Optional[EmbeddingManager] = None
vector_store: Optional[VectorStore] = None
rag_retriever: Optional[RAGRetriever] = None


def get_pipeline_components():
    """Initialize and return shared EmbeddingManager, VectorStore, and RAGRetriever."""
    global embedding_manager, vector_store, rag_retriever
    if embedding_manager is None:
        embedding_manager = EmbeddingManager(model_name="all-MiniLM-L6-v2")
    if vector_store is None:
        vector_store = VectorStore(
            collection_name="pdf_documents",
            persist_directory=str(VECTOR_STORE_DIR),
        )
    if rag_retriever is None:
        rag_retriever = RAGRetriever(vector_store, embedding_manager)
    return embedding_manager, vector_store, rag_retriever


def get_llm() -> GroqLLM:
    """Create a GroqLLM instance using GROQ_API_KEY from the environment."""
    try:
        return GroqLLM()
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, description="Student question")
    top_k: int = Field(default=8, ge=1, le=15)
    min_score: float = Field(default=0.15, ge=0.0, le=1.0)


class SourceItem(BaseModel):
    source: str
    page: int | str
    score: float
    preview: str


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceItem]
    confidence: float


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    return {
        "service": "IIT (ISM) Handbook & Placement Policy RAG API",
        "status": "ok",
        "docs": "/docs",
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "groq_configured": bool(os.getenv("GROQ_API_KEY")),
    }


@app.get("/api/status")
def get_status():
    """Return indexed chunk count and list of PDFs in backend/data/."""
    _, vs, _ = get_pipeline_components()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted([p.name for p in DATA_DIR.glob("**/*.pdf")])
    return {
        "pdf_files": pdf_files,
        "total_chunks": vs.collection.count(),
        "groq_configured": bool(os.getenv("GROQ_API_KEY")),
    }


@app.post("/api/ingest")
def ingest_pdfs(clear_existing: bool = True):
    """Ingest all PDFs in backend/data/ into ChromaDB."""
    em, vs, _ = get_pipeline_components()
    documents = process_all_pdfs(str(DATA_DIR))
    if not documents:
        raise HTTPException(
            status_code=400,
            detail="No PDF files found in backend/data/. Upload a PDF first.",
        )

    chunks = split_documents(documents, chunk_size=1000, chunk_overlap=200)
    texts = [doc.page_content for doc in chunks]
    embeddings = em.generate_embeddings(texts)

    if clear_existing:
        vs.clear()
    vs.add_documents(chunks, embeddings)

    return {
        "message": "PDFs ingested successfully",
        "pages_loaded": len(documents),
        "chunks_created": len(chunks),
        "total_chunks": vs.collection.count(),
    }


@app.post("/api/upload")
async def upload_pdfs(files: List[UploadFile] = File(...)):
    """Upload one or more PDF files into backend/data/ and re-ingest."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    saved_files = []

    for file in files:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Only PDF files are supported (got: {file.filename})",
            )
        dest_path = DATA_DIR / Path(file.filename).name
        with dest_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        saved_files.append(dest_path.name)

    ingest_result = ingest_pdfs(clear_existing=True)
    return {
        "uploaded_files": saved_files,
        **ingest_result,
    }


@app.post("/api/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    """Answer a student query using retrieved PDF chunks and Groq LLM."""
    _, vs, retriever = get_pipeline_components()
    if vs.collection.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="Knowledge base is empty. Please upload or ingest PDF documents first.",
        )

    llm = get_llm()
    result = rag_advanced(
        query=request.question,
        retriever=retriever,
        llm=llm,
        top_k=request.top_k,
        min_score=request.min_score,
    )
    return result
