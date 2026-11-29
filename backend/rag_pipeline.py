"""
Core RAG pipeline modeled after pdf_loader.ipynb:
1. Document Ingestion (PyPDFLoader + RecursiveCharacterTextSplitter)
2. Embedding Generation (SentenceTransformer: all-MiniLM-L6-v2)
3. Vector Store Management (ChromaDB PersistentClient)
4. Semantic Retrieval (RAGRetriever)
5. Grounded Answer Generation (GroqLLM via LangChain ChatGroq)
"""

import os
import uuid
from pathlib import Path
from typing import Any, Dict, List

import chromadb
import numpy as np
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


# ---------------------------------------------------------------------------
# 1. PDF Loading & Chunking
# ---------------------------------------------------------------------------

def process_all_pdfs(pdf_directory: str) -> List[Any]:
    """Process all PDF files in a directory recursively."""
    all_documents: List[Any] = []
    pdf_dir = Path(pdf_directory)

    if not pdf_dir.exists():
        print(f"Directory does not exist: {pdf_directory}")
        return all_documents

    pdf_files = list(pdf_dir.glob("**/*.pdf"))
    print(f"Found {len(pdf_files)} PDF files to process")

    for pdf_file in pdf_files:
        print(f"Processing: {pdf_file.name}")
        try:
            loader = PyPDFLoader(str(pdf_file))
            documents = loader.load()

            for doc in documents:
                doc.metadata["source_file"] = pdf_file.name
                doc.metadata["file_type"] = "pdf"

            all_documents.extend(documents)
            print(f"  Loaded {len(documents)} pages")
        except Exception as e:
            print(f"  Error loading {pdf_file.name}: {e}")

    print(f"Total documents loaded: {len(all_documents)}")
    return all_documents


def split_documents(
    documents: List[Any],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Any]:
    """Split documents into smaller chunks for better RAG performance."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    split_docs = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(split_docs)} chunks")
    return split_docs


# ---------------------------------------------------------------------------
# 2. Embedding Manager
# ---------------------------------------------------------------------------

class EmbeddingManager:
    """Handles document embedding generation using lightweight ONNX all-MiniLM-L6-v2."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model: ONNXMiniLM_L6_V2 = self._load_model()

    def _load_model(self) -> ONNXMiniLM_L6_V2:
        """Load the ONNX all-MiniLM-L6-v2 embedding model."""
        print(f"Loading ONNX embedding model: {self.model_name}")
        model = ONNXMiniLM_L6_V2()
        print("ONNX embedding model loaded successfully (384-dim).")
        return model

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts in small batches."""
        if not texts:
            return np.array([])
        all_embeddings: List[Any] = []
        batch_size = 32
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            all_embeddings.extend(self.model(batch))
        return np.asarray(all_embeddings, dtype=np.float32)


# ---------------------------------------------------------------------------
# 3. Vector Store (ChromaDB)
# ---------------------------------------------------------------------------

class VectorStore:
    """Manages document embeddings in a ChromaDB vector store."""

    def __init__(
        self,
        collection_name: str = "pdf_documents",
        persist_directory: str = "./data/vector_store",
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "description": "PDF document embeddings for RAG",
            },
        )
        print(
            f"Vector store initialized. Collection: {self.collection_name} "
            f"(existing chunks: {self.collection.count()})"
        )

    def clear(self):
        """Reset the collection so re-ingestion does not duplicate chunks."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "description": "PDF document embeddings for RAG",
            },
        )

    def add_documents(self, documents: List[Any], embeddings: np.ndarray):
        """Add documents and their embeddings to the vector store."""
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")
        if not documents:
            return

        ids = []
        metadatas = []
        documents_text = []
        embeddings_list = []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            ids.append(f"doc_{uuid.uuid4().hex[:8]}_{i}")

            metadata = dict(doc.metadata)
            metadata["doc_index"] = i
            metadata["content_length"] = len(doc.page_content)
            metadatas.append(metadata)

            documents_text.append(doc.page_content)
            embeddings_list.append(embedding.tolist())

        # ChromaDB accepts batches cleanly; chunking at 500 avoids large-payload limits
        batch_size = 500
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self.collection.add(
                ids=ids[start:end],
                embeddings=embeddings_list[start:end],
                # pyrefly: ignore[bad-argument-type]
                metadatas=metadatas[start:end],
                documents=documents_text[start:end],
            )

        print(
            f"Added {len(documents)} chunks. "
            f"Total chunks in collection: {self.collection.count()}"
        )


# ---------------------------------------------------------------------------
# 4. Retriever
# ---------------------------------------------------------------------------

class RAGRetriever:
    """Handles query-based semantic retrieval from the vector store."""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant document chunks for a query."""
        total_docs = self.vector_store.collection.count()
        if total_docs == 0:
            return []

        query_embedding = self.embedding_manager.generate_embeddings([query])[0]
        n_results = min(top_k, total_docs)

        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
        )

        retrieved_docs: List[Dict[str, Any]] = []
        if (
            results["documents"]
            and results["documents"][0]
            and results["metadatas"]
            and results["distances"]
        ):
            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]
            ids = results["ids"][0]

            for i, (doc_id, document, metadata, distance) in enumerate(
                zip(ids, documents, metadatas, distances)
            ):
                similarity_score = 1.0 - float(distance)
                if similarity_score >= score_threshold:
                    retrieved_docs.append(
                        {
                            "id": doc_id,
                            "content": document,
                            "metadata": metadata,
                            "similarity_score": round(similarity_score, 4),
                            "distance": round(float(distance), 4),
                            "rank": i + 1,
                        }
                    )

        return retrieved_docs


# ---------------------------------------------------------------------------
# 5. Groq LLM & Grounded RAG Pipeline
# ---------------------------------------------------------------------------

class GroqLLM:
    """Wrapper around LangChain ChatGroq for grounded, anti-hallucination answers."""

    def __init__(self, model_name: str | None = None, api_key: str | None = None):
        self.model_name = model_name or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        self.api_key = api_key or os.getenv("GROQ_API_KEY")

        if not self.api_key:
            raise ValueError(
                "Groq API key is required. Set GROQ_API_KEY in backend/.env."
            )

        self.llm = ChatGroq(
            groq_api_key=self.api_key,
            model_name=self.model_name,
            temperature=0.1,
            max_tokens=4096,
        )

    def generate_response(self, query: str, context: str) -> str:
        """Generate a context-grounded response without hallucinating."""
        prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template=(
                "You are a helpful AI assistant for IIT (ISM) campus rules, academic regulations, and placement policies.\n"
                "Answer the student's question using ONLY the provided context below.\n"
                "Rules:\n"
                "1. Synthesize all relevant facts from the context clearly and concisely, citing the source document and page number when helpful.\n"
                "2. Do NOT invent rules, numbers, dates, or policies that are not in the context.\n"
                "3. Only if the context has no relevant information at all to answer the question, say: "
                "\"The provided documents do not contain enough information to answer this question.\"\n\n"
                "Context:\n{context}\n\n"
                "Question: {question}\n\n"
                "Answer:"
            ),
        )

        formatted_prompt = prompt_template.format(context=context, question=query)
        response = self.llm.invoke([HumanMessage(content=formatted_prompt)])
        # pyrefly: ignore[bad-return]
        return response.content


def rag_advanced(
    query: str,
    retriever: RAGRetriever,
    llm: GroqLLM,
    top_k: int = 8,
    min_score: float = 0.15,
    return_context: bool = False,
) -> Dict[str, Any]:
    """Retrieve context from ChromaDB and generate a grounded answer with citations."""
    results = retriever.retrieve(query, top_k=top_k, score_threshold=min_score)
    if not results:
        return {
            "answer": (
                "No relevant context found in the indexed documents for your question. "
                "Please upload or ingest the relevant campus/placement PDFs first."
            ),
            "sources": [],
            "confidence": 0.0,
        }

    context_parts = []
    sources = []
    for doc in results:
        source_file = doc["metadata"].get("source_file", "unknown")
        page = doc["metadata"].get("page", "unknown")
        # PyPDFLoader pages are 0-indexed; display 1-indexed page numbers for users
        display_page = page + 1 if isinstance(page, int) else page

        context_parts.append(f"[{source_file}, Page {display_page}]\n{doc['content']}")
        sources.append(
            {
                "source": source_file,
                "page": display_page,
                "score": doc["similarity_score"],
                "preview": doc["content"][:280].strip() + "...",
            }
        )

    context = "\n\n---\n\n".join(context_parts)
    confidence = max(doc["similarity_score"] for doc in results)
    answer = llm.generate_response(query=query, context=context)

    output: Dict[str, Any] = {
        "answer": answer,
        "sources": sources,
        "confidence": round(confidence, 4),
    }
    if return_context:
        output["context"] = context
    return output
