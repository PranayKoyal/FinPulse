"""
Core Retrieval-Augmented Generation (RAG) utilities for FinPulse-RAG.

This module handles PDF ingestion, chunking, embedding generation, ChromaDB
storage, and question answering through a local Ollama LLM.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import List, Sequence

import chromadb
from chromadb.api.shared_system_client import SharedSystemClient
from chromadb.config import Settings as ChromaSettings
from PyPDF2 import PdfReader
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama


SYSTEM_PROMPT = """You are a NISM-certified Financial Research Analyst.
Answer the user's question ONLY using the provided context from the Mutual Fund factsheets.
If the answer is not in the document, say "Data not available in the provided report."
Do not guess or introduce external data.

Context:
{context}

Question: {question}
Answer (be concise and cite specific figures where applicable):
"""


class RAGEngine:
    """Encapsulates the full ingestion → retrieval → generation workflow."""

    def __init__(
        self,
        persist_directory: str | Path = "chroma_db",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        ollama_model: str = "phi3",
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.embedding_model = embedding_model
        self.ollama_model = ollama_model
        self._embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model)
        self._vector_store: Chroma | None = None

    # ------------------------------------------------------------------ #
    # Ingestion utilities
    # ------------------------------------------------------------------ #
    def _pdf_to_documents(self, pdf_path: Path) -> List[Document]:
        """Convert a single PDF into LangChain Document objects per page."""
        reader = PdfReader(str(pdf_path))
        docs: List[Document] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            cleaned_text = text.strip()
            if not cleaned_text:
                continue
            metadata = {
                "source": str(pdf_path),
                "page": idx,
                "file_name": pdf_path.name,
            }
            docs.append(Document(page_content=cleaned_text, metadata=metadata))
        return docs

    def _split_documents(self, documents: Sequence[Document]) -> List[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
            separators=["\n\n", "\n", " ", ""],
        )
        return splitter.split_documents(list(documents))

    # ------------------------------------------------------------------ #
    # Vector store management
    # ------------------------------------------------------------------ #
    def _clear_persistence(self) -> None:
        """Remove existing Chroma persistence, handling Windows file locks."""
        # Drop any cached vector store handles so files can close.
        self._vector_store = None
        SharedSystemClient.clear_system_cache()

        if not self.persist_directory.exists():
            return

        last_error: Exception | None = None
        for attempt in range(5):
            try:
                shutil.rmtree(self.persist_directory)
                return
            except PermissionError as exc:
                last_error = exc
                time.sleep(0.4 * (attempt + 1))

        # Final fallback: ask Chroma itself to reset (requires allow_reset flag).
        client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=ChromaSettings(allow_reset=True),
        )
        client.reset()

        # Retry deletion after reset to ensure directory is gone.
        shutil.rmtree(self.persist_directory, ignore_errors=True)

    def build_vector_store(
        self, pdf_paths: Sequence[str | Path], reset: bool = True
    ) -> Chroma:
        """
        Create (or refresh) the ChromaDB collection from the provided PDFs.

        Parameters
        ----------
        pdf_paths:
            Paths to mutual fund factsheet PDFs.
        reset:
            If True, delete any existing Chroma directory before rebuilding.
        """
        if reset:
            self._clear_persistence()

        raw_docs: List[Document] = []
        for pdf in pdf_paths:
            pdf_path = Path(pdf)
            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF not found: {pdf_path}")
            raw_docs.extend(self._pdf_to_documents(pdf_path))

        if not raw_docs:
            raise ValueError("No readable text found in the supplied PDFs.")

        chunked_docs = self._split_documents(raw_docs)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        client_settings = ChromaSettings(
            persist_directory=str(self.persist_directory),
            allow_reset=True,
            is_persistent=True,
        )
        self._vector_store = Chroma.from_documents(
            documents=chunked_docs,
            embedding=self._embeddings,
            persist_directory=str(self.persist_directory),
            client_settings=client_settings,
        )
        self._vector_store.persist()
        return self._vector_store

    def load_vector_store(self) -> Chroma:
        """Load an existing persisted ChromaDB collection."""
        if not self.persist_directory.exists():
            raise FileNotFoundError(
                "ChromaDB store not found. Build the database first."
            )
        client_settings = ChromaSettings(
            persist_directory=str(self.persist_directory),
            allow_reset=True,
            is_persistent=True,
        )
        self._vector_store = Chroma(
            persist_directory=str(self.persist_directory),
            embedding_function=self._embeddings,
            client_settings=client_settings,
        )
        return self._vector_store

    # ------------------------------------------------------------------ #
    # Retrieval and QA
    # ------------------------------------------------------------------ #
    def _get_vector_store(self) -> Chroma:
        if self._vector_store is None:
            return self.load_vector_store()
        return self._vector_store

    def _build_prompt(self) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_template(SYSTEM_PROMPT)

    def _format_context(self, documents: Sequence[Document]) -> str:
        """Join retrieved documents into a single context string."""
        sections: List[str] = []
        for doc in documents:
            metadata = doc.metadata or {}
            file_name = metadata.get("file_name") or Path(
                metadata.get("source", "document.pdf")
            ).name
            page = metadata.get("page", "?")
            header = f"[{file_name} — Page {page}]"
            sections.append(f"{header}\n{doc.page_content.strip()}")
        return "\n\n".join(sections)

    def ask(self, question: str, top_k: int = 4) -> dict:
        """
        Execute the RetrievalQA chain and return both answer and sources.

        Returns
        -------
        dict with keys:
            - `result`: str containing the LLM answer
            - `source_documents`: List[Document] backing the response
        """
        if not question.strip():
            raise ValueError("Question cannot be empty.")
        vector_store = self._get_vector_store()
        retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
        source_documents = retriever.invoke(question)
        if not source_documents:
            return {
                "result": "Data not available in the provided report.",
                "source_documents": [],
            }

        llm = ChatOllama(model=self.ollama_model, temperature=0)
        prompt = self._build_prompt()
        context_text = self._format_context(source_documents)
        messages = prompt.format_messages(context=context_text, question=question)
        response = llm.invoke(messages)
        answer = getattr(response, "content", str(response)).strip()
        return {"result": answer, "source_documents": source_documents}


__all__ = ["RAGEngine", "SYSTEM_PROMPT"]
