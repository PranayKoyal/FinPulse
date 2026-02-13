from __future__ import annotations

from pathlib import Path
from typing import List

import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

from rag_engine import RAGEngine


st.set_page_config(
    page_title="FinPulse-RAG",
    page_icon="📈",
    layout="wide",
)

UPLOAD_DIR = Path("uploaded_pdfs")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def init_state() -> None:
    if "rag_engine" not in st.session_state:
        st.session_state.rag_engine = RAGEngine()
    if "chat_history" not in st.session_state:
        st.session_state.chat_history: List[dict] = []
    if "vector_ready" not in st.session_state:
        try:
            st.session_state.rag_engine.load_vector_store()
            st.session_state.vector_ready = True
        except FileNotFoundError:
            st.session_state.vector_ready = False


def persist_uploaded_files(files: List[UploadedFile]) -> List[Path]:
    saved_paths: List[Path] = []
    for file in files:
        file_path = UPLOAD_DIR / file.name
        with open(file_path, "wb") as buffer:
            buffer.write(file.getbuffer())
        saved_paths.append(file_path)
    return saved_paths


def sidebar() -> List[Path]:
    st.sidebar.header("Ingestion Controls")
    uploaded_files = st.sidebar.file_uploader(
        "Upload Mutual Fund factsheets (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
        help="Add PDFs from Nippon India, Tata Mutual Fund, etc.",
    )

    saved_paths: List[Path] = []
    if st.sidebar.button("Build Database", type="primary"):
        if not uploaded_files:
            st.sidebar.warning("Please upload at least one PDF before building.")
        else:
            saved_paths = persist_uploaded_files(uploaded_files)
            with st.spinner("Embedding documents with LangChain + Chroma..."):
                st.session_state.rag_engine.build_vector_store(saved_paths, reset=True)
                st.session_state.vector_ready = True
            st.sidebar.success("Knowledge base updated!")
    return saved_paths


def render_chat():
    st.title("FinPulse-RAG: Mutual Fund Intelligence")
    st.caption(
        "Upload latest factsheets, build a Chroma vector database, and interrogate the data with a local Ollama LLM."
    )

    if not st.session_state.vector_ready:
        st.info(
            "No knowledge base detected. Upload PDFs in the sidebar and click **Build Database** to get started."
        )

    for exchange in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(exchange["question"])
        with st.chat_message("assistant"):
            st.markdown(exchange["answer"])
            sources = exchange.get("sources", [])
            if sources:
                with st.expander("Source documents"):
                    for idx, doc in enumerate(sources, start=1):
                        metadata = doc.metadata or {}
                        file_name = metadata.get("file_name") or Path(
                            metadata.get("source", "document.pdf")
                        ).name
                        page = metadata.get("page", "?")
                        preview = doc.page_content[:600].strip().replace("\n", " ")
                        st.markdown(f"**{idx}. {file_name} — Page {page}**")
                        st.write(f"{preview}...")

    prompt = st.chat_input("Ask about CAGR, holdings, expense ratio, etc.")
    if prompt:
        if not st.session_state.vector_ready:
            st.warning("Build the database first to enable retrieval.")
            return
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Crunching numbers like a NISM analyst..."):
                response = st.session_state.rag_engine.ask(prompt)
            st.markdown(response["result"])
            sources = response.get("source_documents", [])
            if sources:
                with st.expander("Source documents"):
                    for idx, doc in enumerate(sources, start=1):
                        metadata = doc.metadata or {}
                        file_name = metadata.get("file_name") or Path(
                            metadata.get("source", "document.pdf")
                        ).name
                        page = metadata.get("page", "?")
                        preview = doc.page_content[:600].strip().replace("\n", " ")
                        st.markdown(f"**{idx}. {file_name} — Page {page}**")
                        st.write(f"{preview}...")
        st.session_state.chat_history.append(
            {
                "question": prompt,
                "answer": response["result"],
                "sources": sources,
            }
        )


def main():
    init_state()
    sidebar()
    render_chat()


if __name__ == "__main__":
    main()
