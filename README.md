# FinPulse-RAG 📈  

Retrieval-Augmented Generation (RAG) app for answering questions about Mutual Fund fact sheets.  
Built with LangChain, ChromaDB, HuggingFace embeddings, and an Ollama-hosted LLM (Phi-3 or Mistral).

---

## 🚀 What This Project Does

- **Uploads PDF fact sheets** using a Streamlit UI.
- **Chunks content** with RecursiveCharacterTextSplitter (chunk_size=1000, overlap=150).
- **Stores embeddings** locally in ChromaDB using `all-MiniLM-L6-v2`.
- **Interrogates factsheets** via a RetrievalQA chain and local Ollama LLMs.
- **Shows transparency** with snippets of source documents used to generate answers.

---

## 🧠 System Prompt
The LLM is instructed to act as a *NISM-certified Financial Research Analyst*, never hallucinate, and respond strictly based on fact sheet data.  
If the answer isn’t in the PDF: **“Data not available in the provided report.”**

---

## 💻 Tech Stack Overview

| Layer          | Tooling                                    |
|----------------|--------------------------------------------|
| Chunking       | LangChain + RecursiveCharacterTextSplitter |
| Embeddings     | HuggingFace `all-MiniLM-L6-v2`             |
| Vector Storage | Local ChromaDB                             |
| LLM Inference  | Ollama (Phi-3 / Mistral)                   |
| UI             | Streamlit                                  |

---

## 🏗️ Project Structure

```
FinPulse/
├── app.py             # Streamlit dashboard (UI)
├── rag_engine.py      # RAG pipeline logic
├── requirements.txt   # All Python dependencies
└── chroma_db/         # Auto-created persisted vector store
```

---

## 🧾 Requirements

1. **Python 3.12** (recommended)
2. **Ollama** installed locally with `phi3` or `mistral` pulled.
3. Install all dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🔧 Setup Steps (Start to Finish)

1. **Clone or copy** this repo to your machine.
2. **Install dependencies**:
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. **Install and run Ollama**:
   ```bash
   ollama pull phi3
   ollama run phi3
   ```
4. **Run the Streamlit app**:
   ```bash
   streamlit run app.py
   ```
5. **In the sidebar**:
   - Upload Mutual Fund fact sheet PDFs.
   - Click **“Build Database”** to populate ChromaDB.
6. **Ask questions** in the chat box:
   - Example: “Summarize the risk profile and top 3 holdings.”
   - Example: “What is the 1-year vs 5-year CAGR?”

---

## 🔍 Recommended Demo Workflow

1. Download 2–3 latest fact sheets (Nippon India / Tata Mutual Fund).
2. Upload the PDFs through the UI and build the database.
3. Test prompts like:
   - “Compare the top 5 sector holdings.”
   - “What’s the exit load and expense ratio?”
4. Verify the answer with the **Source Documents** section the app provides.

---

## 🧪 Validation Checklist

- [x] PDF ingestion works (PyPDF2).
- [x] ChromaDB persists embeddings locally.
- [x] LLM responds only from document context.
- [x] Source text snippets shown for transparency.
- [x] System prompt enforces NISM analyst persona.

---

## 🧯 Troubleshooting Tips

| Issue                                      | Fix                                                                 |
|-------------------------------------------|----------------------------------------------------------------------|
| Chroma lock on Windows (`.sqlite3` busy)  | Close Streamlit + rerun; the engine auto-clears locks on rebuild.   |
| Ollama not responding                     | Ensure `ollama serve` is running + model pulled.                    |
| “Data not available” response              | Confirm the question truly exists in the uploaded PDFs.             |
| HF rate limits warning                    | Optional: set `HF_TOKEN` in environment to use Hugging Face token.  |

---

## 📦 Deliverables

- `app.py` – Streamlit UI
- `rag_engine.py` – core ingestion / embeddings / retrieval logic
- `requirements.txt` – dependency list
- **This README** – your storyboard from zero to production

---

## 🏁 Final Tips

- Treat this as a template — swap PDFs, change LLMs, or deploy remotely.
- Use this as a prototype for any finance/document intelligence scenario.
- The more diverse the PDFs, the better the retrieval context becomes.

---

Built for full transparency, reliability, and finance-grade Q&A.  
Happy analyzing! 💹
