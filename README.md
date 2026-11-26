# 🤖 TechPulse AI

A lightweight, single-file RAG chatbot built with Streamlit, Groq, ChromaDB, Sentence Transformers, and SQLite. It has no login or user accounts. Chats, document metadata, and vector indexes are stored locally in the project folder.

## 🌐 Live Demo

**Try TechPulse AI here:**

https://rag-project-git-vg9tiyoxkwnkzvcqhdrlnf.streamlit.app/

## Requirements

- Windows 10/11
- Python 3.12
- A Groq API key

## Quick Start (PowerShell)

```powershell
cd "D:\rag projeccct"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
streamlit run app.py
```

In `.env`, replace the example value with your key:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

The app uses Groq's `openai/gpt-oss-20b` model. Keep `.env` private and do not commit it. The first document upload downloads the embedding model (`sentence-transformers/all-MiniLM-L6-v2`); later runs reuse the cached model.

## Features

- Streamed Markdown answers and recent conversation context.
- PDF and TXT upload with a 20 MB per-file limit.
- Batched embeddings, persistent semantic search, and source filenames.
- Local chat history and document metadata in `data/techpulse.db`.
- Local ChromaDB index in `data/chroma/`.
- Create and clear chats, browse recent conversations, and remove documents.
- Responsive dark interface; no accounts or authentication.

Uploaded file contents are processed in memory and are not copied as files. The SQLite database and vector index contain local conversation data and document-derived text, so protect the `data` folder as you would your documents. Scanned/image-only PDFs need OCR before upload.

## Troubleshooting

- **API key missing or rejected:** Check `GROQ_API_KEY` in `.env`, then restart Streamlit.
- **Slow first upload:** Sentence Transformers downloads the embedding model the first time; subsequent indexing uses the cached model.
- **Port is already in use:** Close the other Streamlit process or start this app with `streamlit run app.py --server.port 8502`.
- **Reset local data:** Stop the app and remove the `data` folder. This deletes all saved chats, indexed documents, and vectors.

## Deployment

**Live application:** https://rag-project-git-vg9tiyoxkwnkzvcqhdrlnf.streamlit.app/

Deployed using Streamlit Community Cloud.
