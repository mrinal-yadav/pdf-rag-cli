# pdf-rag-cli
**Query and summarize your local PDFs with GPT — using local embeddings, FAISS, and a simple CLI.**

---

## ⚙️ Overview
`pdf-rag-cli` is a minimal developer-friendly RAG (Retrieval-Augmented Generation) tool.  
It indexes your local PDF documents, stores embeddings with **FAISS**, and lets you run grounded GPT queries right from the terminal.

Only the final OpenAI chat call costs money — everything else runs locally and offline.

---

## 🚀 Features
- ⚡ **CLI-based:** Ask questions directly from your terminal
- 🧠 **Local embeddings:** Uses `sentence-transformers/all-MiniLM-L6-v2`
- 📦 **FAISS index caching:** Build once, reuse fast
- 📄 **PDF loader:** Works with text-based Confluence exports or manuals
- 💬 **GPT-powered answers:** Grounded in your docs with inline citations

---

## 🛠️ Installation

```bash
git clone https://github.com/<your-username>/pdf-rag-cli.git
cd pdf-rag-cli

pip install -U python-dotenv openai   langchain langchain-community langchain-text-splitters langchain-openai   sentence-transformers faiss-cpu pypdf
```

Create a `.env` file:
```
OPENAI_API_KEY=sk-your-key-here
```

Place your PDFs in:
```
./data/pdf/
```

---

## 🧠 Usage

Ask a question:
```bash
python rag_pdf_cached.py "summarize deployment setup"
```

Example output:
```
 Preparing index ...
 Loading existing FAISS index...
 Ready! Asking GPT ...

 Answer:
- Deployment uses Docker + Kubernetes [infra_guide.pdf p.7]
- CI/CD configured via GitHub Actions [build_pipeline.pdf p.3]
```

If it’s your first run, it will build embeddings and save them under `./faiss_index`.

---

## 🔁 Rebuilding the Index
If you add or update PDFs:
```bash
rm -rf faiss_index
python rag_pdf_cached.py "your question"
```

---

## 🧩 Project Structure
```
pdf-rag-cli/
├─ data/pdf/           # your PDFs
├─ faiss_index/        # auto-created cache
├─ .env                # holds your OpenAI API key
├─ rag_pdf_cached.py   # main CLI script
└─ README.md
```

---

## ⚙️ Tech Stack
| Component | Purpose | Cost |
|------------|----------|------|
| **HuggingFace MiniLM** | Local embeddings | Free |
| **FAISS** | Vector search | Free |
| **LangChain** | Orchestration | Free |
| **OpenAI GPT** | Question answering | Paid per call |

---

## 🧰 Developer Notes
- Best for **text-based PDFs** (not scanned).  
- Runs on CPU — no GPU required.  
- Uses deterministic GPT responses (`temperature=0`).  
- You can expand it to support Markdown, HTML, or TXT loaders easily.

---

## 🧑‍💻 Example Use Cases
- Query internal Confluence exports
- Summarize engineering docs or manuals
- Build a terminal doc-assistant for your dev team
