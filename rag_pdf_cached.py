#!/usr/bin/env python3
"""
rag_pdf_cached_fastembed.py
RAG over PDFs with local embeddings (FREE) + FAISS (FREE), using FastEmbed (no PyTorch).
Only the final OpenAI chat call costs money.
Caches FAISS index to disk; loads if present (no change detection).
Compatible with Python 3.8+ (uses typing.List / typing.Tuple).
"""

import os, sys
from dotenv import load_dotenv
load_dotenv()

# ========= Config =========
OPENAI_MODEL = "gpt-4o-mini"   # Your only paid component
PDF_DIR = "./data/pdf"         # Where your PDFs live
INDEX_DIR = "./faiss_index"    # Where FAISS index will be saved/loaded
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 10
MAX_CONTEXT_CHARS = 15000

# ========= Imports =========
from typing import List, Tuple
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# ========= PDF Loading & Chunking =========
def load_pdf_docs(pdf_dir: str) -> List[Document]:
    if not os.path.isdir(pdf_dir):
        return []
    docs: List[Document] = []
    for name in os.listdir(pdf_dir):
        if not name.lower().endswith(".pdf"):
            continue
        path = os.path.join(pdf_dir, name)
        try:
            pages = PyPDFLoader(path).load()  # metadata: {"source": path, "page": int}
            docs.extend(pages)
        except Exception as e:
            print(f"⚠️  Skipping {name}: {e}")

    if not docs:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunked = splitter.split_documents(docs)

    # Add [filename p.N] citation tag
    for d in chunked:
        base = os.path.basename(d.metadata.get("source", "unknown.pdf"))
        page = int(d.metadata.get("page", 0))
        d.metadata["cite"] = f"{base} p.{page+1}"
    return chunked

# ========= FAISS Save/Load (no change detection) =========
def load_or_build_index() -> Tuple[FAISS, FastEmbedEmbeddings]:
    # FastEmbed: no PyTorch, small, CPU-friendly
    emb = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")  # good English default
    if os.path.exists(INDEX_DIR):
        print("🔁 Loading existing FAISS index...")
        vs = FAISS.load_local(INDEX_DIR, emb, allow_dangerous_deserialization=True)
        return vs, emb

    print("🧱 Building FAISS index (first run may take a bit)...")
    docs = load_pdf_docs(PDF_DIR)
    if not docs:
        raise SystemExit(f"No PDFs found under {PDF_DIR}. Add files and retry.")
    vs = FAISS.from_documents(docs, emb)
    vs.save_local(INDEX_DIR)
    print("💾 Saved FAISS index for future runs.")
    return vs, emb

# ========= Retrieval =========
def retrieve(vs: FAISS, query: str, k: int = TOP_K) -> List[Document]:
    # Oversample then keep unique (source,page) to encourage diversity
    hits = vs.similarity_search(query, k=k*3)
    seen = set()
    uniq: List[Document] = []
    for d in hits:
        key = (d.metadata.get("source"), d.metadata.get("page"))
        if key not in seen:
            seen.add(key)
            uniq.append(d)
            if len(uniq) >= k:
                break
    return uniq

# ========= LLM Call (paid) =========
SYSTEM = (
   "You are a precise assistant for internal PDFs. "
  "Answer using ONLY the provided context. "
  "Do not generalize beyond the text. "
  "If prerequisite approvals or cautions are in the context, you MUST include them verbatim. "
  "If the answer is not in the context, reply: 'Not found in docs.'"
)
PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "Context:\n{context}\n\nQuestion:\n{question}\n\n"
              "Reply concisely with bullet points and include inline citations like [file p.N]."
               "If present in context, include: (a) approver names, (b) risks/warnings, (c) post-change monitoring window.")
])

def ask(vs: FAISS, question: str) -> str:
    docs = retrieve(vs, question)
    if not docs:
        return "I couldn't find anything related in the PDFs."
    def fmt(d: Document) -> str:
        tag = d.metadata.get("cite", "source p.?")
        return f"[{tag}]\n{d.page_content}"
    context = "\n\n---\n\n".join(fmt(d) for d in docs)[:MAX_CONTEXT_CHARS]
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)
    return llm.invoke(PROMPT.format_messages(context=context, question=question)).content

# ========= CLI =========
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python rag_pdf_cached_fastembed.py "your question here"')
        sys.exit(1)
    question = " ".join(sys.argv[1:])
    print("⏳ Preparing index ...")
    vs, _ = load_or_build_index()
    print("✅ Ready! Asking GPT ...\n")
    print(ask(vs, question))
