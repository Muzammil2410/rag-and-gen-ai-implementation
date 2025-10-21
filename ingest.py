# ingest.py
"""
Ingest script:
- reads data/*.txt and data/*.csv
- chunks text
- computes embeddings (OpenAI or TF-IDF fallback)
- builds vector store and saves to disk (index.npz + meta.pkl when using sklearn fallback)
"""

import os
import glob
import json
import pickle
from pathlib import Path
from tqdm import tqdm

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Try to import faiss (optional)
USE_FAISS = True
try:
    import faiss
except Exception:
    USE_FAISS = False

# Try openai
USE_OPENAI = False
try:
    import openai
    if os.getenv("OPENAI_API_KEY"):
        openai.api_key = os.getenv("OPENAI_API_KEY")
        USE_OPENAI = True
except Exception:
    USE_OPENAI = False

DATA_DIR = Path("data")
INDEX_DIR = Path("index")
INDEX_DIR.mkdir(exist_ok=True)

CHUNK_SIZE = 300  # approx chars per chunk (small demo)
EMBED_DIM = 1536  # OpenAI embedding dim (text-embedding-3-small or similar); not used by TF-IDF

def read_text_files():
    docs = []
    for p in sorted(glob.glob(str(DATA_DIR / "*.txt"))):
        text = Path(p).read_text(encoding="utf8")
        docs.append({"source": Path(p).name, "text": text})
    # read csv faqs
    for p in sorted(glob.glob(str(DATA_DIR / "*.csv"))):
        df = pd.read_csv(p)
        for i, row in df.iterrows():
            q = str(row.get("question", "")).strip()
            a = str(row.get("answer", "")).strip()
            docs.append({"source": f"{Path(p).name}#row{i}", "text": f"Q: {q}\nA: {a}"})
    return docs

def chunk_text(text, size=CHUNK_SIZE):
    # naive char-based chunking keeping sentences when possible
    sentences = text.replace("\r"," ").split(". ")
    chunks = []
    current = ""
    for s in sentences:
        if len(current) + len(s) + 1 <= size:
            current += (". " if current else "") + s
        else:
            if current:
                chunks.append(current.strip())
            current = s
    if current:
        chunks.append(current.strip())
    return chunks

# Embedding functions
def openai_embedding(text):
    # Uses OpenAI text-embedding-3-small or similar. Adjust model name if needed.
    resp = openai.Embedding.create(model="text-embedding-3-small", input=text)
    return np.array(resp["data"][0]["embedding"], dtype=np.float32)

def build_embeddings(chunks):
    texts = [c["text"] for c in chunks]
    if USE_OPENAI:
        print("Using OpenAI embeddings...")
        embs = []
        for t in tqdm(texts, desc="Embedding"):
            embs.append(openai_embedding(t))
        return np.vstack(embs)
    else:
        # TF-IDF fallback: produce dense vectors
        print("OpenAI not available. Using TF-IDF fallback embeddings.")
        vec = TfidfVectorizer().fit_transform(texts)
        dense = vec.toarray().astype(np.float32)
        return dense

def build_index(embeddings):
    if USE_FAISS and USE_OPENAI:
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)  # inner product (for normalized vectors)
        # normalize if using IP
        faiss.normalize_L2(embeddings)
        index.add(embeddings)
        faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
        print("Saved faiss index to", INDEX_DIR / "faiss.index")
        return {"type": "faiss", "meta": {"dim": embeddings.shape[1]}}
    else:
        # sklearn fallback: save embeddings and metadata
        np.savez_compressed(INDEX_DIR / "sk emb.npz", embeddings=embeddings)
        print("Saved sklearn-style embeddings to", INDEX_DIR / "sk emb.npz")
        return {"type": "sklearn", "meta": {"dim": embeddings.shape[1]}}

def main():
    docs = read_text_files()
    chunks = []
    for d in docs:
        txt = d["text"]
        for i, c in enumerate(chunk_text(txt)):
            chunks.append({"source": d["source"], "chunk_id": i, "text": c})
    print(f"Prepared {len(chunks)} chunks.")

    embeddings = build_embeddings(chunks)
    idx_info = build_index(embeddings)

    # save metadata
    with open(INDEX_DIR / "chunks_meta.pkl", "wb") as f:
        pickle.dump(chunks, f)
    with open(INDEX_DIR / "index_info.json", "w", encoding="utf8") as f:
        json.dump(idx_info, f)
    print("Saved metadata and index info.")

if __name__ == "__main__":
    main()
