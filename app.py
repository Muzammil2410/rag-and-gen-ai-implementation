# app.py
import os
import pickle
import json
import streamlit as st
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

# Optional imports
try:
    import openai
except Exception:
    openai = None

# ---- Config ----
INDEX_DIR = Path("index")
CHUNKS_META_PATH = INDEX_DIR / "chunks_meta.pkl"
SK_EMB_PATH = INDEX_DIR / "sk_emb.npz"
INDEX_INFO_PATH = INDEX_DIR / "index_info.json"
TOP_K = 3
SIM_THRESHOLD = 0.15  # threshold for "no good match"

st.set_page_config(page_title="RAG Demo", layout="centered")
st.title("🧠 RAG + Generative AI Demo")
st.write("Ask a question, and the app will search a small knowledge base and answer using only retrieved passages.")
st.divider()


# ---- Helper Functions ----
def load_meta():
    with open(CHUNKS_META_PATH, "rb") as f:
        chunks = pickle.load(f)
    with open(INDEX_INFO_PATH, "r", encoding="utf8") as f:
        info = json.load(f)
    return chunks, info


def load_embeddings():
    data = np.load(SK_EMB_PATH)
    return data["embeddings"]


def openai_embedding_single(text):
    resp = openai.Embedding.create(model="text-embedding-3-small", input=text)
    return np.array(resp["data"][0]["embedding"], dtype=np.float32)


def retrieve_top_k(query_emb, all_emb, k=TOP_K):
    sims = cosine_similarity(query_emb, all_emb)[0]
    idx = np.argsort(-sims)[:k]
    return idx, sims[idx]


def build_system_prompt(retrieved_chunks, question):
    context_parts = []
    for i, rc in enumerate(retrieved_chunks, start=1):
        context_parts.append(f"{i}) [file: {rc['source']}] {rc['text']}")
    context = "\n\n".join(context_parts)
    system = (
        "You are a precise assistant. You must answer using ONLY the facts contained in the 'Context' section below. "
        "If the exact answer is not present in the Context, reply exactly: \"I don't know — the document does not contain that information.\" "
        "Keep the answer short (1-4 sentences). At the end, list the source filename(s) you used."
    )
    user = f"User question: {question}"
    return f"{system}\n\nContext:\n{context}\n\n{user}"


def call_llm(prompt):
    if openai and os.getenv("OPENAI_API_KEY"):
        openai.api_key = os.getenv("OPENAI_API_KEY")
        resp = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": prompt}],
            temperature=0.0,
            max_tokens=300,
        )
        return resp["choices"][0]["message"]["content"].strip()
    return None


# ---- Load Data / Index ----
if CHUNKS_META_PATH.exists():
    chunks, index_info = load_meta()
    all_emb = None
    use_openai = openai is not None and os.getenv("OPENAI_API_KEY") is not None

    if use_openai:
        st.info("✅ Using OpenAI embeddings & LLM (requires OPENAI_API_KEY).")
        if SK_EMB_PATH.exists():
            all_emb = load_embeddings()
        else:
            st.warning("OpenAI is active, but no embeddings found in index folder.")
    else:
        st.info("⚙️ Using TF-IDF fallback (no OpenAI key detected).")
        from sklearn.feature_extraction.text import TfidfVectorizer
        texts = [c["text"] for c in chunks]
        tfidf_vec = TfidfVectorizer().fit(texts)
        all_emb = tfidf_vec.transform(texts).toarray()

    # ---- Query UI ----
    query = st.text_input("💬 Enter your question here", placeholder="Where is ABC Tech located?")

    if st.button("Ask") and query.strip():
        with st.spinner("Retrieving relevant passages..."):
            if use_openai:
                q_emb = np.array(
                    openai.Embedding.create(model="text-embedding-3-small", input=query)["data"][0]["embedding"]
                ).reshape(1, -1)
            else:
                q_emb = tfidf_vec.transform([query]).toarray()

            idxs, sims = retrieve_top_k(q_emb, all_emb, k=TOP_K)
            retrieved = [{"source": chunks[int(i)]["source"], "text": chunks[int(i)]["text"], "score": float(sim)}
                         for i, sim in zip(idxs, sims)]

        st.subheader("📄 Retrieved Passages")
        for r in retrieved:
            st.markdown(f"**{r['source']}** (score: {r['score']:.3f})")
            st.write(r["text"])

        if retrieved[0]["score"] < SIM_THRESHOLD:
            st.warning("Low similarity — the document may not contain an answer.")
            st.subheader("Answer (fallback)")
            st.write("I don't know — the document does not contain that information.")
        else:
            prompt = build_system_prompt(retrieved, query)
            llm_resp = call_llm(prompt)
            st.subheader("🧠 Answer")
            if llm_resp:
                st.write(llm_resp)
            else:
                st.write("OpenAI LLM not available — showing top passages instead.")
                for r in retrieved:
                    st.write(r["text"])

else:
    st.warning("⚠️ No index found. Please run `python ingest.py` first to generate embeddings.")
    st.info("💡 Or, try demo mode below to test the interface.")
    demo_mode = st.checkbox("Run in demo mode (with sample text)")

    if demo_mode:
        st.success("Demo mode activated.")
        query = st.text_input("Ask a question:")
        if query:
            st.write(f"🤖 Demo response for: {query}")
            st.write("This is a simulated answer — run `python ingest.py` to use real data.")
