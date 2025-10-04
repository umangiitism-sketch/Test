
import io, re
from typing import List
from dataclasses import dataclass

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="G&G RAG Assistant", layout="wide")
st.title("🛢️ G&G RAG Assistant")
st.caption("Upload your field report PDF and ask questions with cited answers.")

def clean_ws(s: str) -> str:
    import re
    s = re.sub(r"[ 	]+", " ", s)
    s = re.sub(r"\n{2,}", "\n", s)
    return s.strip()

def split_sentences(text: str):
    import re
    parts = re.split(r"(?<=[\.\?\!])\s+(?=[A-Z\(])", text)
    if len(parts) <= 1:
        parts = [ln.strip() for ln in text.split("\n") if ln.strip()]
    return [t.strip() for t in parts if t and len(t.strip()) > 0]

@dataclass
class Chunk:
    page: int
    text: str

def parse_pdf(file_bytes: bytes):
    import PyPDF2, re, io
    pages = []
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        for i in range(len(reader.pages)):
            txt = reader.pages[i].extract_text() or ""
            pages.append({"page": i+1, "text": clean_ws(txt)})
    except Exception:
        pass

    if not pages or all(not p["text"].strip() for p in pages):
        from pdfminer.high_level import extract_text
        txt = extract_text(io.BytesIO(file_bytes)) or ""
        parts = [p for p in re.split(r"\f", txt) if p.strip()]
        if parts:
            pages = [{"page": i+1, "text": clean_ws(p)} for i, p in enumerate(parts)]
        else:
            pages = [{"page": 1, "text": clean_ws(txt)}]

    CHARS_PER_CHUNK = 1400
    chunks = []
    acc, acc_len = [], 0
    for p in pages:
        sents = split_sentences(p["text"])
        for s in sents:
            if acc_len + len(s) <= CHARS_PER_CHUNK:
                acc.append(s)
                acc_len += len(s)
            else:
                text_chunk = " ".join(acc).strip()
                if text_chunk:
                    chunks.append(Chunk(page=p["page"], text=text_chunk))
                acc, acc_len = [s], len(s)
        if acc:
            text_chunk = " ".join(acc).strip()
            if text_chunk:
                chunks.append(Chunk(page=p["page"], text=text_chunk))
            acc, acc_len = [], 0
    return chunks

class Retriever:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1,2), stop_words="english")
        texts = [c.text for c in chunks]
        self.X = self.vectorizer.fit_transform(texts)

    def search(self, query: str, k: int = 5):
        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.X)[0]
        idxs = sims.argsort()[::-1][:k]
        results = []
        for rank, i in enumerate(idxs, start=1):
            c = self.chunks[i]
            results.append({"rank": rank, "score": float(sims[i]), "page": c.page, "text": c.text})
        return results

def highlight(snippet: str, query: str) -> str:
    import re
    kws = [w for w in re.findall(r"[A-Za-z0-9_]{3,}", query.lower())]
    out = snippet
    for w in sorted(set(kws), key=len, reverse=True):
        out = re.sub(fr"(?i)\b({re.escape(w)})\b", r"**\1**", out)
    return out

st.sidebar.subheader("Upload PDF")
pdf_file = st.sidebar.file_uploader("Field report (PDF)", type=["pdf"])
topk = st.sidebar.slider("Top-k passages", 3, 10, 5)

retriever = None
if pdf_file:
    chunks = parse_pdf(pdf_file.read())
    retriever = Retriever(chunks)
    st.sidebar.success(f"Indexed {len(chunks)} chunks")

st.markdown("## Ask a Question")
query = st.text_input("e.g., When did production start at the field?")

if retriever and query:
    hits = retriever.search(query, k=topk)
    if not hits:
        st.warning("No results found.")
    else:
        best = hits[0]["text"]
        ans = " ".join(re.split(r"(?<=[\.\?\!])\s+", best.strip())[:2])
        st.markdown(f"### Answer\n{ans}\n\n**Citations:** {', '.join(['p.'+str(h['page']) for h in hits[:3]])}")
        st.markdown("---")
        st.subheader("Sources")
        for h in hits:
            with st.expander(f"p.{h['page']}  •  score={h['score']:.3f}"):
                st.markdown(highlight(h["text"], query))
