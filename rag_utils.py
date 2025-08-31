# rag_utils.py (sketch)
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

def build_index(docs):
    embs = model.encode(docs, convert_to_numpy=True)
    dim = embs.shape[1]
    index = faiss.IndexFlatL2(dim)   
    index.add(embs)
    return index, embs

def retrieve_top_k(query, index, docs, k=5):
    qv = model.encode([query], convert_to_numpy=True)
    D, I = index.search(qv, k)
    return [docs[i] for i in I[0]]
