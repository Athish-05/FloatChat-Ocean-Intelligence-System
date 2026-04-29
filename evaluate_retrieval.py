"""
evaluate_retrieval.py
=====================
Measures BM25 hybrid retrieval improvement over dense-only.
Place in project root. Run: python evaluate_retrieval.py
Requires: API server NOT needed. Just needs the engine loaded.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.engine.ocean_engine import (
    _embeddings, _pinecone_index, _sparse_retriever,
    _ensure_sparse_index, PINECONE_TEXT_KEY,
    reciprocal_rank_fusion, build_pinecone_filter
)
import pandas as pd

TEST_QUERIES = [
    ("What does Rastrelliger kanagurta eat?",          "mackerel",      "feeding",      "kanagurta"),
    ("Katsuwonus pelamis habitat depth range",         "skipjack_tuna", "habitat",      "pelamis"),
    ("Penaeus monodon life cycle stages",              "prawn",         "lifecycle",    "monodon"),
    ("Sardinella longiceps upwelling distribution",    "sardine",       "habitat",      "longiceps"),
    ("thermocline depth Arabian Sea OMZ",              None,            "oceanography", "thermocline"),
    ("Scomberomorus commerson fishing season gear",    "seer_fish",     "fishery",      "commerson"),
    ("Thunnus albacares oxygen minimum zone",          "yellowfin_tuna","habitat",      "albacares"),
    ("hilsa Tenualosa ilisha spawning migration",      "hilsa",         "lifecycle",    "ilisha"),
    ("upwelling chlorophyll phytoplankton bloom",      None,            "oceanography", "upwelling"),
    ("Indian squid Uroteuthis duvaucelii prey",        "squid",         "feeding",      "duvaucelii"),
]

_ensure_sparse_index()

def dense_only(query, species, chunk_type, k=5):
    qv = _embeddings.embed_query(query)
    f  = build_pinecone_filter(species, chunk_type)
    kw = {"vector": qv, "top_k": k * 2, "include_metadata": True}
    if f:
        kw["filter"] = f
    res = _pinecone_index.query(**kw)
    return [m["metadata"].get(PINECONE_TEXT_KEY, "") for m in res.get("matches", [])][:k]

def hybrid(query, species, chunk_type, k=5):
    dense = dense_only(query, species, chunk_type, k=k * 2)
    if not _sparse_retriever.bm25:
        return dense[:k]
    sparse   = _sparse_retriever.score(query)
    reranked = reciprocal_rank_fusion(dense, sparse)
    return reranked[:k]

print("=" * 70)
print("FloatChat — Retrieval Evaluation: Dense vs BM25 Hybrid")
print("=" * 70)

results = []
for q, sp, ct, kw in TEST_QUERIES:
    d_chunks = dense_only(q, sp, ct, k=5)
    h_chunks = hybrid(q, sp, ct, k=5)
    d_hit = any(kw.lower() in c.lower() for c in d_chunks)
    h_hit = any(kw.lower() in c.lower() for c in h_chunks)
    improved = (not d_hit and h_hit)
    results.append({
        "query":        q[:60],
        "keyword":      kw,
        "dense_hit@5":  d_hit,
        "hybrid_hit@5": h_hit,
        "improved":     improved,
    })
    status = "IMPROVED" if improved else ("BOTH HIT" if d_hit and h_hit else ("BOTH MISS" if not d_hit and not h_hit else "DENSE ONLY"))
    print(f"  [{status:<10}] kw={kw:<14} | {q[:55]}")

df = pd.DataFrame(results)
d_p = df["dense_hit@5"].mean()
h_p = df["hybrid_hit@5"].mean()

print()
print(f"Dense-only  Precision@5: {d_p:.1%}  ({int(d_p*len(df))}/{len(df)} queries)")
print(f"Hybrid BM25 Precision@5: {h_p:.1%}  ({int(h_p*len(df))}/{len(df)} queries)")
print(f"Improvement:            +{(h_p-d_p)*100:.1f} percentage points")
print(f"Queries improved by BM25: {df['improved'].sum()}")

df.to_csv("retrieval_eval_results.csv", index=False)
print("\nSaved: retrieval_eval_results.csv")