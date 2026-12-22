"""Measure retrieval without replacing the active Qdrant index."""
import numpy as np
from sentence_transformers import SentenceTransformer
import ingestion
from corpus_loader import load_records
from vector_store import QUESTIONS, MODEL_NAME, TOP_K


def compare():
    model = SentenceTransformer(MODEL_NAME)
    records = load_records()
    cases = [q for q in QUESTIONS if q["in_corpus"]]
    queries = model.encode([q["question"] for q in cases], normalize_embeddings=True)
    original = ingestion.CHUNK_SIZE, ingestion.OVERLAP
    try:
        for size, overlap in [(600, 0), (600, 150), (1000, 200)]:
            ingestion.CHUNK_SIZE, ingestion.OVERLAP = size, overlap
            chunks = [c["payload"] for c in ingestion.build_chunks(records)]
            vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
            indices = np.argsort(-(queries @ vectors.T), axis=1)[:, :TOP_K]
            docs = facts = 0
            for q, row in zip(cases, indices):
                docs += any(chunks[i]["doc_id"] in q["expected"] for i in row)
                facts += any(q["must_contain"].casefold() in chunks[i]["text"].casefold()
                             for i in row)
            print(size, overlap, len(chunks), docs, facts, len(cases), flush=True)
    finally:
        ingestion.CHUNK_SIZE, ingestion.OVERLAP = original


if __name__ == "__main__":
    compare()
