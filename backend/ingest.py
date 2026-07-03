"""Builds the vector index from conversations.json.

Run with: python ingest.py
Produces data/embeddings.npy (float32 matrix, L2-normalized) and data/meta.json
(parallel list of {thread_id, subject, customer, chunk_index, text}).

Embeddings are computed locally with sentence-transformers — no API key needed for this step.
"""

import json

from config import DATA_DIR, EMBEDDINGS_PATH, META_PATH
from data_loader import build_all_chunks
from embedder import embed_texts

BATCH_SIZE = 64


def main():
    print("Loading and chunking conversations.json ...")
    chunks = build_all_chunks()
    print(f"Built {len(chunks)} chunks from conversations.json")

    print("Loading local embedding model (first run downloads it) ...")
    all_vectors = []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        texts = [c.text for c in batch]
        vectors = embed_texts(texts)
        all_vectors.append(vectors)
        print(f"Embedded {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)}")

    import numpy as np

    matrix = np.concatenate(all_vectors, axis=0)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, matrix)

    meta = [
        {
            "thread_id": c.thread_id,
            "subject": c.subject,
            "customer": c.customer,
            "chunk_index": c.chunk_index,
            "text": c.text,
        }
        for c in chunks
    ]
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

    print(f"Saved {matrix.shape[0]} vectors (dim={matrix.shape[1]}) to {EMBEDDINGS_PATH}")
    print(f"Saved metadata to {META_PATH}")


if __name__ == "__main__":
    main()
