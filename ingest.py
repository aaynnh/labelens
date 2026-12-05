"""
Label Lens AI - Step 2: build the index (run once, and again if you change chunking).

  labels.jsonl -> section-aware chunks -> bge-small embeddings -> Chroma vector store
                                       -> chunks.json (used by BM25 keyword search)

Run:  python3 ingest.py
"""
import json
import os
import shutil
import statistics
import time

import chromadb
from llama_index.core.node_parser import SentenceSplitter

import config


def load_labels(path=config.DATA_FILE):
    if not os.path.exists(path):
        raise SystemExit(f"Dataset not found at {path}. Run fetch_labels.py first.")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_chunks(labels, chunk_size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    """Structure-aware chunking.

    1. Each label is first split along its own sections (Contraindications,
       Drug interactions, ...), so a chunk never mixes two topics.
    2. Long sections are split with a sentence-aware splitter (never cuts mid-sentence).
    3. Every chunk gets a short header 'Drug: X | Section: Y'. Labels of similar
       drugs read almost identically; the header is what lets retrieval tell
       a metformin warning apart from a glipizide warning.
    """
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks = []
    for lab in labels:
        drug = lab["drug"].lower()
        for section, text in lab["sections"].items():
            text = text.strip()
            if len(text) < 40:          # empty or near-empty sections add only noise
                continue
            for j, piece in enumerate(splitter.split_text(text)):
                header = f"Drug: {drug} | Section: {section}"
                chunks.append({
                    "id": f"{drug}::{section}::{j}",
                    "text": f"{header}\n{piece}",
                    "drug": drug,
                    "section": section,
                    "generic_name": lab.get("generic_name", ""),
                    "brand_names": lab.get("brand_names", ""),
                    "source_url": lab.get("source_url", ""),
                    "effective_time": lab.get("effective_time", ""),
                })
    return chunks


def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL)


def main():
    t0 = time.time()
    labels = load_labels()
    chunks = build_chunks(labels)
    lengths = [len(c["text"]) for c in chunks]
    print(f"Labels: {len(labels)}   Chunks: {len(chunks)}   "
          f"median chunk: {int(statistics.median(lengths))} chars")

    print(f"Loading embedding model {config.EMBED_MODEL} (first run downloads ~130 MB)...")
    model = get_embedder()

    if os.path.exists(config.INDEX_DIR):
        shutil.rmtree(config.INDEX_DIR)
    os.makedirs(config.INDEX_DIR)

    client = chromadb.PersistentClient(path=config.INDEX_DIR)
    col = client.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})

    batch = 256
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        vecs = model.encode([c["text"] for c in part], normalize_embeddings=True,
                            show_progress_bar=False).tolist()
        col.add(
            ids=[c["id"] for c in part],
            documents=[c["text"] for c in part],
            embeddings=vecs,
            metadatas=[{k: c[k] for k in ("drug", "section", "source_url", "generic_name")}
                       for c in part],
        )
        print(f"  embedded {min(i + batch, len(chunks))}/{len(chunks)}")

    with open(config.CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

    print(f"Done in {time.time() - t0:.0f}s. Index saved to {config.INDEX_DIR}/")


EXPORT_DIR = os.path.join(config.HERE, "index_export")


def export_index():
    """Pack the built index into two small files for the cloud (GitHub's browser upload
    can't take the 69 MB Chroma folder): chunks.json + embeddings as float16 (~3.6 MB)."""
    import numpy as np
    client = chromadb.PersistentClient(path=config.INDEX_DIR)
    col = client.get_collection(config.COLLECTION)
    with open(config.CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)
    got = col.get(ids=[c["id"] for c in chunks], include=["embeddings"])
    emb = dict(zip(got["ids"], got["embeddings"]))
    mat = np.asarray([emb[c["id"]] for c in chunks], dtype=np.float16)
    os.makedirs(EXPORT_DIR, exist_ok=True)
    np.save(os.path.join(EXPORT_DIR, "embeddings.npy"), mat)
    shutil.copy(config.CHUNKS_FILE, os.path.join(EXPORT_DIR, "chunks.json"))
    print(f"Exported {len(chunks)} chunks, embeddings {mat.shape} to {EXPORT_DIR}/")


def build_from_export():
    """Rebuild the Chroma index from index_export/ in seconds (no embedding model needed).
    The app calls this automatically on the cloud, where the index folder doesn't exist."""
    import numpy as np
    with open(os.path.join(EXPORT_DIR, "chunks.json"), encoding="utf-8") as f:
        chunks = json.load(f)
    mat = np.load(os.path.join(EXPORT_DIR, "embeddings.npy")).astype("float32")
    if os.path.exists(config.INDEX_DIR):
        shutil.rmtree(config.INDEX_DIR)
    os.makedirs(config.INDEX_DIR)
    client = chromadb.PersistentClient(path=config.INDEX_DIR)
    col = client.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})
    for i in range(0, len(chunks), 500):
        part = chunks[i:i + 500]
        col.add(ids=[c["id"] for c in part], documents=[c["text"] for c in part],
                embeddings=mat[i:i + len(part)].tolist(),
                metadatas=[{k: c[k] for k in ("drug", "section", "source_url", "generic_name")} for c in part])
    with open(config.CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)


if __name__ == "__main__":
    import sys
    if "--export" in sys.argv:
        export_index()
    elif "--from-export" in sys.argv:
        build_from_export()
    else:
        main()
