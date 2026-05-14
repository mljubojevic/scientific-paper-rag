import json
import pickle
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import faiss

CHUNKS_FILE = Path("data/chunks.json")      # raw text chunks
INDEX_FILE = Path("data/faiss.index")       # will store a vector index built with faiss; for fast similarity search of the retrieval system
META_FILE = Path("data/chunk_meta.pkl")     # metadata about chunks - stores text+mtdata alongside index / mapping from vector to original chunk info

EMBED_MODEL = "all-MiniLM-L6-v2"        # pretrained model from Sentence Transformers that converts text to vectors
BATCH_SIZE = 64


# Loading chunks:

def load_chunks(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        chunks = json.load(f)       # loads chunks from json as a list
    print(f"Loaded {len(chunks)} chunks from {path}")
    return chunks


# Embedding chunks -> ndarray for faiss:

def embed_chunks(chunks: list[dict], model_name: str) -> np.ndarray:
    print(f"\n[1/3] Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)

    texts = [c["text"] for c in chunks]  # list with just text from chunks
    print(f"[2/3] Embedding {len(texts)} chunks: batch size{BATCH_SIZE}")

    embeddings = model.encode(
        texts,
        batch_size = BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,  # to create ndarray for faiss
        normalize_embeddings=True   # L2 normalization
    )
    
    print(f"Embeddings shape: {embeddings.shape}")
    embeddings = embeddings.astype("float32")   # needed for faiss
    return embeddings


# Building faiss index

def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # doing cosine similarity (with normalized embeddings)
    index.add(embeddings)
    print(f"\n[3/3] Faiss index built: {index.ntotal} vectors, dimension {dim}")
    print("\n Index:")
    print(index)
    return index


# Saving index

def save_index(index: faiss.IndexFlatIP, chunks: list[dict]) -> None:
    faiss.write_index(index, str(INDEX_FILE))
    with open(META_FILE, "wb") as f:
        pickle.dump(chunks, f)



# Testing the retrieval

def test_retrieval(index: faiss.IndexFlatIP, chunks: list[dict], model_name: str) -> None:
    print("\n Retrieval test:")
    model = SentenceTransformer(model_name)
    query = "What methods are used for signal classification?"

    q_emb = model.encode([query], normalize_embeddings=True).astype("float32")
    scores, indices = index.search(q_emb, k=3)

    print(f"Query: {query}\n")
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), 1):
        chunk = chunks[idx]
        print(f"  [{rank}] score={score:.3f} | {chunk['title'][:60]}")
        print(f"       {chunk['text'][:150]}...\n")
    print("\n\n")



# Main:
def main():
    chunks = load_chunks(CHUNKS_FILE)
    embeddings = embed_chunks(chunks, EMBED_MODEL)
    index = build_index(embeddings)
    save_index(index, chunks)
    test_retrieval(index, chunks, EMBED_MODEL)


if __name__ == "__main__":
    main()
    