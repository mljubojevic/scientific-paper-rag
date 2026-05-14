import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama

INDEX_FILE = "data/faiss.index"
META_FILE = "data/chunk_meta.pkl"
EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "llama3"
TOP_K = 5   # number of chunks to retrieve


# Loading index and metadata:

def load_index() -> tuple[faiss.IndexFlatIP, list[dict]]:
    index = faiss.read_index(INDEX_FILE)
    with open(META_FILE, "rb") as f:
        chunks = pickle.load(f)
    print(f"Loaded index: {index.ntotal} vectors")
    print(f"Loaded metadata: {len(chunks)} chunks")
    return index, chunks


# Retrieval of the top-k semantically most relevant text chunks for a user query:

def retrieve(query: str, index, chunks: list[dict], model, k: int = TOP_K) -> list[dict]:
    embed_query = model.encode([query], normalize_embeddings=True)
    embed_query = embed_query.astype("float32")
    scores, indices = index.search(embed_query, k=k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        chunk = chunks[idx].copy()
        chunk["score"] = float(score)
        results.append(chunk)
    return results


# Prompt builder:

def build_prompt(query: str, retrieved_chunks: list[dict]) -> str:
    context_parts = []  # will store retrieved context chunks
    for i, chunk in enumerate(retrieved_chunks, 1):
        context_parts.append(
            f"[Source {i}] {chunk['title']}\n{chunk['text']}"
        )
    context = "\n\n".join(context_parts)  # FIX 1: join parts into a single string

    prompt = f"""You are a research assistant that answers questions strictly based on the provided scientific paper excerpts.

RULES:
- Only use information from the sources below.
- If the answer is not in the sources, say "I could not find this in the provided papers."
- Always cite which source(s) you used, e.g. [Source 1].
- Be concise and precise.

SOURCES:
{context}

QUESTION: {query}

ANSWER:"""
    return prompt



# LLM call: Generation of the answer

def generate_answer(prompt: str) -> str:
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1, "num_predict": 512},
    )
    return response["message"]["content"].strip()



# Full RAG pipeline:

def ask(query: str, index, chunks: list[dict], embed_model) -> dict:
    retrieved = retrieve(query, index, chunks, embed_model)
    prompt = build_prompt(query, retrieved)
    answer = generate_answer(prompt)

    return {
        "query": query,
        "answer": answer,
        "sources": [
            {
                "title": c["title"],
                "score": c["score"],
                "excerpt": c["text"][:200] + "...",  # first 200 characters of chunk
            }
            for c in retrieved
        ]
    }


# Main:

def main():
    print("Loading models and index...")
    index, chunks = load_index()
    embed_model = SentenceTransformer(EMBED_MODEL)

    # Test questions:
    test_queries = [
        "What machine learning methods are used for signal classification?",
        "How do neural networks handle time series data?",
        "What are the main challenges in deep learning for audio processing?",
    ]

    print("\n" + "="*60)
    for query in test_queries:
        print(f"\nQ: {query}")
        print("-" * 60)
        result = ask(query, index, chunks, embed_model)
        print(f"A: {result['answer']}")
        print("\nSources used:")
        for s in result["sources"][:2]:
            print(f"  • {s['title'][:70]} (score: {s['score']:.3f})")
        print("="*60)


if __name__ == "__main__":
    main()