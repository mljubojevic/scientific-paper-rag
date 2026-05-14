import os
import json
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from rag_pipeline import ask, load_index

# Evaluation dataset:

EVAL_QUESTIONS = [
    "What machine learning methods are used for signal classification?",
    "How do convolutional neural networks process audio signals?",
    "What are the advantages of deep learning over traditional signal processing?",
    "How is data augmentation used in machine learning for signals?",
    "What metrics are used to evaluate classification performance?",
    "What is the role of attention mechanisms in sequence modelling?",
    "How are recurrent neural networks applied to time series?",
    "What are common preprocessing steps for audio data?",
    "How is transfer learning applied to signal processing tasks?",
    "What datasets are commonly used for benchmarking ML on signals?"
]


# Faithfulness check - measuring semantic similarity between the answer and the retrieved chunks:

def check_faithfulness(answer: str, sources: list[dict], embed_model) -> float:
    answer_emb = embed_model.encode([answer], normalize_embeddings = True)  # converts answer into a vector
    source_texts = [s["excerpt"] for s in sources]
    source_embs = embed_model.encode(source_texts, normalize_embeddings = True)

    # Cosine similarity / dot product:
    similarities = np.dot(source_embs, answer_emb.T).flatten()
    return float(similarities.max())    
    


# Running the evaluation:

def run_evaluation(questions: list[str], index, chunks, embed_model) -> list[dict]:
    results = []
    print(f"\n Evaluating {len(questions)} questions \n")

    for i, query in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {query[:60]}")
        result = ask(query, index, chunks, embed_model)
        faithfulness = check_faithfulness(result["answer"], result["sources"], embed_model)

        results.append({
            "query": query,
            "answer": result["answer"],
            "faithfulness_score": faithfulness,
            "top_source": result["sources"][0]["title"] if result["sources"] else "N/A",
            "top_source_score": result["sources"][0]["score"] if result["sources"] else 0,
        })

    return results



# Report:

def print_report(results: list[dict]) -> None:
    print("\n" + "="*65)
    print("EVALUATION REPORT")
    print("="*65)

    faithfulness_scores = [r["faithfulness_score"] for r in results]
    retrieval_scores    = [r["top_source_score"] for r in results]

    print(f"\nQuestions evaluated  : {len(results)}")
    print(f"Avg faithfulness     : {np.mean(faithfulness_scores):.3f}  (answer grounded in sources)")
    print(f"Avg retrieval score  : {np.mean(retrieval_scores):.3f}  (best chunk similarity to query)")

    print("\nPer-question breakdown:")
    print(f"{'#':<4} {'Faithfulness':>13} {'Retrieval':>10}  Query")
    print("-"*65)
    for i, r in enumerate(results, 1):
        print(
            f"{i:<4} {r['faithfulness_score']:>13.3f} "
            f"{r['top_source_score']:>10.3f}  "
            f"{r['query'][:45]}"
        )

    print("\nWorst performing questions (faithfulness < 0.4):")
    low = [r for r in results if r["faithfulness_score"] < 0.4]
    if low:
        for r in low:
            print(f"- {r['query']}")
            print(f"Consider adding more papers on this topic")
    else:
        print("None - all answers well-grounded")

    print("="*65)


# Save results:

def save_results(results: list[dict], path: str = "data/eval_results.json") -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved: {path}")


# Main 

def main():
    print("Loading models and index...")
    index, chunks = load_index()
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    results = run_evaluation(EVAL_QUESTIONS, index, chunks, embed_model)
    print_report(results)
    save_results(results)


if __name__ == "__main__":
    main()
