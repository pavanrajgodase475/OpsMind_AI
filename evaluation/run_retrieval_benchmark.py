from statistics import mean

from backend.database.connection import SessionLocal
from backend.services.retrieval_service import retrieve_relevant_chunks
from backend.services.reranking_service import rerank_chunks

from evaluation.retrieval_dataset import EVALUATION_DATASET
from evaluation.retrieval_metrics import evaluate_ranking


TOP_K = 3
CANDIDATE_K = 5
CANONICAL_DOCUMENT_ID = 1


def evaluate_pipeline():
    db = SessionLocal()

    hybrid_metrics = []
    reranked_metrics = []

    try:
        print("=" * 65)
        print("OPSMIND AI - EXPANDED RETRIEVAL BENCHMARK")
        print("=" * 65)

        print("Canonical document ID:", CANONICAL_DOCUMENT_ID)
        print("Evaluation questions:", len(EVALUATION_DATASET))
        print("Candidate retrieval:", CANDIDATE_K)
        print("Evaluation cutoff:", TOP_K)

        for item in EVALUATION_DATASET:
            query = item["query"]
            relevant_ids = item["relevant_chunk_ids"]
            relevance = item["relevance"]

            candidate_results = retrieve_relevant_chunks(
                query=query,
                db=db,
                top_k=CANDIDATE_K,
                document_id=CANONICAL_DOCUMENT_ID,
            )

            reranked_results = rerank_chunks(
                query=query,
                chunks=candidate_results,
                top_k=TOP_K,
            )

            candidate_ids = [
                chunk["chunk_id"]
                for chunk in candidate_results
            ]

            hybrid_ids = candidate_ids[:TOP_K]

            reranked_ids = [
                chunk["chunk_id"]
                for chunk in reranked_results
            ]

            hybrid_score = evaluate_ranking(
                ranked_ids=hybrid_ids,
                relevant_ids=relevant_ids,
                relevance=relevance,
                k=TOP_K,
            )

            reranked_score = evaluate_ranking(
                ranked_ids=reranked_ids,
                relevant_ids=relevant_ids,
                relevance=relevance,
                k=TOP_K,
            )

            hybrid_metrics.append(hybrid_score)
            reranked_metrics.append(reranked_score)

            print("\n" + "-" * 65)
            print("QUESTION:", item["id"])
            print("TOPIC:", item["topic"])
            print("QUERY:", query)
            print("RELEVANT CHUNKS:", sorted(relevant_ids))

            print("\nCANDIDATE CHUNKS:", candidate_ids)

            print("\nHYBRID TOP", TOP_K)
            print("Ranked chunk IDs:", hybrid_ids)
            print("Metrics:", hybrid_score)

            print("\nRERANKED TOP", TOP_K)
            print("Ranked chunk IDs:", reranked_ids)
            print("Metrics:", reranked_score)

        print("\n" + "=" * 65)
        print("AVERAGE BENCHMARK RESULTS")
        print("=" * 65)

        metric_names = [
            "mrr",
            f"recall@{TOP_K}",
            f"ndcg@{TOP_K}",
        ]

        for metric_name in metric_names:
            hybrid_average = mean(
                result[metric_name]
                for result in hybrid_metrics
            )

            reranked_average = mean(
                result[metric_name]
                for result in reranked_metrics
            )

            print(f"\n{metric_name.upper()}")
            print(f"Hybrid retrieval: {hybrid_average:.4f}")
            print(f"Cross-encoder reranking: {reranked_average:.4f}")
            print(
                "Difference:",
                f"{reranked_average - hybrid_average:+.4f}"
            )

        print("\n" + "=" * 65)
        print("BENCHMARK EXECUTION: COMPLETED")
        print("=" * 65)

    finally:
        db.close()


if __name__ == "__main__":
    evaluate_pipeline()
