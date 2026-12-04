from retrieve import retrieve, chunks, evaluate, ground_truth_questions
from keyword_search import keyword_retrieve

def hybrid_retrieve(question, k):
    results = retrieve(question, k=len(chunks))
    kr = keyword_retrieve(question, k=len(chunks))
    rrf_scores = {}
    for ranked_list in [results, kr]:
        for rank, (_score, paper, page, text) in enumerate(ranked_list, start=1):
            key = (paper, page, text)
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1 / (60 + rank)
    top_k_slices =  sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:k]
    return [(float(score), paper, page, text) for (paper, page, text), score in top_k_slices]


if __name__ == "__main__":
    n =  [1, 3, 5, 10]
    for k in n:
        hits_list = evaluate(hybrid_retrieve, k)
        print(f"k={k}: {len(hits_list)}/15 -> {hits_list}")