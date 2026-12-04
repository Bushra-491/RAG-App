import numpy as np

from retrieve import chunks, evaluate, ground_truth_questions
from rank_bm25 import BM25Okapi

def tokenize(text):
    return text.lower().split()

tokenized_corpus  = [tokenize(c["text"]) for c in chunks]
bm25 = BM25Okapi(tokenized_corpus)

def keyword_retrieve(question, k):
    q = tokenize(question)
    scores = bm25.get_scores(q)
    top_k_indices = np.argsort(scores)[::-1][:k]
    return [(float(scores[index]), chunks[index]["paper"], chunks[index]["page"], chunks[index]["text"]) for index in top_k_indices ]

if __name__ == "__main__":
    n = [1, 3, 5, 10]
    for k in n:
        hits_list = evaluate(keyword_retrieve, k)
        print(f"k={k}: {len(hits_list)}/15 -> {hits_list}")
        