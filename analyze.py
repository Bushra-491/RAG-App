import json
import numpy as np
from sentence_transformers import SentenceTransformer

with open("chunks_clean.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

with open("chunks.json", "r", encoding="utf-8") as file:
    data = json.load(file)

embeddings = np.load("embeddings.npy")

model  = SentenceTransformer('all-MiniLM-L6-v2')

print(len(chunks))
print(len(embeddings))

def cosine_similarity(a, b):
    return (np.dot(b, a)/(np.linalg.norm(a)*np.linalg.norm(b, axis=1)))

def retrieve(question, k=3):
    query_vec = model.encode(question)
    scores = cosine_similarity(query_vec, embeddings)
    top_k_indices = np.argsort(scores)[::-1][:k]
    results = [(float(scores[index]), data[index]["paper"], data[index]["page"], data[index]["text"]) for index in top_k_indices ]
    return results

question = "Which individual feature or feature combination achieves the best (lowest) Equal Error Rate (EER %) when evaluated using the ASSERT model on the ADD 2023 FG-D test set, and what is its corresponding EER?"
target = "CQCC 68.29 64.17 26.81"
matching_indices = []
for idx, chunk in enumerate(data):
    if target.strip().lower() in chunk["text"].lower():
        matching_indices.append(idx)
        print(idx, chunk["paper"], chunk["page"], chunk["text"])

if not matching_indices:
    print("No single chunk contains the exact text")

all_results = retrieve(question, k=len(data))
for rank, (score, paper, page, text) in enumerate(all_results, start=1):
    if target.strip().lower() in text.lower():
        print(rank, f"{score:.4f}", paper, page)
print(all_results[:3])