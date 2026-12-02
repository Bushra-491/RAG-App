import json
import numpy as np
from sentence_transformers import SentenceTransformer

with open("chunks_clean.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)
embeddings = np.load("embeddings.npy")
print(len(chunks))
print(len(embeddings))

model  = SentenceTransformer('all-MiniLM-L6-v2')

def cosine_similarity(a, b):
    return (np.dot(b, a)/(np.linalg.norm(a)*np.linalg.norm(b, axis=1)))

question = model.encode("What pooled EER did the detector get on the ASVspoof 5 evaluation set?")
score = cosine_similarity(question, embeddings)
print(len(score))
print(score.max())


def retrieve(question, k=3):
    query_vec = model.encode(question)
    scores = cosine_similarity(query_vec, embeddings)
    top_k_indices = np.argsort(scores)[::-1][:k]
    results = [(float(scores[index]), chunks[index]["paper"], chunks[index]["page"], chunks[index]["text"]) for index in top_k_indices ]
    return results

ground_truth_questions = [
    # Paper 1: Why Do You Say It Like That? A Phoneme-level Framework for Explainable Speech Deepfake Detection
    ("taylor", " ASVspoof 5 [9] corpus", "In the phoneme-level explainable detection paper, which datasets are used in the experiment?"),
    ("taylor", "EER of 8.52%", "What pooled EER did the detector get on the ASVspoof 5 evaluation set?"),
    ("taylor", "/h/ 0.097", "What is the bona fide-CAM effect size for the phoneme /h/?"),
    ("taylor", "speaker-specific acoustic characteristics", "Instead of relying on universal phonemes, how does the analyzed detector adapt to individual speakers?"),
    ("taylor", "can transform low-level saliency into interpretable insights for systematic analysis", "Tell the overall findings of the phoneme-level explainable detection paper??"),

    # Paper 2: AUDETER: A Large-scale Dataset for Deepfake Audio Detection in Open Worlds
    ("audeter", "Audio Deepfake Test Range", "Why was there need to propose AUDETER Dataset??"),
    ("audeter", "Equal Error Rate", "What is EER based on Paper \"AUDETER: A Large-scale Dataset for Deepfake Audio Detection in Open Worlds\"??"),
    ("audeter", "Intelligibility Assessment", "How many types of assessments were conducted on the dataset AUDETER to ensure data quality, name them??"),
    ("audeter", "Vocos 26.2 6.2", "What is Vocos “Voc Avg” on CS Train??"),
    ("audeter", "two stage curriculum training strategy", "What are the proposed baseline methods?"),

    # Paper 3: Audio Deepfake Detection: A Survey
    ("yi", "Partially Fake", "Name the types of Audio Deepfake?"),
    ("yi", "learnable spectral features", "What are deep features and name the categories of deep features??"),
    ("yi", "gradient boosting decision Tree (GBDT)", "What are the traditional classification approaches?"),
    ("yi", "short-time spectral", "what are the evaluated features??"),
    ("yi", "CQCC 68.29 64.17 26.81", "Which individual feature or feature combination achieves the best (lowest) Equal Error Rate (EER %) when evaluated using the ASSERT model on the ADD 2023 FG-D test set, and what is its corresponding EER?"),
]

hits = 0
for q_num, (expected_paper, must_contain, q_text) in enumerate(ground_truth_questions, start=1):
    results = retrieve(q_text, k=3)
    target = must_contain.lower()
    matched_rank = None
    for rank, (score, paper, page, text) in enumerate(results, start=1):
        if target in text.lower():
            matched_rank = rank
            break

    if matched_rank is not None:
        hits += 1
        status = f"HIT (rank {matched_rank})"
    else:
        status = "MISS"

    print(f"Q{q_num:02d} [{expected_paper}] -> {status} | must contain: '{must_contain}'")
    for rank, (score, paper, page, text) in enumerate(results, start=1):
        preview = " ".join(text.split()[:20])
        print(f"    #{rank}: {score:.4f} | {paper} p.{page} | {preview}")

print(f"\nBaseline Must-Contain Score: {hits}/15")

unanswerable_questions = [
    "What is the weather in Lahore?",
    "What accuracy did AASIST get on FakeAVCeleb?",
    "What EER did RawNet2 get on the ASVspoof 5 dataset?",
]

print("\nUnanswerable Questions (Top Score Only):")
for q in unanswerable_questions:
    top_score = retrieve(q, k=1)[0][0]
    print(f"  {top_score:.4f} -> {q}")