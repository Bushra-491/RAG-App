import json
from collections import Counter
from sentence_transformers import SentenceTransformer
from pathlib import Path
from clean import build_clean_text, papers

# size=65, overlap=13 (20%):
# - Averages ~105 tokens, aligning with all-MiniLM-L6-v2's 128-token training sequence length.
# - Keeps worst-case dense technical chunks at 248 tokens (< 256 default truncation limit), avoiding any silent data loss.
SIZE = 65
OVERLAP = 13  # 20% of SIZE; aligns ~105 avg tokens near 128-token training length and stays under 256 max

model = SentenceTransformer("all-MiniLM-L6-v2")
_, _, flattened = build_clean_text(papers)


def chunk_words(page_text, size, overlap):
    if overlap >= size:
        raise ValueError("Overlap must be smaller than size.")
    words = page_text.split()
    chunks = []
    for i in range(0, len(words), size - overlap):
        chunk = " ".join(words[i : i + size])
        chunks.append(chunk)
        if i + size >= len(words):
            break
    return chunks


records = []
for name, pages in flattened.items():
    for page_num, page_text in enumerate(pages, start=1):
        page_chunks = chunk_words(page_text, SIZE, OVERLAP)
        for chunk in page_chunks:
            records.append({"paper": name, "page": page_num, "text": chunk})

print(f"Total chunks: {len(records)}")
counts_per_paper = Counter(record["paper"] for record in records)
for paper_name, count in counts_per_paper.items():
    print(f"{paper_name}: {count}")

token_count = []
for rec in records:
    encoded = model.tokenizer(rec["text"])
    token_count.append(len(encoded["input_ids"]))

average_tokens = sum(token_count) / len(token_count)
maximum_tokens = max(token_count)
print(f"Average tokens per chunk: {average_tokens:.2f}")
print(f"Maximum tokens in a chunk: {maximum_tokens}")
print(f"Chunks exceeding 256 tokens: {sum(1 for c in token_count if c > 256)}")

small_chunks = [r for r in records if len(r["text"].split()) < SIZE // 2]
print(len(small_chunks), f"chunks with fewer than {SIZE / 2} words")
for c in small_chunks[:3]:
    print("Paper:", c["paper"])
    print("Page:", c["page"])
    print("Word Count:", len(c["text"].split()))
    print("Text:", c["text"])

BASE = Path(__file__).resolve().parent

with open(BASE / "chunks.json", "w", encoding="utf-8") as f:
    json.dump(records, f, indent=2)

print(f"Saved {len(records)} chunks to chunks.json")

taylor_records = [r for r in records if r["paper"] == "taylor"][:3]
for i, rec in enumerate(taylor_records, start=1):
    words = rec["text"].split()
    preview = " ".join(words[:15])
    print(f"===== taylor paper chunk {i} =====")
    print("Paper:", rec["paper"])
    print("Page:", rec["page"])
    print("Word Count:", len(words))
    print("First 15 words:", preview)