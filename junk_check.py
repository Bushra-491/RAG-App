import json

Threshold = 0.37
with open("chunks.json", "r", encoding = "utf-8") as file:
    data = json.load(file)

print(f"Total chunks loaded: {len(data)}")
print("Sample chunk:", data[0])

def digit_share(text):
    if not text:
        return 0.0
    digit_count = sum(1 for ch in text if ch.isdigit())
    return digit_count / len(text)

results = []
for idx, chunk in enumerate(data):
    share = digit_share(chunk["text"])
    results.append((share, chunk["paper"], chunk["page"], idx))
count = sum(1 for item in results if item[0] > Threshold)
print(f"Chunks in which digit share is greater than {Threshold}:",count)

results.sort(reverse=True)
for share, paper, page, idx in results[:10]:
    print(f"Share: {share:.4f}, Paper: {paper}, Page: {page}, Index: {idx}")

kept = [chunk for chunk in data if digit_share(chunk["text"]) <= Threshold]
print(f"Chunks kept after filtering: {len(kept)}")

with open("chunks_clean.json", "w", encoding="utf-8") as out_file:
    json.dump(kept, out_file, ensure_ascii=False, indent=2)

with open("chunks_clean.json", "r", encoding="utf-8") as in_file:
    clean_data = json.load(in_file)

print(f"Total chunks loaded from cleaned file: {len(clean_data)}")
print("Sample cleaned chunk:", clean_data[0])
