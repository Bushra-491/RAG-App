import json
import numpy as np
from sentence_transformers import SentenceTransformer

with open("chunks_clean.json", "r", encoding="utf-8") as f:
    data = json.load(f)

texts = [chunk["text"] for chunk in data]
print(len(texts))

model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)
print(embeddings.shape)

np.save("embeddings.npy", embeddings)
embeddings_loaded = np.load("embeddings.npy")
print(embeddings_loaded.shape)