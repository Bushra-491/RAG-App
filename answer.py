from hybrid_search import hybrid_retrieve
import os
from dotenv import load_dotenv
from google import genai
import time

load_dotenv()
key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=key)

def build_prompt(question, results):
    context_blocks = []
    for (_score, paper, page, text) in results:
        context_blocks.append(f"Paper: {paper} | Page: {page}\n{text}")
    context = "\n\n".join(context_blocks)
    prompt = f"""Rules:
1. Use only the provided context, not your own outside knowledge.
2. If the answer is not in the context, reply with exactly: I don't know from these papers
3. Name the paper and page for each answer.

Context:
{context}

Question:
{question}"""
    
    return prompt

def ask_gemini(prompt):
    for attempt in range(5):
        try:
            response = client.models.generate_content(model="models/gemini-3.5-flash-lite", contents=prompt)
            return response.text
        except Exception as e:
            print(attempt+1, e)
            wait = 5 * (attempt + 1)
            time.sleep(wait)
    return None

if __name__ == "__main__":
    questions  = ["What pooled EER did the detector get on the ASVspoof 5 evaluation set?",
                "What EER did RawNet2 get on the ASVspoof 5 dataset?"]
    for question in questions:
        q_results = hybrid_retrieve(question, k=10)
        q_prompt = build_prompt(question, q_results)
        print(q_prompt[-200:])
        answer = ask_gemini(q_prompt)
        print(f"\nQuestion: {question}")
        print(answer)

