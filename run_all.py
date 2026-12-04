import json
import os
import time
from hybrid_search import hybrid_retrieve
from answer import build_prompt, ask_gemini
from retrieve import ground_truth_questions, unanswerable_questions

all_questions = []
q_text = [q[2] for q in ground_truth_questions]
all_questions.extend(q_text)
all_questions.extend(unanswerable_questions)

print(len(all_questions))

if os.path.exists("answers.json"):
    with open("answers.json",  "r", encoding = "utf-8") as f:
        records = json.load(f)
else:
    records = []
saved_numbers = {item["number"] for item in records}
for q_num, question in enumerate(all_questions, start=1):
    if q_num in saved_numbers: 
        continue
    results = hybrid_retrieve(question, k=10)
    prompt = build_prompt(question, results)
    answer_text = ask_gemini(prompt)
    if not answer_text:
        print("No answer found", q_num)
        continue
    else:
        chunks = [{"paper": paper, "page": page, "text": text} for _score, paper, page, text in results]
        records.append({"number": q_num, "question": question, "answer": answer_text, "chunks": chunks})
        with open("answers.json", "w", encoding = "utf-8") as file:
            json.dump(records, file, indent=2)
        time.sleep(5)
   