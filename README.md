# Question Answering over Audio Deepfake Detection Papers (RAG)

Ask a question about three research papers. The system searches the papers, sends the best text pieces to an LLM, and returns an answer with the paper and page. If the answer is not in the retrieved text, it is told to say so.

## Papers

| Short name | File | Paper |
|---|---|---|
| `taylor` | `Paper1.pdf` | Taylor et al., *Why Do You Say It Like That? A Phoneme-level Framework for Explainable Speech Deepfake Detection* ([arXiv:2607.08586](https://arxiv.org/abs/2607.08586)) |
| `audeter` | `Paper2.pdf` | *AUDETER: A Large-scale Dataset for Deepfake Audio Detection in Open Worlds* (KDD 2026, [DOI](https://doi.org/10.1145/3770855.3817583)) |
| `yi` | `Paper3.pdf` | Yi et al., *Audio Deepfake Detection: A Survey* (2023, [arXiv:2308.14970](https://arxiv.org/abs/2308.14970)) |

## Pipeline

1. **Clean** (`clean.py`): extract text with PyMuPDF; remove headers, footers, page numbers, arXiv stamps and references (the AUDETER appendix is kept).
2. **Chunk** (`chunk.py`): 65 words with 13 words of overlap, page by page. This gives 508 chunks.
3. **Filter** (`junk_check.py`): drop chunks where more than 37% of characters are digits. 493 chunks remain.
4. **Embed** (`embed.py`): `all-MiniLM-L6-v2`. No vector database, because NumPy is enough for 493 chunks.
5. **Search** (`hybrid_search.py`): combine meaning search (cosine similarity) and keyword search (BM25). Each chunk gets `1 / (60 + rank)` from both lists. The top 10 are used.
6. **Answer** (`answer.py`): `gemini-3.5-flash-lite`, told to use only the given text, cite paper and page, and otherwise reply "I don't know from these papers".

## Setup

1. Install the packages:
   ```
   pip install -r requirements.txt
   ```
2. Create a file named `.env` in the project folder:
   ```
   GEMINI_API_KEY=your_key_here
   ```
3. The PDFs are not in this repo. Download them from the links above, put them in the project folder as `Paper1.pdf`, `Paper2.pdf` and `Paper3.pdf`. Run all commands from that folder.

## Run

Run in this order:

```
python clean.py            # cleaning tests
python chunk.py            # creates chunks.json
python junk_check.py       # creates chunks_clean.json
python embed.py            # creates embeddings.npy
python retrieve.py         # meaning search scores
python keyword_search.py   # keyword search scores
python hybrid_search.py    # hybrid search scores
python answer.py           # two example questions
python run_all.py          # all 18 questions, saved to answers.json
```

`run_all.py` skips questions already saved in `answers.json`. Rename that file to generate new answers.

## Files

| File | What it is |
|---|---|
| `clean.py` | Cleans the PDF text and runs 20 cleaning tests |
| `chunk.py` | Splits the clean text into chunks |
| `test_chunk.py` | Prints test cases for the chunking function (it also reruns `chunk.py`) |
| `junk_check.py` | Removes digit-heavy chunks |
| `embed.py` | Creates the embeddings |
| `retrieve.py` | Meaning search, test questions and scoring |
| `keyword_search.py` | BM25 keyword search |
| `hybrid_search.py` | Combined search |
| `answer.py` | Builds the prompt and calls Gemini, with retries |
| `run_all.py` | Answers all 18 questions |
| `test_gemini.py` | Checks that the API key works |
| `chunks.json` | All 508 chunks |
| `chunks_clean.json` | The 493 chunks used for search |
| `embeddings.npy` | One vector for each chunk in `chunks_clean.json`, in the same order |
| `answers.json` | The 18 answers and the chunks used for each |
| `questions_v1.txt`, `questions_v2.txt` | Test questions with expected answers (`v2` is the newer one; its page numbers start at 0) |
| `requirements.txt` | Python packages |

## Search results

I wrote 15 questions, 5 per paper. A search **hit** means a retrieved chunk from the correct paper contains a required text string.

| Chunks retrieved (k) | Meaning | Keyword | Hybrid |
|---|---|---|---|
| 1 | 3/15 | 4/15 | 6/15 |
| 3 | 6/15 | 7/15 | 7/15 |
| 5 | 7/15 | 8/15 | 9/15 |
| 10 | 7/15 | 11/15 | 10/15 |

- My starting point was meaning search with k=3: **6/15**.
- At the same k=10, hybrid improves on meaning search from **7/15 to 10/15**.
- Keyword search scored highest at k=10 (11/15). I chose hybrid because it uses both words and meaning. I **expect** it to handle different wording better, but I have not tested this.

## Answer results

Hybrid search, k=10. I judged each answer by hand. These are the labels from my **first run**.

| 15 answerable questions | Count | Questions |
|---|---|---|
| Correct | 8 | 1, 2, 3, 4, 5, 11, 12, 13 |
| Partly correct | 3 | 6, 8, 14 |
| Not answered (refused) | 4 | 7, 9, 10, 15 |

**3 unanswerable questions:** all 3 were refused, as they should be.

**I reran all 18 questions once.** Gemini's wording changed in 11 of 18 answers. Most labels stayed the same, but **Q3 flipped from correct to refused**. The second run gave 7 correct, 3 partly correct and 5 refused. All 3 unanswerable questions were refused again. I report the first run above and the second run here, so the result is not hidden. The answers are not stable yet. Setting the model temperature to 0 and relabelling all 18 answers is the next step.

The questions are in `retrieve.py`. The answers and the chunks used for each are in `answers.json`.

## What failed

| Question | What happened |
|---|---|
| Q3 | Correct in the first run (0.097), refused in the second. Table I is flattened into plain text, so the Spoof-CAM and Bona fide-CAM columns are mixed on the same line. The model cannot always tell which number belongs to which column, so this answer is not reliable. |
| Q6 | The text giving the paper's main reason was not retrieved, so the answer is incomplete. |
| Q7 | The needed text was not retrieved. |
| Q8 | The paper names intelligibility and naturalness. The answer says this first, then lists the second one as "Perceptual Quality". |
| Q9 | The needed table value was not retrieved. The reply also added an explanation before the refusal sentence. |
| Q10 | The answer **was** in the retrieved chunks, but the model refused. |
| Q14 | The answer left out CQCC, IMFCC, F0 and energy. The search test also missed this question. |
| Q15 | My digit filter removed the table row that holds the answer. |

## Limits

- Only 15 answerable and 3 unanswerable questions.
- I chose the settings using the same questions I score with.
- Some test strings were changed after I saw early results, and the filter threshold was chosen with the test questions in view.
- The questions use wording close to the papers, which may favour keyword search.
- A search hit does not prove the answer is correct.
- Answers were judged by one person (me).
- Three refusal tests do not show that the model will never make things up.
- Tables are flattened into plain text, so numbers can be hard to match to their columns.
- Real hyphens at line ends are lost during cleaning.
- The cleaning rules for the AUDETER appendix work only for that paper.
- I reran all 18 answers once and 11 of them changed wording. One label (Q3) changed from correct to refused, so single-run results are not stable.
- In the second run, Q3 had the model write its own reasoning inside the answer. The prompt does not stop this.