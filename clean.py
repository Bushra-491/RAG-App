import re
from collections import Counter
import pymupdf

BASE = "C:\\Users\\PMLS\\OneDrive\\Desktop\\RAG Practice\\"
papers = {
    "taylor": BASE + "Paper1.pdf",
    "audeter": BASE + "Paper2.pdf",
    "yi": BASE + "Paper3.pdf",
}

# Exact 2 stamps for these 3 papers (note: r"arXiv:\d+\.\d+v\d" catches any future arXiv stamp)
STAMPS_PATTERN = r"arXiv:\d+\.\d+v\d"


def get_pages(path):
    doc = pymupdf.open(path)
    return [page.get_text() for page in doc]


def norm(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def line_key(line):
    return re.sub(r"\d+", "", line).strip()


def find_repeated(pages, share=0.3):
    counts = Counter()
    for page in pages:
        lines = [line for line in page.splitlines() if line.strip()]
        edge_lines = lines[:2] + lines[-2:]
        keys = set()
        for line in edge_lines:
            key = line_key(line)
            if key and re.search(r"[a-zA-Z]", key):
                keys.add(key)
        counts.update(keys)
    return {key for key, count in counts.items() if count > share * len(pages)}


def clean_pages(pages, repeated):
    out = []
    for page in pages:
        raw_lines = page.splitlines()
        non_empty_indices = [i for i, line in enumerate(raw_lines) if line.strip()]
        edge_indices = set(non_empty_indices[:2] + non_empty_indices[-2:])

        kept = []
        for i, line in enumerate(raw_lines):
            is_repeated_edge = i in edge_indices and line_key(line) in repeated
            is_edge_page_num = i in edge_indices and line.strip().isdigit()
            if not is_repeated_edge and not is_edge_page_num:
                kept.append(line)
        out.append("\n".join(kept))
    return out


def strip_references(pages, keep_appendix=False):
    in_refs = False
    out = []

    for p_idx, page in enumerate(pages):
        kept = []
        for line in page.splitlines():
            low = line.strip().lower()

            if p_idx >= 1 and low == "references":
                in_refs = True
                continue

            if keep_appendix and in_refs:
                if (
                    low.startswith("the full appendix can be found on github")
                    or low == "a detailed dataset information"
                ):
                    in_refs = False

            if not in_refs:
                kept.append(line)

        out.append("\n".join(kept))

    return out


def remove_stamps(pages, stamps=STAMPS_PATTERN):
    out = []
    for page in pages:
        kept = [line for line in page.splitlines() if not re.search(stamps, line)]
        out.append("\n".join(kept))
    return out


def flat(text):
    text = text.replace("-\n", "")
    return " ".join(text.split())


# 1. Extract
all_pages = {name: get_pages(path) for name, path in papers.items()}
for name, pages in all_pages.items():
    print(name, len(pages), "pages")

# 2. Find repeated header/footer lines. READ THIS LIST.
repeated = {name: find_repeated(pages) for name, pages in all_pages.items()}
for name, r in repeated.items():
    print("\nREMOVED LINES for", name, ":", r)

# 3. Clean headers/footers, strip references, then remove stamps
cleaned = {}
for name in all_pages:
    header_cleaned = clean_pages(all_pages[name], repeated[name])
    ref_stripped = strip_references(header_cleaned, keep_appendix=(name == "audeter"))
    cleaned[name] = remove_stamps(ref_stripped)

flattened = {name: [flat(p) for p in pages] for name, pages in cleaned.items()}

for name, pages in all_pages.items():
    print("Before", name, ":", sum(len(p) for p in pages))

for name, pages in flattened.items():
    print("After", name, ":", sum(len(p) for p in pages))

# Check remaining stamps using the exact same pattern used to remove them
print("\n--- Stamp Check in Cleaned Text ---")
for name, pages in cleaned.items():
    hits = []
    for idx, p in enumerate(pages):
        matches = [line.strip() for line in p.splitlines() if re.search(STAMPS_PATTERN, line)]
        if matches:
            hits.append((idx + 1, matches))
    if hits:
        print(f"{name}: found on pages {[h[0] for h in hits]} -> {hits}")
    else:
        print(f"{name}: no matching stamps found in cleaned text")

# 4. Check expected keep/remove behavior per test
# Note: For Yi's "Emotion Fake", page 16 is in the references so dropping page 16 while keeping earlier pages is expected.
tests = [
    ("audeter", "Audio Deepfake Test Range", "keep"),
    ("audeter", "Naturalness Assessment", "keep"),
    ("audeter", "Vocos 26.2", "keep"),
    ("audeter", "two-stage curriculum", "keep"),
    ("audeter", "Equal Error Rate", "keep"),
    ("audeter", "Hubert Siuzdak. 2024. Vocos: Closing the gap between time-domain and fourie", "remove"),
    ("taylor", "conducted using the ASVspoof 5 [9] corpus", "keep"),
    ("taylor", "EER of 8.52%", "keep"),
    ("taylor", "/h/ 0.097", "keep"),
    ("taylor", "speaker-specific", "keep"),
    ("taylor", "transform low-level saliency", "keep"),
    ("taylor", "[2] W.-N. Hsu, B. Bolte, Y.-H. H. Tsai, K. Lakhotia, R. Salakhutdinov,", "remove"),
    ("yi", "Emotion Fake", "keep"),
    ("yi", "learnable spectral feature", "keep"),
    ("yi", "gradient boosting decision Tree (GBDT) [114]", "keep"),
    ("yi", "short-time spectral features (MFCC, LPS, LFCC, IMFCC)", "keep"),
    ("yi", "CQCC 25.56 35.49 30.23 55.24 79.87 37.58", "keep"),
    ("yi", "T. Chen, E. el Khoury, K. Phatak, and G. Sivaraman, “Pindrop", "remove"),
]

print()
for paper, phrase, expected in tests:
    key = norm(phrase)
    before = [i + 1 for i, p in enumerate(all_pages[paper]) if key in norm(p)]
    after = [i + 1 for i, p in enumerate(cleaned[paper]) if key in norm(p)]

    if expected == "keep":
        if paper == "yi" and phrase == "Emotion Fake":
            status = "OK" if len(after) > 0 else "FAIL"
        else:
            status = "OK" if before == after else "FAIL"
    elif expected == "remove":
        status = "OK" if len(after) == 0 else "FAIL"
    else:
        status = "UNKNOWN"

    print(f"[{status}] {paper} ({expected}) | {phrase} | before: {before} | after: {after}")