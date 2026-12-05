import re
from collections import Counter
from pathlib import Path
import pymupdf

BASE = Path(__file__).resolve().parent
papers = {
    "taylor": str(BASE / "Paper1.pdf"),
    "audeter": str(BASE / "Paper2.pdf"),
    "yi": str(BASE / "Paper3.pdf"),
}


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

def build_clean_text(paper_paths):
    # 1. Extract
    all_pages = {name: get_pages(path) for name, path in paper_paths.items()}

    # 2. Find repeated header/footer lines
    repeated = {name: find_repeated(pages) for name, pages in all_pages.items()}

    # 3. Clean headers/footers, strip references, then remove stamps
    cleaned = {}
    for name in all_pages:
        header_cleaned = clean_pages(all_pages[name], repeated[name])
        ref_stripped = strip_references(header_cleaned, keep_appendix=(name == "audeter"))
        cleaned[name] = remove_stamps(ref_stripped)

    flattened = {name: [flat(p) for p in pages] for name, pages in cleaned.items()}
    return all_pages, repeated, flattened


if __name__ == "__main__":
    all_pages, repeated, flattened = build_clean_text(papers)

    for name, pages in all_pages.items():
        print(name, len(pages), "pages")

    for name, r in repeated.items():
        print("\nREMOVED LINES for", name, ":", r)

    for name, pages in all_pages.items():
        print("Before", name, ":", sum(len(p) for p in pages))

    for name, pages in flattened.items():
        print("After", name, ":", sum(len(p) for p in pages))

    # 3. Check expected keep/remove behavior per test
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
        ("taylor", "arXiv:2607.08586v2  [eess.AS]  27 Sep 2026", "remove"),
        ("yi", "GAT to model complicated", "keep"),
        ("yi", "learnable spectral feature", "keep"),
        ("yi", "gradient boosting decision Tree (GBDT) [114]", "keep"),
        ("yi", "short-time spectral features (MFCC, LPS, LFCC, IMFCC)", "keep"),
        ("yi", "CQCC 25.56 35.49 30.23 55.24 79.87 37.58", "keep"),
        ("yi", "arXiv:2308.14970v1  [cs.SD]  29 Aug 2023", "remove"),
        ("yi", "T. Chen, E. el Khoury, K. Phatak, and G. Sivaraman, “Pindrop", "remove"),
    ]

    print()
    for paper, phrase, expected in tests:
        key = norm(phrase)
        before = [i + 1 for i, p in enumerate(all_pages[paper]) if key in norm(p)]
        after = [i + 1 for i, p in enumerate(flattened[paper]) if key in norm(p)]

        if expected == "keep":
            status = "OK" if before == after else "FAIL"
        elif expected == "remove":
            status = "OK" if len(after) == 0 else "FAIL"
        else:
            status = "UNKNOWN"

        print(f"[{status}] {paper} ({expected}) | {phrase} | before: {before} | after: {after}")