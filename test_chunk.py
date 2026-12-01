from chunk import chunk_words


def show(chunks):
    for i, chunk in enumerate(chunks):
        words = chunk.split()
        print(i, words[0], words[-1], len(words))


def run_tests():
    # Baseline: 500 words, size=100, overlap=20 -> 6 chunks
    text = " ".join(f"w{i}" for i in range(500))
    show(chunk_words(text, 100, 20))

    # Case 1: Fewer words (50) than size (100) -> 1 chunk of 50 words
    print("=" * 20)
    t1 = " ".join(f"w{i}" for i in range(50))
    show(chunk_words(t1, 100, 20))

    # Case 2: Exact match (100 words) -> 1 chunk of 100 words
    print("=" * 20)
    t2 = " ".join(f"w{i}" for i in range(100))
    show(chunk_words(t2, 100, 20))

    # Case 3: Just over size (101 words) -> chunk 0 (100 words), chunk 1 (21 words: w80..w100)
    print("=" * 20)
    t3 = " ".join(f"w{i}" for i in range(101))
    show(chunk_words(t3, 100, 20))

    # Case 4: Empty/whitespace-only text -> 0 chunks
    print("=" * 20)
    show(chunk_words(" ", 100, 20))

    # Case 5: overlap > size -> raises ValueError
    print("=" * 20)
    try:
        show(chunk_words(text, 100, 120))
    except ValueError as e:
        print("Error:", e)

    # Case 6: overlap == size -> raises ValueError
    print("=" * 20)
    try:
        t5 = " ".join(f"w{i}" for i in range(200))
        show(chunk_words(t5, 100, 100))
    except ValueError as e:
        print("Error:", e)


if __name__ == "__main__":
    run_tests()