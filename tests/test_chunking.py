from src.ingest import clean_text, split_into_chunks


def test_clean_text_collapses_whitespace_and_blank_lines():
    raw = "Line one.\n\n\n   Line   two.\t\t"
    assert clean_text(raw) == "Line one.\nLine two."


def test_split_into_chunks_short_text_stays_single_chunk():
    text = " ".join(["word"] * 50)
    chunks = split_into_chunks(text, size=280, overlap=40)
    assert chunks == [text]


def test_split_into_chunks_long_text_splits_with_overlap():
    words = [f"w{i}" for i in range(700)]
    text = " ".join(words)
    chunks = split_into_chunks(text, size=280, overlap=40)

    assert len(chunks) > 1

    seen = set()
    for c in chunks:
        seen.update(c.split())
    assert seen == set(words)

    first_words = chunks[0].split()
    second_words = chunks[1].split()
    overlap = set(first_words[-40:]) & set(second_words[:40])
    assert len(overlap) > 0


def test_split_into_chunks_terminates_with_bounded_count():
    text = " ".join(["word"] * 1000)
    chunks = split_into_chunks(text, size=280, overlap=40)
    assert 1 < len(chunks) < 20
