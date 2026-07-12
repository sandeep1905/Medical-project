from src.generate import build_context_block, build_prompt


def make_hit(text, focus="Test Focus"):
    return {"text": text, "metadata": {"focus": focus}}


def test_build_context_block_numbers_and_labels_passages():
    hits = [make_hit("first passage", "Focus A"), make_hit("second passage", "Focus B")]
    block = build_context_block(hits)
    assert "[1] (Focus A) first passage" in block
    assert "[2] (Focus B) second passage" in block


def test_build_prompt_includes_question_and_context():
    hits = [make_hit("kidney stones info")]
    prompt = build_prompt("What are kidney stones?", hits)
    assert "What are kidney stones?" in prompt
    assert "kidney stones info" in prompt
    assert "Answer (with citations" in prompt
