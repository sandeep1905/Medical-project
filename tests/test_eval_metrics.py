from eval.metrics import chunk_group_id, context_precision, hit_at_k, is_refusal, mrr


def make_hit(chunk_id):
    return {"chunk_id": chunk_id, "text": "", "distance": 0.1, "metadata": {}}


def test_chunk_group_id_strips_trailing_index():
    assert chunk_group_id("collection__doc-3-0") == "collection__doc-3"
    assert chunk_group_id("collection__doc-3-2") == "collection__doc-3"


def test_hit_at_k_true_when_expected_group_present():
    hits = [make_hit("a-0-0"), make_hit("b-1-0"), make_hit("c-2-0")]
    assert hit_at_k(hits, "b-1") is True
    assert hit_at_k(hits, "z-9") is False


def test_hit_at_k_none_when_no_expected_group():
    assert hit_at_k([make_hit("a-0-0")], None) is None


def test_mrr_rewards_earlier_rank():
    hits = [make_hit("a-0-0"), make_hit("b-1-0"), make_hit("c-2-0")]
    assert mrr(hits, "a-0") == 1.0
    assert mrr(hits, "b-1") == 0.5
    assert mrr(hits, "z-9") == 0.0


def test_context_precision_counts_relevant_fraction():
    hits = [make_hit("a-0-0"), make_hit("a-0-1"), make_hit("b-1-0"), make_hit("c-2-0")]
    assert context_precision(hits, "a-0") == 0.5


def test_is_refusal_detects_configured_markers():
    assert is_refusal("I don't have enough verified information to answer that.")
    assert not is_refusal("Kidney stones are treated with hydration and pain control.")
