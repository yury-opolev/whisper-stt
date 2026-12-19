import pytest

from evaluation import metrics


def test_normalization_ignores_case_punctuation_and_yo():
    assert metrics.words("Привет, Мир! Ёлка.") == ["привет", "мир", "елка"]
    assert metrics.words("It's  FINE.") == ["it's", "fine"]


def test_identical_text_has_zero_errors():
    assert metrics.word_errors("the cat sat", "The cat sat.") == (0, 3)


def test_substitution_deletion_and_insertion_each_count_once():
    assert metrics.word_errors("a b c", "a x c") == (1, 3)
    assert metrics.word_errors("a b c", "a c") == (1, 3)
    assert metrics.word_errors("a b c", "a b c d") == (1, 3)


def test_empty_hypothesis_is_all_deletions():
    assert metrics.word_errors("a b", "") == (2, 2)


def test_empty_reference_is_not_scoreable():
    with pytest.raises(ValueError):
        metrics.word_errors("...", "x")


def test_stock_phrase_on_a_short_reference_is_a_hallucination():
    assert metrics.is_hallucination("ok", "thank you for watching this video") is True


def test_faithful_transcript_is_not_a_hallucination():
    assert metrics.is_hallucination("one two three four", "one two three for") is False


def test_looping_output_is_a_hallucination():
    assert metrics.is_hallucination("go on", "go on " * 3 + "so so so so so so so so") is True


def test_empty_output_is_a_miss_not_a_hallucination():
    assert metrics.is_hallucination("hello", "") is False


def test_percentile_uses_nearest_rank():
    assert metrics.percentile([5.0, 1.0, 3.0, 2.0, 4.0], 50) == 3.0
    assert metrics.percentile([1.0, 2.0, 3.0, 4.0], 95) == 4.0
    with pytest.raises(ValueError):
        metrics.percentile([], 50)
