"""Word-error and hallucination metrics over normalized words."""
import math
import re

_WORD = re.compile(r"[\w']+", re.UNICODE)
_LOOP_REPEATS = 4


def words(text: str) -> list[str]:
    return _WORD.findall(text.casefold().replace("ё", "е"))


def _edit_distance(ref: list[str], hyp: list[str]) -> int:
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i]
        for j, h in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h)))
        previous = current
    return previous[-1]


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    ref = words(reference)
    if not ref:
        raise ValueError("reference has no words")
    return _edit_distance(ref, words(hypothesis)), len(ref)


def _loops(hyp: list[str]) -> bool:
    grams = [tuple(hyp[i : i + 3]) for i in range(len(hyp) - 2)]
    return any(grams.count(g) >= _LOOP_REPEATS for g in set(grams))


def is_hallucination(reference: str, hypothesis: str) -> bool:
    """Output far longer than what was said, or a repeating loop. Empty output is a miss, not this."""
    ref, hyp = words(reference), words(hypothesis)
    if not hyp:
        return False
    return len(hyp) > 1.5 * len(ref) + 2 or _loops(hyp)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]