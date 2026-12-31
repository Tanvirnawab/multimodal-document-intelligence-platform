import re
import unicodedata
from collections import Counter
from decimal import Decimal

from generation.answer import _numbers
from generation.calc import SCALES


def edit_distance(a, b) -> int:
    """Levenshtein distance between two sequences."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        current = [i]
        for j, y in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def _clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def cer(truth: str, output: str) -> float:
    truth, output = _clean(truth), _clean(output)
    return edit_distance(truth, output) / max(1, len(truth))


def wer(truth: str, output: str) -> float:
    truth_words, output_words = _clean(truth).split(), _clean(output).split()
    return edit_distance(truth_words, output_words) / max(1, len(truth_words))


def cell_prf(truth: list[list[str]], output: list[list[str]]) -> tuple[float, float, float]:
    """Precision, recall and F1 of non-empty cells. A cell counts only in the right row and column."""
    def cells(rows):
        return {(r, c, _clean(text)) for r, row in enumerate(rows) for c, text in enumerate(row) if text.strip()}

    expected, found = cells(truth), cells(output)
    correct = len(expected & found)
    precision, recall = correct / max(1, len(found)), correct / max(1, len(expected))
    return precision, recall, 2 * precision * recall / (precision + recall) if correct else 0.0


def gold_groups(question: dict) -> list[set]:
    """Pages that must be found. With `any_page`, one of the listed pages per document is enough."""
    pages = question["gold_pages"]
    if not question.get("any_page"):
        return [{page} for page in pages]
    return [group for doc in question["docs"] if (group := {p for p in pages if p.rsplit(":", 1)[0] == doc})]


def coverage(groups: list[set], pages: set) -> float:
    return sum(bool(group & pages) for group in groups) / len(groups)


def recall_at_k(groups: list[set], ranked: list, k: int) -> float:
    return coverage(groups, set(ranked[:k]))


def precision_at_k(gold: set, ranked: list, k: int) -> float:
    return len(gold & set(ranked[:k])) / k


def mrr(gold: set, ranked: list) -> float:
    return next((1 / rank for rank, item in enumerate(ranked, start=1) if item in gold), 0.0)


def answer_correct(question: dict, answer: str) -> bool:
    """`number`: the first number must match in value and scale. `text`: an accepted form must appear as whole words."""
    if question["answer_type"] == "number":
        numbers = _numbers(answer)
        if not numbers:
            return False
        _, value, scale = numbers[0]
        expected = Decimal(str(question["answer"]))
        unit = SCALES[question.get("unit", "")]
        allowed = abs(expected) * Decimal(str(question.get("tolerance", 0.005)))
        if (exponent := expected.as_tuple().exponent) < 0:  # a decimal reference is itself rounded
            allowed = max(allowed, Decimal(5).scaleb(exponent - 1))
        # The sign may be carried by a word such as "fell", so magnitudes are compared.
        candidates = {abs(value * scale / unit)} | ({abs(value)} if scale == 1 else set())
        return any(abs(candidate - abs(expected)) <= allowed for candidate in candidates)
    accepted = question["answer"] if isinstance(question["answer"], list) else [question["answer"]]
    return any(re.search(rf"(?<!\w){re.escape(_clean(a).lower())}(?!\w)", _clean(answer).lower()) for a in accepted)


def citation_scores(groups: list[set], cited: set) -> tuple[float, float]:
    """Share of cited pages that are gold, and share of required pages that are cited."""
    correct = len(set().union(*groups) & cited)
    return correct / len(cited) if cited else 0.0, coverage(groups, cited)


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(share * (len(ordered) - 1)))] if ordered else 0.0


def by_category(rows: list[dict], field: str) -> dict[str, float]:
    totals, counts = Counter(), Counter()
    for row in rows:
        for name in (row["category"], "all"):
            totals[name] += row[field]
            counts[name] += 1
    return {name: totals[name] / counts[name] for name in counts}
