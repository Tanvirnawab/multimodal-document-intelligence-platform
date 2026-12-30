import re

_LABEL = r"\b(table|figure|fig|chart|exhibit|diagram)\b\.?\s*((?:(?:[a-z]-?)?\d+(?:[.\-]\d+)*[a-z]?|[ivx]+)\b)"
_NUMBERED = re.compile(r"^(\d{1,2}(?:\.\d+)*)\.?\s+\S")


def find_labels(text: str) -> list[str]:
    """Every reference such as "Table 12" or "Fig. 3a", normalised to "table 12" and "figure 3a"."""
    found = re.findall(_LABEL, text, re.IGNORECASE)
    return [f"{'figure' if kind.lower() == 'fig' else kind.lower()} {number.lower()}" for kind, number in found]


def parse_label(caption: str) -> str:
    """The label a caption starts with, or an empty string."""
    match = re.match(r"\s*" + _LABEL, caption, re.IGNORECASE)
    return find_labels(match.group())[0] if match else ""


class SectionTracker:
    """Keeps the current heading path across page batches."""

    def __init__(self):
        self._stack: list[tuple[int, str]] = []

    @property
    def path(self) -> list[str]:
        return [text for _, text in self._stack]

    def heading(self, text: str, level: int = 1) -> None:
        # Layout models often report every PDF heading as level 1; numbering is more reliable.
        if match := _NUMBERED.match(text):
            level = match.group(1).count(".") + 1
        self._stack = [item for item in self._stack if item[0] < level] + [(level, text)]
