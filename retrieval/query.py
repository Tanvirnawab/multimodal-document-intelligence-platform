import re

from pydantic import BaseModel

from extraction.structure import find_labels

_WANTS = {
    "visual": r"\b(charts?|graphs?|plots?|figures?|diagrams?|images?|pictures?|photos?|trend|curve|axis|bars?|pie|legend"
              r"|colou?rs?|illustrat\w+|flowchart)\b",
    "table": r"\b(tables?|rows?|columns?|how (much|many)|total|revenue|income|profit|cost|expenses?|percent\w*|average"
             r"|margin|assets|liabilities|cash flows?)\b",
    "compare": r"\b(compar\w+|versus|vs|differ\w*|between|change[ds]?|growth|grew|increase[ds]?|decrease[ds]?)\b",
}


class Query(BaseModel):
    text: str
    labels: list[str]
    pages: list[int]
    wants: set[str]


def analyse(question: str) -> Query:
    """Rules only, no model call. A wrong guess changes emphasis but never excludes a type."""
    pages = [int(n) for n in re.findall(r"\bpages?\s+(\d{1,4})\b", question, re.IGNORECASE)]
    wants = {name for name, pattern in _WANTS.items() if re.search(pattern, question, re.IGNORECASE)}
    return Query(text=question, labels=find_labels(question), pages=pages, wants=wants)
