"""Generate reports whose every answer is known, with the questions about them.

Chart values appear only in the charts, so a system that cannot read charts cannot answer the chart questions.
Run: python -m evaluation.make_docs
"""
import hashlib
import io
import json
import random
from pathlib import Path

import pymupdf
import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import getSampleStyleSheet  # noqa: E402
from reportlab.platypus import Image as Picture  # noqa: E402
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

HERE = Path(__file__).parent
STYLES = getSampleStyleSheet()
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]

# name, headquarters, chief executive, founded, auditor, acquisition, risk, segments, products, process
COMPANIES = {
    "test": [
        ("Northwind Optics", "Tampere", "Elena Marsh", 1968, "Calder & Finch", "Lumen Forge",
         "a shortage of germanium", ["Lenses", "Sensors", "Services"], ["Aria", "Borealis", "Cirrus", "Delta"],
         ["Grinding", "Polishing", "Coating", "Inspection"]),
        ("Halden Marine", "Bergen", "Tomas Reyes", 1951, "Orrin Pike", "Skerry Robotics",
         "stricter ballast water rules", ["Vessels", "Repairs", "Charters"], ["Gannet", "Heron", "Ibis", "Jaeger"],
         ["Design", "Welding", "Outfitting", "Sea trials"]),
        ("Verdant Foods", "Utrecht", "Priya Nolan", 1987, "Marlow Stead", "Oat & Alder",
         "volatile cocoa prices", ["Snacks", "Beverages", "Ingredients"], ["Kelp", "Lentil", "Millet", "Nori"],
         ["Milling", "Blending", "Baking", "Packing"]),
        ("Castellan Rail", "Leipzig", "Jonas Whitlock", 1934, "Everard Quill", "Signal Harbour",
         "delays in certifying new signalling", ["Rolling stock", "Maintenance", "Software"],
         ["Onyx", "Pearl", "Quartz", "Ruby"], ["Casting", "Assembly", "Calibration", "Commissioning"]),
    ],
    "tuning": [
        ("Basalt Energy", "Reykjavik", "Mira Colton", 1972, "Hobb & Lane", "Geyser Labs",
         "drilling permit delays", ["Geothermal", "Grid", "Consulting"], ["Sable", "Tundra", "Umber", "Violet"],
         ["Survey", "Drilling", "Testing", "Connection"]),
    ],
}
SCANNED = "Castellan Rail"
REAL = {
    "p60-282": "e6cf145cb10b5d037f5e77fa199d2e558bfe24f76273f385e9767c2eabba1cbf",
    "p60-284": "9902553fea5ba7b48763437d669fcaccb2d7707f209d32c4fc0d742a3d9fc3df",
}


def slug(name: str) -> str:
    return name.lower().replace(" ", "-")


def facts(company: tuple) -> dict:
    name = company[0]
    rng = random.Random(name)
    revenue = [rng.randrange(1200, 4000)]
    for _ in range(2):
        revenue.append(round(revenue[-1] * rng.uniform(0.92, 1.18)))
    shares = [rng.uniform(0.2, 1) for _ in range(3)]
    segments = [round(revenue[-1] * share / sum(shares)) for share in shares[:2]]
    segments.append(revenue[-1] - sum(segments))
    pie = rng.sample(range(12, 34), 3)
    return {
        "revenue": revenue, "operating": [round(r * rng.uniform(0.08, 0.2)) for r in revenue],
        "net": [round(r * rng.uniform(0.03, 0.07)) for r in revenue], "segments": segments,
        "staff": dict(zip(["Europe", "Asia", "Americas"], rng.sample(range(400, 6000), 3))),
        "patents": rng.randrange(80, 900), "price": rng.randrange(40, 400),
        "orders": rng.sample(range(210, 980), 4),
        "customers": rng.sample(range(20, 95, 5), 6), "satisfaction": rng.sample(range(40, 97, 8), 4),
        "energy": dict(zip(["Wind", "Solar", "Gas", "Grid"], [*pie, 100 - sum(pie)])),
    }


def figure(draw, size=(6, 3.1)) -> Picture:
    fig, ax = plt.subplots(figsize=size)
    draw(ax)
    fig.tight_layout()
    out = io.BytesIO()
    fig.savefig(out, dpi=170, format="png", metadata={"Software": None})
    plt.close(fig)
    out.seek(0)
    return Picture(out, width=size[0] * 72, height=size[1] * 72)


def charts(company: tuple, f: dict) -> list[tuple[str, Picture]]:
    def orders(ax):
        ax.bar_label(ax.bar(QUARTERS, f["orders"], color="#2f6f73"))
        ax.set_ylabel("Orders")
        ax.margins(y=0.12)

    def customers(ax):
        ax.plot(range(2020, 2026), f["customers"], marker="o", color="#a8442a")
        ax.set_ylabel("Customers (thousand)")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.4)

    def energy(ax):
        ax.pie(f["energy"].values(), labels=f["energy"].keys(), autopct="%d%%")

    def satisfaction(ax):
        ax.barh(company[8], f["satisfaction"], color="#5a5f9e")
        ax.set_xlabel("Score out of 100")
        ax.set_xlim(0, 100)

    def process(ax):
        ax.axis("off")
        for i, step in enumerate(company[9]):
            ax.text(i, 0, step, ha="center", va="center", bbox={"boxstyle": "round,pad=0.6", "fc": "#e8efe9"})
            if i:
                ax.annotate("", (i - 0.36, 0), (i - 0.64, 0), arrowprops={"arrowstyle": "->"})
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(-1, 1)

    return [("Orders received by quarter, 2025", figure(orders)), ("Active customers, 2020 to 2025", figure(customers)),
            ("Electricity sources, 2025", figure(energy, (4.6, 3.1))),
            ("Customer satisfaction by product line", figure(satisfaction)),
            ("Production process", figure(process, (6.4, 1.6)))]


def tables(company: tuple, f: dict) -> list[tuple[str, list[list[str]]]]:
    def money(value):
        return f"{value:,}"

    return [
        ("Consolidated income statement (in millions of euros)",
         [["", "2023", "2024", "2025"], ["Revenue", *map(money, f["revenue"])],
          ["Operating income", *map(money, f["operating"])], ["Net income", *map(money, f["net"])]]),
        ("Revenue by segment, 2025 (in millions of euros)",
         [["Segment", "Revenue"], *[[s, money(v)] for s, v in zip(company[7], f["segments"])]]),
        ("Employees by region at year end",
         [["Region", "Employees"], *[[r, money(v)] for r, v in f["staff"].items()]]),
    ]


def build_pdf(company: tuple, f: dict) -> tuple[bytes, dict[str, int]]:
    """The report and the page of each part."""
    name, city, ceo, founded, auditor, target, risk, *_ = company
    story, places = [], {}

    class Mark(Spacer):
        def __init__(self, key):
            super().__init__(0, 0)
            self.key = key

        def draw(self):
            places[self.key] = self.canv.getPageNumber()

    def heading(text):
        story.append(Paragraph(text, STYLES["Heading1"]))

    def text(key, body):
        story.extend([Mark(key), Paragraph(body, STYLES["BodyText"]), Spacer(1, 8)])

    def filler(topic):
        story.append(Paragraph(
            f"Management reviewed {topic} during the year. The review covered planning, staffing and supplier terms, and "
            f"the board concluded that the current approach remains suitable. {name} will repeat the review next year and "
            "will report any material change to shareholders.", STYLES["BodyText"]))
        story.append(Spacer(1, 8))

    story.extend([Paragraph(f"{name} Annual Report 2025", STYLES["Title"]), Spacer(1, 12)])
    heading("1 About the company")
    text("about", f"{name} was founded in {founded} and is headquartered in {city}. {ceo} has served as chief executive "
                  "since the previous annual meeting.")
    filler("its operating model")
    filler("office locations")
    story.append(PageBreak())
    heading("2 Research and acquisitions")
    text("research", f"At year end the group held {f['patents']} active patents. In March 2025 it acquired {target} for "
                     f"{f['price']} million euros in cash.")
    filler("research priorities")
    heading("3 Risk and audit")
    text("risk", f"The board considers {risk} to be the principal risk facing the group. The financial statements were "
                 f"audited by {auditor}.")
    filler("internal controls")
    story.append(PageBreak())
    heading("4 Financial statements")
    for number, (caption, rows) in enumerate(tables(company, f), start=1):
        story.extend([Mark(f"table{number}"), Paragraph(f"Table {number}: {caption}", STYLES["BodyText"]), Spacer(1, 4)])
        table = Table(rows, colWidths=[150] + [80] * (len(rows[0]) - 1))
        table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                                   ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke)]))
        story.extend([table, Spacer(1, 16)])
        if number == 1:
            filler("financial reporting")
            story.append(PageBreak())
    story.append(PageBreak())
    heading("5 Operations in figures")
    for number, (caption, picture) in enumerate(charts(company, f), start=1):
        story.extend([Mark(f"figure{number}"), picture, Paragraph(f"Figure {number}: {caption}", STYLES["BodyText"]),
                      Spacer(1, 14)])
        if number in (2, 4):
            story.append(PageBreak())
    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, title=f"{name} Annual Report 2025", invariant=1).build(story)
    return out.getvalue(), places


def scan(pdf_bytes: bytes) -> bytes:
    """Replace every page with a slightly rotated, blurred and noisy picture of it."""
    rng = random.Random(7)
    with pymupdf.open(stream=pdf_bytes) as source, pymupdf.open() as result:
        for page in source:
            pixmap = page.get_pixmap(dpi=170, colorspace=pymupdf.csGRAY)
            image = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)
            image = image.rotate(rng.uniform(-0.6, 0.6), fillcolor=255, resample=Image.BICUBIC)
            noise = Image.frombytes("L", image.size, random.Random(page.number).randbytes(image.width * image.height))
            image = Image.blend(image.filter(ImageFilter.GaussianBlur(0.6)), noise, 0.06)
            out = io.BytesIO()
            image.save(out, "JPEG", quality=70)
            result.new_page(width=page.rect.width, height=page.rect.height).insert_image(page.rect, stream=out.getvalue())
        return result.tobytes()


def questions(company: tuple, f: dict, places: dict[str, int]) -> list[dict]:
    name, city, ceo, founded, auditor, target, risk, segments, products, process = company
    result = []

    def add(category, question, answer, *parts, **extra):
        kind = "number" if isinstance(answer, (int, float)) else "text"
        result.append({"id": f"{slug(name)}-{len(result) + 1:02}", "category": category, "source": "generated",
                       "question": question, "docs": [slug(name)], "answer": answer, "answer_type": kind,
                       "gold_pages": sorted({f"{slug(name)}:{places[part]}" for part in parts}), **extra})

    add("text", f"In which city is {name} headquartered?", city, "about")
    add("text", f"Who runs {name}?", ceo, "about")
    add("text", f"How many active patents did {name} hold at year end?", f["patents"], "research", tolerance=0)
    add("text", f"Which business did {name} buy in 2025?", target, "research")
    add("text", f"What does the board of {name} see as the main risk?", risk.removeprefix("a "), "risk")
    add("text", f"Which firm audited {name}?", [auditor, auditor.replace("&", "and")], "risk")

    revenue, operating, staff = f["revenue"], f["operating"], f["staff"]
    add("table", f"What was {name}'s revenue in 2024?", revenue[1], "table1", unit="million")
    add("table", f"By what percentage did {name}'s revenue change from 2024 to 2025?",
        round((revenue[2] / revenue[1] - 1) * 100, 1), "table1", tolerance=0.02)
    add("table", f"What was {name}'s operating margin in 2025?", round(operating[2] / revenue[2] * 100, 1), "table1",
        tolerance=0.02)
    add("table", f"Which segment of {name} had the highest revenue in 2025?",
        segments[f["segments"].index(max(f["segments"]))], "table2")
    add("table", f"What was the combined 2025 revenue of the {segments[0]} and {segments[1]} segments of {name}?",
        f["segments"][0] + f["segments"][1], "table2", unit="million")
    add("table", f"How many employees did {name} have in Asia?", staff["Asia"], "table3", tolerance=0)

    orders, customers = f["orders"], f["customers"]
    add("chart", f"In which quarter of 2025 did {name} receive the most orders?",
        QUARTERS[orders.index(max(orders))], "figure1")
    add("chart", f"How many orders did {name} receive in Q3 2025?", orders[2], "figure1", tolerance=0)
    add("chart", f"In which year did {name} have the most active customers?",
        str(2020 + customers.index(max(customers))), "figure2")
    add("chart", f"What share of {name}'s electricity came from solar in 2025?", f["energy"]["Solar"], "figure3",
        tolerance=0.02)
    add("chart", f"Which product line of {name} has the lowest customer satisfaction?",
        products[f["satisfaction"].index(min(f["satisfaction"]))], "figure4")
    add("chart", f"Which step comes directly after {process[1]} in {name}'s production process?", process[2], "figure5")
    return result


def cross_questions(reports: list[tuple]) -> list[dict]:
    result = []

    def add(question, answer, pair, part, **extra):
        kind = "number" if isinstance(answer, (int, float)) else "text"
        docs = [slug(company[0]) for company, _, _ in pair]
        result.append({"id": f"cross-{len(result) + 1:02}", "category": "cross", "source": "generated",
                       "question": question, "docs": docs, "answer": answer, "answer_type": kind,
                       "gold_pages": [f"{doc}:{places[part]}" for doc, (_, _, places) in zip(docs, pair)], **extra})

    for a, b in ((0, 1), (2, 3), (0, 2), (1, 3)):
        pair = [reports[a], reports[b]]
        (one, f1, _), (two, f2, _) = pair
        add(f"Which had higher revenue in 2025, {one[0]} or {two[0]}?",
            one[0] if f1["revenue"][2] > f2["revenue"][2] else two[0], pair, "table1")
    pair = [reports[0], reports[1]]
    add(f"Which is older, {pair[0][0][0]} or {pair[1][0][0]}?", min(pair, key=lambda r: r[0][3])[0][0], pair, "about")
    add(f"How many employees do {pair[0][0][0]} and {pair[1][0][0]} have in Europe together?",
        sum(f["staff"]["Europe"] for _, f, _ in pair), pair, "table3", tolerance=0)
    pair = [reports[2], reports[3]]
    add(f"Which holds more active patents, {pair[0][0][0]} or {pair[1][0][0]}?",
        max(pair, key=lambda r: r[1]["patents"])[0][0], pair, "research")
    add(f"Which received more orders in Q1 2025, {pair[0][0][0]} or {pair[1][0][0]}?",
        max(pair, key=lambda r: r[1]["orders"][0])[0][0], pair, "figure1")
    return result


def generate(split: str, folder: Path) -> tuple[list[dict], dict]:
    """Write the reports of a split. Returns its questions and the known tables and text for extraction scoring."""
    folder.mkdir(parents=True, exist_ok=True)
    reports, records, truth = [], [], {}
    for company in COMPANIES[split]:
        f = facts(company)
        pdf, places = build_pdf(company, f)
        with pymupdf.open(stream=pdf) as document:
            text = {str(n): page.get_text() for n, page in enumerate(document, start=1)}
        (folder / f"{slug(company[0])}.pdf").write_bytes(scan(pdf) if company[0] == SCANNED else pdf)
        records += questions(company, f, places)
        reports.append((company, f, places))
        truth[slug(company[0])] = {
            "scanned": company[0] == SCANNED, "text": text,
            "tables": [{"page": places[f"table{n}"], "rows": rows} for n, (_, rows) in enumerate(tables(company, f), 1)]}
    if len(reports) > 1:
        records += cross_questions(reports)
    return records, truth


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")


def download_real(folder: Path) -> None:
    """Fetch the public-domain US Census reports. The hash guards against a changed file, which would break the answers."""
    for name, sha256 in REAL.items():
        path = folder / f"{name}.pdf"
        if not path.exists():
            url = f"https://www2.census.gov/library/publications/2024/demo/{name}.pdf"
            data = httpx.get(url, timeout=600, follow_redirects=True).raise_for_status().content
            if hashlib.sha256(data).hexdigest() != sha256:
                raise ValueError(f"{url} has changed or was cut short; check the questions in dataset/real.jsonl.")
            path.write_bytes(data)


def main() -> None:
    pdfs = HERE.parent / "data" / "eval" / "pdfs"
    pdfs.mkdir(parents=True, exist_ok=True)
    download_real(pdfs)
    for split in COMPANIES:
        records, truth = generate(split, pdfs)
        if split == "test":
            real = HERE / "dataset" / "real.jsonl"
            records += [json.loads(line) for line in real.read_text(encoding="utf-8").splitlines()] if real.exists() else []
        write_jsonl(HERE / "dataset" / f"{split}.jsonl", records)
        (HERE.parent / "data" / "eval" / f"truth-{split}.json").write_text(json.dumps(truth), encoding="utf-8")
        print(f"{split}: {len(records)} questions")


if __name__ == "__main__":
    main()
