"""Typeset the benchmark, figure guide and reproducibility appendix as one PDF."""

import csv
from html import escape
from pathlib import Path
import re
from urllib.parse import quote, unquote

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, LongTable, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, TableStyle)


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SOURCE = REPORTS / "Face verification project and benchmark.md"
OUTPUT = REPORTS / "Face verification benchmark - Mentor report.pdf"
BLUE = colors.HexColor("#18496d")
INK = colors.HexColor("#162b39")
PAGE_WIDTH = 501
REPO = "https://github.com/Fighter-195/face-comparison/blob/main"
AUDIT = ROOT / "runs/verification-audit"
BASELINES = ("AdaFace", "AdaFaceIR101", "ArcFace", "AuraFace", "EdgeFace", "FaceNet", "SFace")
POLICIES = ("AdaFaceIR101 + FaceNet fallback", "AdaFaceIR101 + EdgeFace review + FaceNet fallback")


def fonts():
    base = Path("C:/Windows/Fonts")
    for name, filename in (("Serif", "times.ttf"), ("Serif-Bold", "timesbd.ttf"),
                           ("Serif-Italic", "timesi.ttf"), ("Serif-BoldItalic", "timesbi.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(base / filename)))
    pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold",
                                  italic="Serif-Italic", boldItalic="Serif-BoldItalic")


def inline(value):
    pattern = r"\[([^\]]+)\]\(([^)]+)\)|\*\*([^*]+)\*\*|`([^`]+)`"
    result, start = [], 0
    for match in re.finditer(pattern, value):
        result.append(escape(value[start:match.start()]))
        label, target, bold, code = match.groups()
        if target:
            if not target.startswith(("https://", "http://")):
                path = (REPORTS / unquote(target)).resolve().relative_to(ROOT)
                target = f"{REPO}/{quote(path.as_posix())}"
            result.append(f'<link href="{escape(target, quote=True)}" color="#18496d">{escape(label)}</link>')
        elif bold:
            result.append(f"<b>{escape(bold)}</b>")
        else:
            result.append(f"<font color='#18496d'>{escape(code)}</font>")
        start = match.end()
    result.append(escape(value[start:]))
    return "".join(result)


def styles():
    return {
        "title": ParagraphStyle("Title", fontName="Serif-Bold", fontSize=25, leading=29,
                                textColor=INK, spaceAfter=10, keepWithNext=True),
        "subtitle": ParagraphStyle("Subtitle", fontName="Serif", fontSize=12, leading=15,
                                   textColor=BLUE, spaceAfter=16, keepWithNext=True),
        "h2": ParagraphStyle("H2", fontName="Serif-Bold", fontSize=16, leading=20, textColor=BLUE,
                             spaceBefore=10, spaceAfter=5, keepWithNext=True),
        "h3": ParagraphStyle("H3", fontName="Serif-Bold", fontSize=13, leading=16, textColor=INK,
                             spaceBefore=8, spaceAfter=4, keepWithNext=True),
        "body": ParagraphStyle("Body", fontName="Serif", fontSize=11, leading=14, textColor=INK,
                               spaceAfter=6, allowWidows=False, allowOrphans=False),
        "caption": ParagraphStyle("Caption", fontName="Serif-Italic", fontSize=10, leading=13,
                                  textColor=BLUE, alignment=TA_CENTER, spaceAfter=8),
        "code": ParagraphStyle("Code", fontName="Courier", fontSize=8.8, leading=12, leftIndent=8,
                               backColor=colors.HexColor("#edf3f7"), spaceBefore=4, spaceAfter=9),
    }


def build_table(lines):
    cells = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    headings = cells[0]
    count = len(headings)
    if any(len(row) != count for row in cells):
        raise ValueError(f"Inconsistent table columns: {headings}")
    if count == 2:
        weights = (.30, .70)
    elif count == 10:
        weights = (.225, .132, *([.643 / 8] * 8))
    elif count == 9:
        weights = (.28, *[(.72 / (count - 1))] * (count - 1))
    elif count == 3:
        weights = (.23, .34, .43)
    elif count in {6, 7} and headings[1] == "Configuration":
        weights = (.11, .38, *[(.51 / (count - 2))] * (count - 2))
    else:
        weights = (1 / count,) * count
    font = 8.5 if count >= 8 else 9.3
    body = ParagraphStyle("Cell", fontName="Serif", fontSize=font, leading=font + 2.6, textColor=INK)
    heading = ParagraphStyle("Column", parent=body, fontName="Serif-Bold", textColor=colors.white)
    rows = [headings, *cells[2:]]
    table = LongTable([[Paragraph(inline(cell), heading if index == 0 else body) for cell in row]
                       for index, row in enumerate(rows)],
                      colWidths=[PAGE_WIDTH * weight for weight in weights], repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f5f8")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5), ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, -1), (-1, -1), .45, colors.HexColor("#c8d9e4")),
    ]))
    return table


def add_markdown(story, content, style):
    lines = content.splitlines()
    tables, code = [], None
    for index, line in enumerate(lines):
        line = line.strip()
        if line.startswith("|"):
            tables.append(line)
            continue
        if tables:
            story.extend((build_table(tables), Spacer(1, 9)))
            tables = []
        if line.startswith("```"):
            if code is None:
                code = []
            else:
                story.append(Preformatted("\n".join(code), style["code"]))
                code = None
        elif code is not None:
            code.append(line)
        elif line.startswith("# "):
            story.append(Paragraph(inline(line[2:]), style["title"]))
            story.append(Paragraph("CALFW and XQLFW benchmark · Mentor report", style["subtitle"]))
        elif line.startswith(("## ", "### ")):
            marker, heading = line.split(" ", 1)
            heading_style = style["h2" if marker == "##" else "h3"]
            following = next((item for item in lines[index + 1:] if item.strip()), "")
            if following.startswith("|"):
                story.append(CondPageBreak(85))
                heading_style = ParagraphStyle("Table heading", parent=heading_style, keepWithNext=False)
            story.append(Paragraph(inline(heading), heading_style))
        elif line.startswith("!["):
            label, path = re.fullmatch(r"!\[([^\]]+)\]\(([^)]+)\)", line).groups()
            figure = Image(str(REPORTS / unquote(path)))
            scale = min(PAGE_WIDTH / figure.imageWidth, 211 / figure.imageHeight)
            figure.drawWidth = figure.imageWidth * scale
            figure.drawHeight = figure.imageHeight * scale
            story.append(KeepTogether([figure, Paragraph(escape(label), style["caption"])]))
        elif line:
            story.append(Paragraph(inline(line), style["body"]))
    if tables:
        story.extend((build_table(tables), Spacer(1, 9)))


def footer(canvas, document):
    canvas.setStrokeColor(colors.HexColor("#c8d9e4"))
    canvas.line(55.5, 42, 556.5, 42)
    canvas.setFillColor(BLUE)
    canvas.setFont("Serif", 9)
    canvas.drawString(55.5, 29, "Face verification benchmark")
    canvas.drawRightString(556.5, 29, str(document.page))


def markdown_table(headings, rows):
    return "\n".join("| " + " | ".join(row) + " |"
                     for row in (headings, ["---"] * len(headings), *rows))


def accuracy_table(source, dataset):
    lines = source.split(f"### {dataset}\n", 1)[1].splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("| Configuration"))
    models = {}
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        row = [cell.strip() for cell in line.strip("|").split("|")]
        models[row[0]] = row
    rows = [models[name] for name in (*BASELINES, *POLICIES)]
    for row in rows:
        row[0] = row[0].replace("AdaFaceIR101", "AdaFace IR-101")
        if row[0] == "AdaFace":
            row[0] = "AdaFace IR-18"
    with (AUDIT / f"{dataset}_face_transformer_verified.csv").open(encoding="utf-8", newline="") as stream:
        total = next(row for row in csv.DictReader(stream) if row["route"] == "total")
    tp, tn, fp, fn = (int(total[key]) for key in ("tp", "tn", "fp", "fn"))
    n = tp + tn + fp + fn
    rows.append(["FaceTransformer + landmark retry + raw fallback", f"{tp + tn}/{n}",
                 f"{(tp + tn) / n:.2%}", "100.00%", f"{tp / (tp + fp):.2%}",
                 f"{tp / (tp + fn):.2%}", f"{2 * tp / (2 * tp + fp + fn):.2%}",
                 f"{fp / (fp + tn):.2%}", f"{fn / (fn + tp):.2%}"])
    return markdown_table(["Configuration", "Correct / all", "Accuracy", "Coverage", "Precision",
                           "Recall", "F1", "FMR", "FNMR"], rows)


def cpu_table():
    with (AUDIT / "cpu_profile.csv").open(encoding="utf-8", newline="") as stream:
        rows = []
        for record in csv.DictReader(stream):
            name = record["model"]
            if name not in BASELINES:
                continue
            name = {"AdaFace": "AdaFace IR-18", "AdaFaceIR101": "AdaFace IR-101"}.get(name, name)
            numbers = [float(record[key]) for key in (
                "checkpoint_mib", "load_ms", "processing_p50_ms", "processing_p95_ms",
                "host_capacity_pct", "process_peak_rss_mib")]
            rows.append([name, f'{int(record["parameters"]) / 1e6:.2f}M',
                         *(f"{number:.1f}" for number in numbers[:4]), f"{numbers[4]:.1f}%",
                         f"{numbers[5]:.0f}"])
    return markdown_table(["Encoder", "Params / initializers", "Weights MiB", "Load ms",
                           "Warm p50 ms", "Warm p95 ms", "CPU %", "Peak RSS MiB"], rows)


def main():
    fonts()
    style = styles()
    source = SOURCE.read_text(encoding="utf-8")
    summary = (REPORTS / "Mentor summary.md").read_text(encoding="utf-8")
    summary = summary.replace("{{CALFW}}", accuracy_table(source, "CALFW"))
    summary = summary.replace("{{XQLFW}}", accuracy_table(source, "XQLFW"))
    summary = summary.replace("{{CPU}}", cpu_table())
    summary = summary.replace("{{PLOTS}}", (REPORTS / "Plot guide.md").read_text(encoding="utf-8"))
    story = []
    for index, section in enumerate(summary.split("<!-- page -->")):
        if index:
            story.append(PageBreak())
        add_markdown(story, section, style)
    pdf = SimpleDocTemplate(str(OUTPUT), pagesize=letter, title="Face verification project and benchmark",
                            subject="CALFW and XQLFW CPU face verification benchmark",
                            leftMargin=55.5, rightMargin=55.5, topMargin=47, bottomMargin=54)
    pdf.build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUTPUT)


if __name__ == "__main__":
    main()
