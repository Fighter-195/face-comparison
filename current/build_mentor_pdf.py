"""Typeset the benchmark, figure guide and reproducibility appendix as one PDF."""

from html import escape
from pathlib import Path
import re
from urllib.parse import quote, unquote

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, LongTable,
                                NextPageTemplate, PageBreak, PageTemplate, Paragraph, Preformatted,
                                Spacer, TableStyle)

from mentor_metrics import export, read


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUTPUT = REPORTS / "Face verification benchmark - Mentor report.pdf"
BLUE = colors.HexColor("#18496d")
INK = colors.HexColor("#162b39")
PAGE_WIDTH = 501
REPO = "https://github.com/Fighter-195/face-comparison/blob/main"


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
    wide = headings[0] == "Data" and count == 17
    if wide:
        widths = [42, 134, 61, 33, 35, 39, 38, 46, 34, 39, 35, 39, 33, 34, 31, 31, 31]
    elif count == 2:
        weights = (.30, .70)
    elif count == 10:
        weights = (.225, .132, *([.643 / 8] * 8))
    elif count == 9 and headings[1] == "Released API":
        weights = (.09, .27, .09, .09, .10, .10, .08, .09, .09)
    elif count == 9:
        weights = (.28, *[(.72 / (count - 1))] * (count - 1))
    elif count == 3:
        weights = (.23, .34, .43)
    elif count in {6, 7} and headings[1] == "Configuration":
        weights = (.11, .38, *[(.51 / (count - 2))] * (count - 2))
    else:
        weights = (1 / count,) * count
    if not wide:
        widths = [PAGE_WIDTH * weight for weight in weights]
    font = 8.2 if wide else 8.5 if count >= 8 else 9.3
    body = ParagraphStyle("Cell", fontName="Serif", fontSize=font, leading=font + 2.6, textColor=INK)
    heading = ParagraphStyle("Column", parent=body, fontName="Serif-Bold", textColor=colors.white)
    rows = [headings, *cells[2:]]
    table = LongTable([[Paragraph(inline(cell), heading if index == 0 else body) for cell in row]
                       for index, row in enumerate(rows)],
                      colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f5f8")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3 if wide else 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3 if wide else 5),
        ("TOPPADDING", (0, 0), (-1, -1), 2 if wide else 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2 if wide else 4),
        ("LINEBELOW", (0, -1), (-1, -1), .45, colors.HexColor("#c8d9e4")),
    ]))
    if wide:
        table.setStyle(TableStyle([("LINEABOVE", (0, 11), (-1, 11), .75, BLUE)]))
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
    width = document.pageTemplate.pagesize[0]
    margin = 23 if width > letter[0] else 55.5
    canvas.setStrokeColor(colors.HexColor("#c8d9e4"))
    canvas.line(margin, 42, width - margin, 42)
    canvas.setFillColor(BLUE)
    canvas.setFont("Serif", 9)
    canvas.drawString(margin, 29, "Face verification benchmark")
    canvas.drawRightString(width - margin, 29, str(document.page))


def markdown_table(headings, rows):
    return "\n".join("| " + " | ".join(row) + " |"
                     for row in (headings, ["---"] * len(headings), *rows))


def combined_table():
    rows = []
    short_names = {
        "IR-101 + EdgeFace review + FaceNet fallback": "IR-101 + EdgeFace + FaceNet",
        "FaceTransformer + landmark retry + crop fallback": "FaceTransformer + retry + crop",
    }
    for r in export():
        source_tag = r["timing_source"][0]
        borrowed = (r["dataset"] == "XQLFW" and source_tag == "A") or (r["dataset"] == "CALFW" and source_tag == "C")
        rows.append([
            r["dataset"], short_names.get(r["configuration"], r["configuration"]),
            f'{float(r["p50"]):.0f} {source_tag}{"*" if borrowed else ""}',
            f'{float(r["cpu_ms"]):.0f}', f'{r["effective_cpu_cores"]:.1f}', f'{float(r["rss"]):.0f}',
            f'{r["encoder_weights_mib"]:.1f}', f'{r["encoder_parameters_or_initializers"] / 1e6:.2f}',
            f'{r["correct"]}/{r["attempts"]}',
            *(f'{r[key] * 100:.2f}' for key in ("correct_per_attempt", "coverage", "precision", "recall", "f1", "fmr", "fnmr")),
            f'{r["fp"]}/{r["fn"]}',
        ])
    return markdown_table(["Data", "Configuration", "Typical time (ms)", "CPU work (ms)", "CPU cores", "Memory (MiB)",
                           "Wt MiB", "Count M", "Right/N", "Acc.", "Cov.", "Prec.", "Recall",
                           "F1", "FMR", "FNMR", "FP/FN"], rows)


def matched_table():
    return markdown_table(
        ["Data", "Released API", "Med ms", "p95 ms", "Client p95", "CPU ms", "Cores", "RSS MiB", "Fallback"],
        [[r["dataset"], r["api"], f'{float(r["processing_p50_ms"]):.1f}', f'{float(r["processing_p95_ms"]):.1f}',
          f'{float(r["client_p95_ms"]):.1f}', f'{float(r["cpu_mean_ms"]):.1f}',
          f'{float(r["effective_cpu_cores"]):.2f}', f'{float(r["rss_max_mib"]):.1f}', f'{r["fallback"]}/{r["pairs"]}']
         for r in read("matched_api_summary.csv")],
    )


def concurrency_table():
    return markdown_table(
        ["App copies", "Uploads at once", "Accepted / sent", "Process p95 (ms)", "Wait p95 (ms)",
         "Total p95 (ms)", "Completed / sec"],
        [[r["workers"], r["concurrent"], f'{r["accepted"]}/{r["requests"]}',
          f'{float(r["processing_p95_ms"]):.0f}',
          f'{float(r["queue_p95_ms"]):.0f}', f'{float(r["client_p95_ms"]):.0f}',
          f'{float(r["completed_per_second"]):.2f}'] for r in read("face_transformer_http_summary.csv")],
    )


def main():
    fonts()
    style = styles()
    summary = (REPORTS / "Mentor summary.md").read_text(encoding="utf-8")
    summary = (summary.replace("{{COMPARISON}}", combined_table())
                      .replace("{{MATCHED}}", matched_table())
                      .replace("{{HTTP}}", concurrency_table()))
    summary = summary.replace("{{PLOTS}}", (REPORTS / "Plot guide.md").read_text(encoding="utf-8"))
    story = []
    for index, section in enumerate(summary.split("<!-- page -->")):
        wide = "<!-- wide -->" in section
        if index:
            story.extend((NextPageTemplate("wide" if wide else "portrait"), PageBreak()))
        add_markdown(story, section.replace("<!-- wide -->", ""), style)
    pdf = BaseDocTemplate(str(OUTPUT), pagesize=letter, title="Face verification project and benchmark",
                          subject="CALFW and XQLFW CPU face verification benchmark")
    pdf.addPageTemplates([
        PageTemplate("portrait", [Frame(49.5, 54, 513, 691)], pagesize=letter, onPage=footer),
        PageTemplate("wide", [Frame(22, 48, 748, 526)], pagesize=landscape(letter), onPage=footer),
    ])
    pdf.build(story)
    print(OUTPUT)


if __name__ == "__main__":
    main()
