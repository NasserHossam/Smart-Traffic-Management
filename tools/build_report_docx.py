"""Build REPORT.docx (Word) from REPORT.md so both versions stay identical.

Usage (from the project root):  python tools/build_report_docx.py
Needs: python-docx, matplotlib (formulas are rendered as images with matplotlib mathtext).
"""
import re
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "REPORT.md", ROOT / "REPORT.docx"
TMP = Path(tempfile.mkdtemp())
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")


def add_inline(par, text, bold=False, italic=False):
    text = text.replace(r"\|", "|")  # markdown-escaped pipes inside table cells
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            add_inline(par, part[2:-2], bold=True, italic=italic)
        elif part.startswith("`"):
            r = par.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9.5); r.bold = bold
        elif part.startswith("[") and re.match(r"\[([^\]]+)\]\(([^)]+)\)$", part):
            label, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", part).groups()
            r = par.add_run(label); r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x99); r.underline = True
        elif part.startswith("*"):
            add_inline(par, part[1:-1], bold=bold, italic=True)
        else:
            r = par.add_run(part); r.bold = bold; r.italic = italic


def add_formula(doc, tex, n):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=15)
    path = TMP / f"eq{n}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.05, transparent=True)
    plt.close(fig)
    # Same scale for every formula (font size stays equal), but never wider than the text column
    width_in = min(plt.imread(path).shape[1] / 200 * 0.8, 6.0)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width_in))


def add_table(doc, rows):
    cells = [[c.strip() for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))] for r in rows
             if not re.match(r"^\|\s*-", r.strip())]
    if doc.paragraphs:  # keep the table's title line on the same page as the table
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
    t = doc.add_table(rows=len(cells), cols=len(cells[0]))
    t.style = "Light Grid Accent 1"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(cells):
        tr_pr = t.rows[i]._tr.get_or_add_trPr()  # a row never breaks across pages
        tr_pr.append(OxmlElement("w:cantSplit"))
        for j, val in enumerate(row):
            p = t.cell(i, j).paragraphs[0]
            add_inline(p, val, bold=(i == 0))
            p.paragraph_format.keep_with_next = i < len(cells) - 1  # whole table on one page
            for r in p.runs:
                r.font.size = Pt(9)
    doc.add_paragraph()


def main():
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    lines = SRC.read_text(encoding="utf-8").splitlines()
    i, para, n_eq = 0, [], 0

    def flush():
        nonlocal para
        if para:
            p = doc.add_paragraph()
            for k, ln in enumerate(para):
                if k:
                    p.add_run().add_break()
                add_inline(p, ln)
            if para[0].startswith("*Figure"):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para = []

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if s.startswith("# "):
            flush(); doc.add_heading(s[2:], 0)
        elif s.startswith("## "):
            flush(); doc.add_heading(s[3:], 1)
        elif s.startswith("$$"):
            flush(); n_eq += 1; add_formula(doc, s.strip("$"), n_eq)
        elif s.startswith("```"):
            flush(); i += 1; code = []
            while not lines[i].strip().startswith("```"):
                code.append(lines[i]); i += 1
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run("\n".join(code)); r.font.name = "Consolas"; r.font.size = Pt(10.5); r.bold = True
        elif s.startswith("|"):
            flush(); rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i]); i += 1
            add_table(doc, rows); continue
        elif s.startswith("!["):
            flush(); path = re.match(r"!\[[^\]]*\]\(([^)]+)\)", s).group(1)
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(ROOT / path), width=Inches(6.0))
        elif s.startswith("- "):
            flush(); add_inline(doc.add_paragraph(style="List Bullet"), s[2:])
        elif re.match(r"^\d+\. ", s):
            flush(); num, rest = s.split(" ", 1)
            p = doc.add_paragraph(); p.paragraph_format.left_indent = Inches(0.3)
            p.paragraph_format.first_line_indent = Inches(-0.3)
            p.add_run(num + " "); add_inline(p, rest)
        elif not s:
            flush()
        else:
            para.append(s)
        i += 1
    flush()
    doc.save(OUT)
    print(f"Saved {OUT.name} ({OUT.stat().st_size / 1024:.0f} KB, {n_eq} formulas)")


if __name__ == "__main__":
    main()
