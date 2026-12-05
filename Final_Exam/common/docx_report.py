"""Small python-docx helper shared by Q1/report/build_docx.py and Q2/report/build_docx.py.

    rep = Report("Q1: ...", "ENG 6010 Final Exam")
    rep.h1("1. Introduction"); rep.p("text with **bold** parts"); rep.bullets([...])
    rep.table(["a", "b"], [[1, 2]], caption="..."); rep.figure("plot.png", "caption", width_in=6)
    rep.save("report/Q1_report.docx"); render_pages("report/Q1_report.docx", "report/pages")

Figures and tables are numbered automatically ("Figure 3.", "Table 2."). render_pages converts the .docx to
PDF with LibreOffice and the PDF pages to PNGs (pdftoppm) so the layout can be checked by eye.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ACCENT = RGBColor(0x1F, 0x3A, 0x5F)


def _shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


class Report:
    def __init__(self, title, subtitle="", author_line=""):
        self.doc = Document()
        sec = self.doc.sections[0]
        sec.left_margin = sec.right_margin = Inches(0.9)
        sec.top_margin = sec.bottom_margin = Inches(0.8)
        st = self.doc.styles["Normal"]
        st.font.name = "Calibri"
        st.font.size = Pt(10.5)
        st.paragraph_format.space_after = Pt(5)
        for lvl, size in ((1, 15), (2, 12.5), (3, 11)):
            h = self.doc.styles[f"Heading {lvl}"]
            h.font.name = "Calibri"
            h.font.size = Pt(size)
            h.font.color.rgb = ACCENT
            h.paragraph_format.space_before = Pt(12 if lvl == 1 else 8)
            h.paragraph_format.space_after = Pt(4)
            h.paragraph_format.keep_with_next = True
        self.nfig = 0
        self.ntab = 0
        t = self.doc.add_paragraph()
        t.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = t.add_run(title)
        r.bold = True
        r.font.size = Pt(19)
        r.font.color.rgb = ACCENT
        for line in (subtitle, author_line):
            if line:
                p = self.doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                rr = p.add_run(line)
                rr.font.size = Pt(11)
                rr.italic = True

    # text ------------------------------------------------------------------------------------------------------
    def h1(self, text):
        self.doc.add_heading(text, level=1)

    def h2(self, text):
        self.doc.add_heading(text, level=2)

    def h3(self, text):
        self.doc.add_heading(text, level=3)

    def _runs(self, par, text):
        """**bold**, *italic* and `code` inline markup."""
        for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)", text):
            if not part:
                continue
            if part.startswith("**"):
                par.add_run(part[2:-2]).bold = True
            elif part.startswith("`"):
                r = par.add_run(part[1:-1])
                r.font.name = "Consolas"
                r.font.size = Pt(9.5)
            elif part.startswith("*"):
                par.add_run(part[1:-1]).italic = True
            else:
                par.add_run(part)
        return par

    def p(self, text, italic=False, size=None, align=None):
        par = self._runs(self.doc.add_paragraph(), text)
        if italic or size:
            for r in par.runs:
                r.italic = r.italic or italic
                if size:
                    r.font.size = Pt(size)
        if align == "center":
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return par

    def bullets(self, items, numbered=False):
        for it in items:
            self._runs(self.doc.add_paragraph(style="List Number" if numbered else "List Bullet"), it)

    def code(self, text):
        par = self.doc.add_paragraph()
        par.paragraph_format.left_indent = Inches(0.25)
        r = par.add_run(text)
        r.font.name = "Consolas"
        r.font.size = Pt(8.5)
        return par

    def equation(self, text):
        par = self.doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = par.add_run(text)
        r.italic = True
        r.font.name = "Cambria Math"
        return par

    def page_break(self):
        self.doc.add_page_break()

    # floats ----------------------------------------------------------------------------------------------------
    def caption(self, kind, text):
        par = self.doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        n = self.nfig if kind == "Figure" else self.ntab
        r = par.add_run(f"{kind} {n}. ")
        r.bold = True
        r.font.size = Pt(9)
        self._runs(par, text)
        for rr in par.runs[1:]:
            rr.font.size = Pt(9)
        return par

    def figure(self, path, caption, width_in=6.2):
        path = Path(path)
        if not path.exists():
            self.p(f"[missing figure: {path.name}]", italic=True)
            return None
        self.nfig += 1
        par = self.doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.keep_with_next = True
        par.add_run().add_picture(str(path), width=Inches(width_in))
        self.caption("Figure", caption)
        return self.nfig

    def table(self, header, rows, caption=None, widths=None, font=9):
        self.ntab += 1
        if caption:
            c = self.caption("Table", caption)
            c.paragraph_format.keep_with_next = True
        t = self.doc.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, h in enumerate(header):
            cell = t.rows[0].cells[i]
            cell.text = ""
            r = cell.paragraphs[0].add_run(str(h))
            r.bold = True
            r.font.size = Pt(font)
            _shade(cell, "DCE6F0")
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                self._runs(cells[i].paragraphs[0], "" if v is None else str(v))
                for r in cells[i].paragraphs[0].runs:
                    r.font.size = Pt(font)
        if widths:
            t.autofit = False
            grid = t._tbl.tblGrid
            for i, gc in enumerate(grid.findall(qn("w:gridCol"))):
                if i < len(widths):
                    gc.set(qn("w:w"), str(int(widths[i] * 1440)))      # twips: LibreOffice reads the grid
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Inches(w)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        return self.ntab

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(path))
        return Path(path)


def render_pages(docx_path, out_dir, dpi=70):
    """docx -> PDF (LibreOffice) -> page PNGs. Returns (pdf path, [png paths]); ([], None) if tools are missing."""
    docx_path, out_dir = Path(docx_path), Path(out_dir)
    if not shutil.which("soffice") or not shutil.which("pdftoppm"):
        return None, []
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["soffice", "--headless", f"-env:UserInstallation=file://{tmp}/lo", "--convert-to", "pdf",
                        "--outdir", str(out_dir), str(docx_path)], check=True, capture_output=True, timeout=300)
    pdf = out_dir / (docx_path.stem + ".pdf")
    for old in out_dir.glob("page-*.png"):
        old.unlink()
    subprocess.run(["pdftoppm", "-png", "-r", str(dpi), str(pdf), str(out_dir / "page")], check=True)
    return pdf, sorted(out_dir.glob("page-*.png"))
