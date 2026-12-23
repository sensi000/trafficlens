#!/usr/bin/env python3
"""Build the TrafficLens experiment report DOCX (and optionally PDF) from Markdown.

The Markdown file ``docs/experiment_report.md`` is the single source of truth.
This script renders a subset of Markdown into a polished Word document:

* cover page (title / subtitle / author / date),
* abstract page, table-of-contents page (a real TOC field with cached entries),
* headings, paragraphs, bullet lists, tables with captions, figures with
  captions, fenced code blocks, blockquote notes, display/inline math and
  numbered reference paragraphs,
* headers/footers with a PAGE field, page numbering restarting at 1 for the
  body, Chinese fonts (SimSun body + Microsoft YaHei headings).

Usage (from the project root):

    .venv\\Scripts\\python.exe docs\\report_assets\\build_report_docx.py
    .venv\\Scripts\\python.exe docs\\report_assets\\build_report_docx.py --finalize

``--finalize`` builds the DOCX, exports the PDF with LibreOffice Kit, measures
the actual page of every heading in the PDF, rebuilds the DOCX with those page
numbers cached in the TOC field, exports the final PDF and verifies it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DEFAULT_MD = PROJECT_ROOT / "docs" / "experiment_report.md"
DEFAULT_DOCX = PROJECT_ROOT / "docs" / "experiment_report.docx"
DEFAULT_PDF = PROJECT_ROOT / "docs" / "experiment_report.pdf"
TOC_PAGES_JSON = HERE / "toc_pages.json"

LATIN_BODY = "Times New Roman"
EAST_BODY = "宋体"
LATIN_HEAD = "Microsoft YaHei"
EAST_HEAD = "Microsoft YaHei"
MONO = "Consolas"
MATH_FONT = "Cambria Math"

NAVY = "1F3864"
BLUE = "2E5C8A"
TEXT = "1F2937"
GRAY = "595959"
BORDER = "B8C4D4"
HEADER_FILL = "1F3864"
ALT_FILL = "F3F6FA"
NOTE_FILL = "F5F8FC"
CODE_FILL = "F6F8FA"
CODE_BORDER = "D0D7DE"

PAGE_WIDTH_CM = 21.0
PAGE_HEIGHT_CM = 29.7
MARGIN_X_CM = 1.8
MARGIN_TOP_CM = 1.9
MARGIN_BOTTOM_CM = 1.7
TEXT_WIDTH_CM = PAGE_WIDTH_CM - 2 * MARGIN_X_CM
BODY_SIZE = 9.2
BODY_LINE_SPACING = 1.20

TOC_LEVELS = 2
PAGE_BREAK_BEFORE: set[str] = set()

LIBREOFFICE_NODE = Path(
    r"D:\迁移文件夹\resources\runtime\primary-runtime\dependencies\node\bin\node.exe"
)
LIBREOFFICE_CLI = Path(
    r"D:\迁移文件夹\resources\app.asar.unpacked\dsh\node_modules\@deepseek-ai\libreoffice-kit\lib\cli.js"
)

INLINE_RE = re.compile(
    r"(<sub>.+?</sub>|<sup>.+?</sup>|\*\*.+?\*\*|`[^`\n]+`|\$[^$\n]+\$|\[[^\]\n]+\]\([^)\n]+\)|\*[^*\n]+\*)"
)

LATEX_SIMPLE = {
    r"\lambda": "λ",
    r"\Lambda": "Λ",
    r"\Delta": "Δ",
    r"\delta": "δ",
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\theta": "θ",
    r"\mu": "μ",
    r"\sigma": "σ",
    r"\tau": "τ",
    r"\rho": "ρ",
    r"\phi": "φ",
    r"\omega": "ω",
    r"\times": "×",
    r"\cdot": "·",
    r"\leq": "≤",
    r"\geq": "≥",
    r"\neq": "≠",
    r"\approx": "≈",
    r"\cap": "∩",
    r"\cup": "∪",
    r"\in": "∈",
    r"\to": "→",
    r"\rightarrow": "→",
    r"\Rightarrow": "⇒",
    r"\sum": "Σ",
    r"\Vert": "‖",
    r"\|": "‖",
    r"\%": "%",
    r"\,": " ",
    r"\;": " ",
    r"\:": " ",
    r"\ ": " ",
    r"\!": "",
    r"\quad": "  ",
    r"\qquad": "    ",
    r"\{": "{",
    r"\}": "}",
    r"\infty": "∞",
    r"\pm": "±",
    r"\odot": "⊙",
    r"\bar{O}": "Ō",
    r"\bar": "",
    r"\bigcup": "∪",
    r"\bigcap": "∩",
    r"\left": "",
    r"\right": "",
    r"\bigl": "",
    r"\bigr": "",
    r"\Big": "",
    r"\bigg": "",
    r"\Bigg": "",
    r"\lVert": "‖",
    r"\rVert": "‖",
    r"\lvert": "|",
    r"\rvert": "|",
}


# ---------------------------------------------------------------------------
# Small XML helpers
# ---------------------------------------------------------------------------


def _set_rfonts(rpr: Any, latin: str, east: str) -> None:
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east)
    rfonts.set(qn("w:cs"), latin)


def set_run_font(
    run: Any,
    *,
    latin: str = LATIN_BODY,
    east: str = EAST_BODY,
    size: float | None = None,
    bold: bool | None = None,
    italic: bool | None = None,
    color: str | None = None,
) -> None:
    run.font.name = latin
    rpr = run._r.get_or_add_rPr()
    _set_rfonts(rpr, latin, east)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)


def set_style_font(
    doc: Any,
    style_name: str,
    *,
    latin: str,
    east: str,
    size: float,
    bold: bool = False,
    color: str = TEXT,
) -> None:
    style = doc.styles[style_name]
    style.font.name = latin
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(color)
    rpr = style.element.get_or_add_rPr()
    _set_rfonts(rpr, latin, east)


PPR_AFTER_PBDR = (
    "w:shd", "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap",
    "w:overflowPunct", "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN",
    "w:bidi", "w:adjustRightInd", "w:snapToGrid", "w:spacing", "w:ind",
    "w:contextualSpacing", "w:mirrorIndents", "w:suppressOverlap", "w:jc",
    "w:textDirection", "w:textAlignment", "w:textboxTightWrap", "w:outlineLvl",
    "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr", "w:pPrChange",
)
PPR_AFTER_SHD = PPR_AFTER_PBDR[1:]
TCPR_AFTER_SHD = (
    "w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText", "w:vAlign",
    "w:hideMark", "w:headers", "w:cellIns", "w:cellDel", "w:cellMerge",
    "w:tcPrChange",
)
TBLPR_ORDER = (
    "w:tblStyle", "w:tblpPr", "w:tblOverlap", "w:bidiVisual",
    "w:tblStyleRowBandSize", "w:tblStyleColBandSize", "w:tblW", "w:jc",
    "w:tblCellSpacing", "w:tblInd", "w:tblBorders", "w:shd", "w:tblLayout",
    "w:tblCellMar", "w:tblLook", "w:tblCaption", "w:tblDescription",
)


def _insert_before_first(parent: Any, child: Any, successor_tags: Sequence[str]) -> None:
    successors = {qn(tag) for tag in successor_tags}
    for existing in parent:
        if existing.tag in successors:
            existing.addprevious(child)
            return
    parent.append(child)


def _insert_tblpr_child(tblpr: Any, child: Any) -> None:
    for old in tblpr.findall(child.tag):
        tblpr.remove(old)
    tag = child.tag
    try:
        idx = [qn(t) for t in TBLPR_ORDER].index(tag)
    except ValueError:
        tblpr.append(child)
        return
    later = {qn(t) for t in TBLPR_ORDER[idx + 1:]}
    for existing in tblpr:
        if existing.tag in later:
            existing.addprevious(child)
            return
    tblpr.append(child)


def shade(element: Any, fill: str) -> None:
    """Apply w:shd to a pPr or rPr element (schema-aware placement)."""
    for old in element.findall(qn("w:shd")):
        element.remove(old)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    if element.tag == qn("w:pPr"):
        _insert_before_first(element, shd, PPR_AFTER_SHD)
    else:
        element.append(shd)


def shade_cell(cell: Any, fill: str) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    for old in tcpr.findall(qn("w:shd")):
        tcpr.remove(old)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    _insert_before_first(tcpr, shd, TCPR_AFTER_SHD)


def set_paragraph_border(
    paragraph: Any,
    *,
    bottom: tuple[str, str, float] | None = None,
    left: tuple[str, str, float] | None = None,
    top: tuple[str, str, float] | None = None,
    space: int = 2,
) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    pbdr = ppr.find(qn("w:pBdr"))
    if pbdr is None:
        pbdr = OxmlElement("w:pBdr")
        _insert_before_first(ppr, pbdr, PPR_AFTER_PBDR)
    for name, spec in (("top", top), ("left", left), ("bottom", bottom)):
        if spec is None:
            continue
        color, val, sz = spec
        el = OxmlElement(f"w:{name}")
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), str(int(sz * 8)))
        el.set(qn("w:space"), str(space))
        el.set(qn("w:color"), color)
        pbdr.append(el)


def add_field(paragraph: Any, instruction: str, *, cached: str = "", font_size: float | None = None) -> None:
    """Append a simple field (PAGE, NUMPAGES, ...) with a cached value."""
    def _run() -> Any:
        run = paragraph.add_run()
        if font_size is not None:
            set_run_font(run, size=font_size)
        return run

    run = _run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "begin")
    run._r.append(fld)
    run = _run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {instruction} "
    run._r.append(instr)
    run = _run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "separate")
    run._r.append(fld)
    if cached:
        run = _run()
        run.text = cached
    run = _run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "end")
    run._r.append(fld)


def add_toc_begin(paragraph: Any, instruction: str) -> None:
    run = paragraph.add_run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "begin")
    run._r.append(fld)
    run = paragraph.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {instruction} "
    run._r.append(instr)
    run = paragraph.add_run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "separate")
    run._r.append(fld)


def add_toc_end(paragraph: Any) -> None:
    run = paragraph.add_run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "end")
    run._r.append(fld)


def set_repeat_header(row: Any) -> None:
    trpr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    trpr.append(el)


def set_cant_split(row: Any) -> None:
    trpr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    el.set(qn("w:val"), "true")
    trpr.append(el)


def set_cell_margins(table: Any, top: int = 35, bottom: int = 35, left: int = 75, right: int = 75) -> None:
    tblpr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for name, value in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{name}")
        el.set(qn("w:w"), str(value))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    _insert_tblpr_child(tblpr, mar)


def set_table_borders(table: Any) -> None:
    tblpr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    specs = {
        "top": ("single", 6, BORDER),
        "left": ("nil", 0, "auto"),
        "bottom": ("single", 6, BORDER),
        "right": ("nil", 0, "auto"),
        "insideH": ("single", 4, BORDER),
        "insideV": ("nil", 0, "auto"),
    }
    for name, (val, sz, color) in specs.items():
        el = OxmlElement(f"w:{name}")
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    _insert_tblpr_child(tblpr, borders)


def set_table_fixed(table: Any, widths_cm: Sequence[float]) -> None:
    tblpr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    _insert_tblpr_child(tblpr, layout)
    width = OxmlElement("w:tblW")
    width.set(qn("w:w"), str(int(sum(widths_cm) * 567)))
    width.set(qn("w:type"), "dxa")
    _insert_tblpr_child(tblpr, width)
    for idx, width_cm in enumerate(widths_cm):
        table.columns[idx].width = Cm(width_cm)
        table.columns[idx]._gridCol.set(qn("w:w"), str(int(width_cm * 567)))
        for cell in table.columns[idx].cells:
            cell.width = Cm(width_cm)


# ---------------------------------------------------------------------------
# Inline rendering (bold / italic / code / links / math)
# ---------------------------------------------------------------------------


def _read_group(text: str, index: int) -> tuple[str | None, int]:
    """Read a ``{...}`` group or a single character starting at ``index``."""
    while index < len(text) and text[index] == " ":
        index += 1
    if index >= len(text):
        return None, index
    if text[index] != "{":
        return text[index], index + 1
    depth = 0
    start = index + 1
    i = index
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        i += 1
    return None, index


def _replace_frac(text: str) -> str:
    while True:
        pos = text.find(r"\frac")
        if pos < 0:
            return text
        num, j = _read_group(text, pos + 5)
        den, k = _read_group(text, j) if num is not None else (None, j)
        if num is None or den is None:
            return text
        text = text[:pos] + f"({num})/({den})" + text[k:]


def _replace_latex(text: str) -> str:
    text = _replace_frac(text)
    for cmd in (r"\operatorname", r"\mathrm", r"\mathbf", r"\text", r"\mathit"):
        while True:
            pos = text.find(cmd + "{")
            if pos < 0:
                break
            content, end = _read_group(text, pos + len(cmd))
            if content is None:
                break
            text = text[:pos] + content + text[end:]
    for command in sorted(LATEX_SIMPLE, key=len, reverse=True):
        text = text.replace(command, LATEX_SIMPLE[command])
    return text


def _add_math_runs(
    paragraph: Any,
    expr: str,
    *,
    bold: bool = False,
    size: float | None = None,
    italic: bool = False,
    sub: bool = False,
    sup: bool = False,
) -> None:
    expr = _replace_latex(expr)
    i = 0
    buf: list[str] = []

    def flush() -> None:
        if not buf:
            return
        run = paragraph.add_run("".join(buf))
        set_run_font(run, latin=MATH_FONT, east=EAST_BODY, size=size, bold=bold, italic=italic, color=TEXT)
        if sub:
            run.font.subscript = True
        if sup:
            run.font.superscript = True
        buf.clear()

    while i < len(expr):
        ch = expr[i]
        if ch in "_^" and i + 1 < len(expr):
            flush()
            group, nxt = _read_group(expr, i + 1)
            if group is not None:
                _add_math_runs(
                    paragraph,
                    group,
                    bold=bold,
                    size=size,
                    italic=italic,
                    sub=(ch == "_") or sub,
                    sup=(ch == "^") or sup,
                )
                i = nxt
                continue
        buf.append(ch)
        i += 1
    flush()


def _add_text_run(
    paragraph: Any,
    text: str,
    *,
    bold: bool = False,
    italic: bool = False,
    color: str | None = TEXT,
    size: float | None = None,
    latin: str = LATIN_BODY,
    east: str = EAST_BODY,
) -> None:
    if not text:
        return
    run = paragraph.add_run(text)
    set_run_font(run, latin=latin, east=east, size=size, bold=bold, italic=italic, color=color)


def _add_code_run(paragraph: Any, text: str, *, size: float | None = None) -> None:
    run = paragraph.add_run(text)
    isize = (size - 0.8) if size else 9.6
    set_run_font(run, latin=MONO, east=MONO, size=isize, color="8B1E3F")
    rpr = run._r.get_or_add_rPr()
    shade(rpr, "F1F3F5")


def add_inline(
    paragraph: Any,
    text: str,
    *,
    bold: bool = False,
    italic: bool = False,
    color: str | None = TEXT,
    size: float | None = None,
) -> None:
    pos = 0
    for match in INLINE_RE.finditer(text):
        if match.start() > pos:
            _add_text_run(
                paragraph, text[pos:match.start()], bold=bold, italic=italic, color=color, size=size
            )
        token = match.group(0)
        if token.startswith("<sub>") and token.endswith("</sub>"):
            before = len(paragraph.runs)
            add_inline(paragraph, token[5:-6], bold=bold, italic=italic, color=color, size=size)
            for run in paragraph.runs[before:]:
                run.font.subscript = True
        elif token.startswith("<sup>") and token.endswith("</sup>"):
            before = len(paragraph.runs)
            add_inline(paragraph, token[5:-6], bold=bold, italic=italic, color=color, size=size)
            for run in paragraph.runs[before:]:
                run.font.superscript = True
        elif token.startswith("**") and token.endswith("**") and len(token) > 4:
            add_inline(paragraph, token[2:-2], bold=True, italic=italic, color=color, size=size)
        elif token.startswith("`") and token.endswith("`"):
            _add_code_run(paragraph, token[1:-1], size=size)
        elif token.startswith("$") and token.endswith("$") and len(token) > 2:
            _add_math_runs(paragraph, token[1:-1], bold=bold, size=size, italic=italic)
        elif token.startswith("["):
            m = re.match(r"\[([^\]]+)\]\(([^)]+)\)", token)
            if m:
                label, url = m.group(1), m.group(2)
                _add_text_run(
                    paragraph, label, bold=bold, italic=italic, color=color or "1F4E79", size=size
                )
                if url.startswith("http") and url != label:
                    _add_text_run(
                        paragraph,
                        f"（{url}）",
                        bold=False,
                        italic=False,
                        color=GRAY,
                        size=(size - 1.0) if size else 9.4,
                    )
            else:
                _add_text_run(paragraph, token, bold=bold, italic=italic, color=color, size=size)
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            add_inline(paragraph, token[1:-1], bold=bold, italic=True, color=color, size=size)
        pos = match.end()
    if pos < len(text):
        _add_text_run(paragraph, text[pos:], bold=bold, italic=italic, color=color, size=size)


# ---------------------------------------------------------------------------
# Document setup
# ---------------------------------------------------------------------------


def configure_document() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(PAGE_WIDTH_CM)
    section.page_height = Cm(PAGE_HEIGHT_CM)
    section.top_margin = Cm(MARGIN_TOP_CM)
    section.bottom_margin = Cm(MARGIN_BOTTOM_CM)
    section.left_margin = Cm(MARGIN_X_CM)
    section.right_margin = Cm(MARGIN_X_CM)
    section.header_distance = Cm(1.25)
    section.footer_distance = Cm(1.15)

    normal = doc.styles["Normal"]
    normal.font.name = LATIN_BODY
    normal.font.size = Pt(BODY_SIZE)
    normal.font.color.rgb = RGBColor.from_string(TEXT)
    rpr = normal.element.get_or_add_rPr()
    _set_rfonts(rpr, LATIN_BODY, EAST_BODY)
    pf = normal.paragraph_format
    pf.line_spacing = BODY_LINE_SPACING
    pf.space_before = Pt(0)
    pf.space_after = Pt(2.5)

    heading_specs = {
        "Heading 1": (14.5, NAVY, 10, 4),
        "Heading 2": (11.2, BLUE, 6, 2),
        "Heading 3": (10.0, "334E68", 4, 1),
    }
    for name, (size, color, before, after) in heading_specs.items():
        set_style_font(doc, name, latin=LATIN_HEAD, east=EAST_HEAD, size=size, bold=True, color=color)
        pf = doc.styles[name].paragraph_format
        pf.space_before = Pt(before)
        pf.space_after = Pt(after)
        pf.keep_with_next = True
        pf.line_spacing = 1.18
        pf.first_line_indent = Pt(0)

    # A thin rule under every level-1 heading.
    h1 = doc.styles["Heading 1"]
    ppr = h1.element.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "3")
    bottom.set(qn("w:color"), BORDER)
    pbdr.append(bottom)
    _insert_before_first(ppr, pbdr, PPR_AFTER_PBDR)

    # Caption style
    caption = doc.styles["Caption"]
    caption.font.name = LATIN_HEAD
    caption.font.size = Pt(8.8)
    caption.font.bold = False
    caption.font.italic = False
    caption.font.color.rgb = RGBColor.from_string(GRAY)
    crpr = caption.element.get_or_add_rPr()
    _set_rfonts(crpr, LATIN_HEAD, EAST_HEAD)
    cpf = caption.paragraph_format
    cpf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cpf.space_before = Pt(3)
    cpf.space_after = Pt(8)
    cpf.keep_with_next = False
    cpf.line_spacing = 1.15
    return doc


def add_body_paragraph(doc: Any, text: str, *, first_line: bool = True, size: float | None = None) -> Any:
    paragraph = doc.add_paragraph()
    pf = paragraph.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing = BODY_LINE_SPACING
    pf.space_before = Pt(0)
    pf.space_after = Pt(2.5)
    if first_line:
        pf.first_line_indent = Pt(2 * BODY_SIZE)
    else:
        pf.first_line_indent = Pt(0)
    add_inline(paragraph, text, size=size or BODY_SIZE)
    return paragraph


def add_bullet(doc: Any, text: str) -> Any:
    paragraph = doc.add_paragraph()
    pf = paragraph.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.left_indent = Cm(0.7)
    pf.first_line_indent = Cm(-0.42)
    pf.line_spacing = 1.3
    pf.space_before = Pt(0)
    pf.space_after = Pt(1.5)
    run = paragraph.add_run("•  ")
    set_run_font(run, size=BODY_SIZE, color=BLUE, bold=True)
    add_inline(paragraph, text, size=BODY_SIZE)
    return paragraph


def add_note(doc: Any, text: str) -> Any:
    paragraph = doc.add_paragraph()
    pf = paragraph.paragraph_format
    pf.left_indent = Cm(0.32)
    pf.right_indent = Cm(0.15)
    pf.space_before = Pt(3)
    pf.space_after = Pt(7)
    pf.line_spacing = 1.3
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    shade(paragraph._p.get_or_add_pPr(), NOTE_FILL)
    set_paragraph_border(paragraph, left=("8FA9C4", "single", 2.25), space=6)
    add_inline(paragraph, text, size=9.2, color="3B4A5A")
    return paragraph


def add_code_block(doc: Any, text: str) -> Any:
    paragraph = doc.add_paragraph()
    pf = paragraph.paragraph_format
    pf.left_indent = Cm(0.25)
    pf.right_indent = Cm(0.15)
    pf.space_before = Pt(3)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.0
    pf.first_line_indent = Pt(0)
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    ppr = paragraph._p.get_or_add_pPr()
    shade(ppr, CODE_FILL)
    set_paragraph_border(paragraph, top=(CODE_BORDER, "single", 0.75), bottom=(CODE_BORDER, "single", 0.75), space=4)
    # Remove trailing blank lines.
    lines = text.rstrip("\n").split("\n")
    for i, line in enumerate(lines):
        run = paragraph.add_run(line)
        set_run_font(run, latin=MONO, east=MONO, size=7.8, color="24292F")
        if i < len(lines) - 1:
            run.add_break()
    return paragraph


def add_display_math(doc: Any, expr: str) -> Any:
    paragraph = doc.add_paragraph()
    pf = paragraph.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.space_before = Pt(3)
    pf.space_after = Pt(5)
    pf.line_spacing = 1.3
    pf.first_line_indent = Pt(0)
    _add_math_runs(paragraph, expr, size=11.0)
    return paragraph


def add_caption(doc: Any, text: str) -> Any:
    paragraph = doc.add_paragraph(style="Caption")
    add_inline(paragraph, text, size=9.0, color=GRAY)
    return paragraph


def add_image(doc: Any, src: Path, caption: str | None, base_dir: Path) -> Any:
    from PIL import Image

    path = (base_dir / src).resolve() if not src.is_absolute() else src
    if not path.exists():
        raise FileNotFoundError(f"image not found: {path}")
    with Image.open(path) as img:
        width_px, height_px = img.size
    aspect = width_px / height_px
    width_cm = min(12.0, TEXT_WIDTH_CM)
    if width_cm / aspect > 8.3:
        width_cm = 8.3 * aspect
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = paragraph.paragraph_format
    pf.space_before = Pt(5)
    pf.space_after = Pt(1)
    pf.keep_with_next = True
    pf.first_line_indent = Pt(0)
    run = paragraph.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    if caption:
        cap = add_caption(doc, caption)
        cap.paragraph_format.keep_with_next = False
        cap.paragraph_format.space_before = Pt(1)
        cap.paragraph_format.space_after = Pt(8)
    return paragraph


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _split_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [cell.strip() for cell in line.split("|")]


def _is_separator(line: str) -> bool:
    cells = _split_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells)


def _column_widths(header: Sequence[str], rows: Sequence[Sequence[str]], ncols: int) -> list[float]:
    def visual_len(text: str) -> int:
        plain = re.sub(r"[`*$]|\\[a-zA-Z]+", "", text)
        return sum(2 if ord(ch) > 0x2E80 else 1 for ch in plain)

    if ncols == 2:
        weights = [0.42, 0.58]
    elif ncols == 3:
        weights = [0.26, 0.42, 0.32]
    elif ncols == 4:
        weights = [0.22, 0.30, 0.28, 0.20]
    elif ncols == 5:
        weights = [0.16, 0.22, 0.23, 0.20, 0.19]
    else:
        lengths = []
        for col in range(ncols):
            vals = [visual_len(header[col]) if col < len(header) else 0]
            vals += [visual_len(row[col]) if col < len(row) else 0 for row in rows]
            lengths.append(max(vals) + 2)
        total = sum(lengths) or 1
        weights = [max(0.09, min(0.42, v / total + 0.04)) for v in lengths]
        norm = sum(weights)
        weights = [w / norm for w in weights]
    total_cm = 15.7
    widths = [round(total_cm * w, 2) for w in weights]
    widths[-1] = round(total_cm - sum(widths[:-1]), 2)
    return widths


def add_table(
    doc: Any,
    caption: str | None,
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    aligns: Sequence[str],
) -> None:
    if caption:
        cap = add_caption(doc, caption)
        cap.paragraph_format.keep_with_next = True
        cap.paragraph_format.space_before = Pt(7)
        cap.paragraph_format.space_after = Pt(2)
    ncols = len(header)
    nrows = len(rows)
    table = doc.add_table(rows=nrows + 1, cols=ncols)
    table.style = doc.styles["Table Grid"]
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    body_size = 7.9 if ncols <= 4 else (7.7 if ncols == 5 else 7.3)
    widths = _column_widths(header, rows, ncols)
    set_table_fixed(table, widths)
    set_table_borders(table)
    set_cell_margins(table)

    fill_cells = [header] + [[str(c) for c in row] for row in rows]
    for r_idx in range(nrows + 1):
        row = table.rows[r_idx]
        set_cant_split(row)
        if r_idx == 0:
            set_repeat_header(row)
        for c_idx in range(ncols):
            cell = row.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            paragraph = cell.paragraphs[0]
            pf = paragraph.paragraph_format
            pf.space_before = Pt(0)
            pf.space_after = Pt(0)
            pf.line_spacing = 1.12
            pf.first_line_indent = Pt(0)
            if r_idx == 0 or c_idx < len(aligns) and aligns[c_idx] == "center":
                pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif c_idx < len(aligns) and aligns[c_idx] == "right":
                pf.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            else:
                pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
            content = fill_cells[r_idx][c_idx] if c_idx < len(fill_cells[r_idx]) else ""
            if r_idx == 0:
                shade_cell(cell, HEADER_FILL)
                add_inline(paragraph, content, bold=True, color="FFFFFF", size=body_size)
                for run in paragraph.runs:
                    if run.font.color.rgb is None:
                        run.font.color.rgb = RGBColor.from_string("FFFFFF")
            else:
                if r_idx % 2 == 0:
                    shade_cell(cell, ALT_FILL)
                add_inline(paragraph, content, color=TEXT, size=body_size)
    # Small spacer after each table.
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing = 0.6


# ---------------------------------------------------------------------------
# Markdown parsing / rendering
# ---------------------------------------------------------------------------


def _is_cjk(ch: str) -> bool:
    return ord(ch) >= 0x2E80


def _join_lines(lines: Sequence[str]) -> str:
    if not lines:
        return ""
    out = lines[0]
    for line in lines[1:]:
        if out and _is_cjk(out[-1]) or line and _is_cjk(line[0]):
            out += line
        else:
            out += " " + line
    return out


def collect_headings(lines: Sequence[str], levels: int = TOC_LEVELS) -> list[tuple[int, str]]:
    headings: list[tuple[int, str]] = []
    in_code = False
    for raw in lines:
        line = raw.rstrip()
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = re.match(r"^(#{2,4})\s+(.+?)\s*$", line)
        if not m:
            continue
        lvl = len(m.group(1)) - 1  # ## -> 1, ### -> 2
        text = m.group(2).strip()
        if lvl <= levels and text not in {"摘要", "目录"}:
            headings.append((lvl, text))
    return headings


def _cover_blocks(lines: Sequence[str]) -> tuple[str, list[str], str | None, int]:
    """Return (title, meta paragraphs, cover note, index of first ## heading)."""
    title = ""
    meta: list[str] = []
    note: str | None = None
    idx = 0
    for idx, raw in enumerate(lines):
        line = raw.strip()
        if line.startswith("# ") and not title:
            title = line[2:].strip()
            break
    start = idx + 1
    i = start
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("## "):
            break
        if line and not line.startswith(">") and not line.startswith("<!--"):
            meta.append(line)
        elif line.startswith(">"):
            note = line[1:].strip()
        i += 1
    return title, meta, note, i


def build_document(md_path: Path, out_path: Path, toc_pages: dict[str, int] | None = None) -> dict[str, Any]:
    text = md_path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    toc_pages = toc_pages or {}
    base_dir = md_path.parent
    headings = collect_headings(lines)

    title, cover_meta, cover_note, first_h2 = _cover_blocks(lines)
    if not title:
        raise ValueError("report Markdown must start with a level-1 title (# ...)")

    doc = configure_document()

    # ---- Cover ------------------------------------------------------------
    for _ in range(4):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0

    subtitle = cover_meta[0] if cover_meta else "实验报告"
    author = cover_meta[1] if len(cover_meta) > 1 else ""
    date = cover_meta[2] if len(cover_meta) > 2 else ""

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(16)
    add_inline(p, subtitle, bold=True, color=BLUE, size=14.0)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.32
    add_inline(p, title, bold=True, color=NAVY, size=22.0)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.left_indent = Cm(5.2)
    p.paragraph_format.right_indent = Cm(5.2)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(26)
    set_paragraph_border(p, bottom=(BLUE, "single", 1.5), space=1)

    for value, size, before in ((author, 12.5, 0), (date, 11.5, 8)):
        if not value:
            continue
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.space_after = Pt(2)
        add_inline(p, value, color="333333", size=size)

    if cover_note:
        for _ in range(7):
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_inline(p, cover_note, color=GRAY, size=9.0)

    # ---- Abstract ---------------------------------------------------------
    i = first_h2
    in_abstract = False
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()
        if line.startswith("## "):
            heading = line[3:].strip()
            if heading == "摘要":
                in_abstract = True
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.page_break_before = True
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(12)
                run = p.add_run("摘 要")
                set_run_font(run, latin=LATIN_HEAD, east=EAST_HEAD, size=15.0, bold=True, color=NAVY)
                i += 1
                continue
            if heading == "目录":
                break
            if in_abstract:
                break
        if in_abstract:
            if not line:
                i += 1
                continue
            if line.startswith("**关键词") or line.startswith("关键词"):
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(8)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.line_spacing = 1.35
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                add_inline(p, line, size=BODY_SIZE)
            elif line.startswith(">"):
                add_note(doc, line[1:].strip())
            else:
                # gather consecutive non-empty lines as one paragraph
                paragraph_lines = [line]
                i += 1
                while i < len(lines) and lines[i].strip() and not lines[i].strip().startswith(("## ", "**关键词", "关键词", ">")):
                    paragraph_lines.append(lines[i].strip())
                    i += 1
                add_body_paragraph(doc, _join_lines(paragraph_lines))
                continue
        i += 1

    # ---- Table of contents ------------------------------------------------
    toc_idx = None
    for j, raw in enumerate(lines):
        if raw.strip() == "## 目录":
            toc_idx = j
            break
    if toc_idx is not None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.page_break_before = True
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(10)
        run = p.add_run("目 录")
        set_run_font(run, latin=LATIN_HEAD, east=EAST_HEAD, size=15.0, bold=True, color=NAVY)

        instr = f'TOC \\o "1-{TOC_LEVELS}" \\h \\z \\u'
        first = True
        last_paragraph: Any = None
        for lvl, heading in headings:
            paragraph = doc.add_paragraph()
            pf = paragraph.paragraph_format
            pf.space_before = Pt(2.2 if lvl == 1 else 0)
            pf.space_after = Pt(0)
            pf.line_spacing = 1.03
            pf.left_indent = Cm(0.0 if lvl == 1 else 0.7)
            pf.first_line_indent = Pt(0)
            pf.tab_stops.add_tab_stop(Cm(16.3), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
            if first:
                add_toc_begin(paragraph, instr)
                first = False
            add_inline(paragraph, heading, bold=(lvl == 1), color=TEXT if lvl == 1 else "333333", size=9.5 if lvl == 1 else 8.9)
            page = toc_pages.get(heading)
            run = paragraph.add_run("\t")
            set_run_font(run, size=9.5)
            run = paragraph.add_run(str(page) if page is not None else "—")
            set_run_font(run, size=9.5, bold=(lvl == 1), color=TEXT)
            last_paragraph = paragraph
        if last_paragraph is not None:
            add_toc_end(last_paragraph)

    # ---- Body -------------------------------------------------------------
    body_start_index = None
    for j, raw in enumerate(lines):
        if raw.strip().startswith("## ") and raw.strip()[3:].strip() not in {"摘要", "目录"}:
            body_start_index = j
            break
    if body_start_index is None:
        raise ValueError("no body sections found")

    # New section for the body, page numbering restarts at 1.
    section = doc.add_section(WD_SECTION.NEW_PAGE)
    section.page_width = Cm(PAGE_WIDTH_CM)
    section.page_height = Cm(PAGE_HEIGHT_CM)
    section.top_margin = Cm(MARGIN_TOP_CM)
    section.bottom_margin = Cm(MARGIN_BOTTOM_CM)
    section.left_margin = Cm(MARGIN_X_CM)
    section.right_margin = Cm(MARGIN_X_CM)
    section.header_distance = Cm(1.15)
    section.footer_distance = Cm(1.05)

    sectpr = section._sectPr
    pgnum = OxmlElement("w:pgNumType")
    pgnum.set(qn("w:start"), "1")
    _insert_before_first(
        sectpr,
        pgnum,
        (
            "w:cols", "w:formProt", "w:vAlign", "w:noEndnote", "w:titlePg",
            "w:textDirection", "w:bidi", "w:rtlGutter", "w:docGrid",
            "w:printerSettings", "w:sectPrChange",
        ),
    )

    section.header.is_linked_to_previous = False
    header_p = section.header.paragraphs[0]
    header_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header_p.paragraph_format.space_after = Pt(0)
    run = header_p.add_run("TrafficLens 实验报告")
    set_run_font(run, latin=LATIN_HEAD, east=EAST_HEAD, size=8.5, color="7A8699")
    set_paragraph_border(header_p, bottom=(BORDER, "single", 0.5), space=2)

    section.footer.is_linked_to_previous = False
    footer_p = section.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer_p.paragraph_format.space_before = Pt(0)
    run = footer_p.add_run("第 ")
    set_run_font(run, size=9.0, color=GRAY)
    add_field(footer_p, "PAGE", cached="1", font_size=9.0)
    run = footer_p.add_run(" 页")
    set_run_font(run, size=9.0, color=GRAY)

    i = body_start_index
    pending_table_caption: str | None = None
    heading_index = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()

        if not line:
            i += 1
            continue

        # Fenced code block ------------------------------------------------
        if line.startswith("```"):
            i += 1
            code_lines: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i].rstrip("\n"))
                i += 1
            i += 1
            add_code_block(doc, "\n".join(code_lines))
            continue

        # Headings ---------------------------------------------------------
        m = re.match(r"^(#{2,4})\s+(.+?)\s*$", line)
        if m:
            level = len(m.group(1)) - 1
            htext = m.group(2).strip()
            paragraph = doc.add_paragraph(style=f"Heading {min(level, 3)}")
            if level == 1 and htext.startswith(tuple(PAGE_BREAK_BEFORE)):
                paragraph.paragraph_format.page_break_before = True
            run = paragraph.add_run(htext)
            sizes = {1: 16.0, 2: 12.5, 3: 11.0}
            colors = {1: NAVY, 2: BLUE, 3: "334E68"}
            set_run_font(
                run,
                latin=LATIN_HEAD,
                east=EAST_HEAD,
                size=sizes.get(level, 11.0),
                bold=True,
                color=colors.get(level, "334E68"),
            )
            i += 1
            continue

        if line == "---":
            i += 1
            continue

        # Table caption + table --------------------------------------------
        if re.match(r"^表\s*\d+", line):
            # Only a caption when a table follows (blank lines allowed).
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith("|"):
                pending_table_caption = line
                i = j
                continue

        if line.startswith("|"):
            if i + 1 < len(lines) and _is_separator(lines[i + 1]):
                header_cells = _split_row(line)
                aligns: list[str] = []
                for spec in _split_row(lines[i + 1]):
                    spec = spec.replace(" ", "")
                    if spec.startswith(":") and spec.endswith(":"):
                        aligns.append("center")
                    elif spec.endswith(":"):
                        aligns.append("right")
                    else:
                        aligns.append("left")
                i += 2
                rows: list[list[str]] = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    rows.append(_split_row(lines[i]))
                    i += 1
                add_table(doc, pending_table_caption, header_cells, rows, aligns)
                pending_table_caption = None
                continue

        # Image ------------------------------------------------------------
        m = re.match(r"^!\[(.*?)\]\((.+?)\)\s*$", line)
        if m:
            alt = m.group(1).strip()
            src = m.group(2).strip()
            caption = None
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and re.match(r"^图\s*\d+", lines[j].strip()):
                caption = lines[j].strip()
                i = j
            add_image(doc, Path(src), caption, base_dir)
            i += 1
            continue

        # Figure caption without an image (should not happen) --------------
        if re.match(r"^图\s*\d+", line):
            add_caption(doc, line)
            i += 1
            continue

        # Blockquote note --------------------------------------------------
        if line.startswith(">"):
            add_note(doc, line[1:].strip())
            i += 1
            continue

        # Display math -----------------------------------------------------
        if line.startswith("$$") and line.endswith("$$") and len(line) > 4:
            add_display_math(doc, line[2:-2].strip())
            i += 1
            continue

        # Bullets ----------------------------------------------------------
        if line.startswith("- "):
            add_bullet(doc, line[2:].strip())
            i += 1
            continue

        # References -------------------------------------------------------
        if re.match(r"^\[\d+\]\s+", line):
            paragraph = doc.add_paragraph()
            pf = paragraph.paragraph_format
            pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf.left_indent = Cm(0.7)
            pf.first_line_indent = Cm(-0.7)
            pf.line_spacing = 1.08
            pf.space_before = Pt(0)
            pf.space_after = Pt(1.5)
            add_inline(paragraph, line, size=8.4)
            i += 1
            continue

        # Ordinary paragraph ----------------------------------------------
        paragraph_lines = [line]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith(("```", "|", "![", ">", "- ", "$$"))
                or re.match(r"^#{2,4}\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
                or re.match(r"^\*\*关键词", nxt)
                or re.match(r"^表\s*\d+", nxt)
                or re.match(r"^图\s*\d+", nxt)
                or re.match(r"^\[\d+\]\s+", nxt)
                or nxt == "---"
            ):
                break
            paragraph_lines.append(nxt)
            i += 1
        add_body_paragraph(doc, _join_lines(paragraph_lines))

    doc.save(out_path)
    return {
        "title": title,
        "headings": headings,
        "toc_entries": len(headings),
        "output": str(out_path),
    }


# ---------------------------------------------------------------------------
# PDF export / measurement
# ---------------------------------------------------------------------------


def export_pdf(docx_path: Path, pdf_path: Path) -> None:
    if not LIBREOFFICE_NODE.exists() or not LIBREOFFICE_CLI.exists():
        raise FileNotFoundError("LibreOffice Kit CLI not found; see the office-export-pdf skill")
    # The inherited TEMP/TMP of this session point at a mis-encoded user profile
    # path (the Windows user name is non-ASCII), which makes LibreOffice Kit's
    # mkdtemp fail with EPERM.  Point the child process at a writable workspace
    # temp directory instead; this does not change the conversion itself.
    tmp_dir = HERE / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    pdf_path.unlink(missing_ok=True)
    result = subprocess.run(
        [
            str(LIBREOFFICE_NODE),
            str(LIBREOFFICE_CLI),
            "convert",
            "--input",
            str(docx_path),
            "--output",
            str(pdf_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(f"PDF export failed ({result.returncode}): {result.stderr[-2000:]}")
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        raise RuntimeError("PDF export produced no output")
    if pdf_path.read_bytes()[:5] != b"%PDF-":
        raise RuntimeError("output is not a PDF")


def measure_pdf(pdf_path: Path, headings: Sequence[tuple[int, str]]) -> dict[str, Any]:
    import pymupdf

    doc = pymupdf.open(pdf_path)
    pages_text: list[str] = [page.get_text() for page in doc]
    page_count = doc.page_count

    def norm(value: str) -> str:
        return re.sub(r"\s+", "", value).replace("\u00a0", "")

    body_start = None
    for idx, text in enumerate(pages_text):
        for raw_line in text.splitlines():
            if re.fullmatch(r"第\s*1\s*页", raw_line.strip()):
                body_start = idx + 1  # 1-based physical page
                break
        if body_start is not None:
            break
    if body_start is None:
        # Fallback: page after the TOC page.
        toc_page = None
        for idx, text in enumerate(pages_text):
            if "目 录" in norm(text) or "目录" in norm(text):
                toc_page = idx + 1
        body_start = (toc_page + 1) if toc_page else 1

    line_sets: list[set[str]] = [set(norm(line) for line in text.splitlines() if line.strip()) for text in pages_text]
    mapping: dict[str, int] = {}
    misses: list[str] = []
    prev_phys = body_start
    for _lvl, heading in headings:
        key = norm(heading)
        found = None
        for phys in range(prev_phys, page_count + 1):
            lines = line_sets[phys - 1]
            if key in lines:
                found = phys
                break
        if found is None:
            # Relaxed search (heading may be wrapped or merged with a rule).
            for phys in range(prev_phys, page_count + 1):
                for candidate in line_sets[phys - 1]:
                    if key and key in candidate and len(candidate) <= len(key) + 6:
                        found = phys
                        break
                if found is not None:
                    break
        if found is None:
            misses.append(heading)
        else:
            mapping[heading] = found - body_start + 1
            prev_phys = found

    return {
        "page_count": page_count,
        "body_start_physical": body_start,
        "toc_pages": mapping,
        "misses": misses,
    }


def finalize(md_path: Path, docx_path: Path, pdf_path: Path) -> dict[str, Any]:
    headings = collect_headings(md_path.read_text(encoding="utf-8-sig").splitlines())
    toc_pages: dict[str, int] = {}
    if TOC_PAGES_JSON.exists():
        try:
            toc_pages = {str(k): int(v) for k, v in json.loads(TOC_PAGES_JSON.read_text(encoding="utf-8-sig")).items()}
        except Exception:
            toc_pages = {}

    # First pass: build + export, then measure the real heading pages.
    build_document(md_path, docx_path, toc_pages)
    export_pdf(docx_path, pdf_path)
    measured = measure_pdf(pdf_path, headings)
    if measured["misses"]:
        print("WARNING: headings not found in PDF:", measured["misses"], file=sys.stderr)

    # Second pass: rebuild with the measured page numbers cached in the TOC.
    final_pages = measured["toc_pages"]
    build_document(md_path, docx_path, final_pages)
    export_pdf(docx_path, pdf_path)
    verify = measure_pdf(pdf_path, headings)
    if verify["toc_pages"] != final_pages:
        # Layout shifted; rebuild once more using the new measurements.
        final_pages = verify["toc_pages"]
        build_document(md_path, docx_path, final_pages)
        export_pdf(docx_path, pdf_path)
        verify = measure_pdf(pdf_path, headings)

    TOC_PAGES_JSON.write_text(
        json.dumps(final_pages, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "docx": str(docx_path),
        "pdf": str(pdf_path),
        "page_count": verify["page_count"],
        "body_start_physical": verify["body_start_physical"],
        "toc_pages": final_pages,
        "misses": verify["misses"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--md", default=str(DEFAULT_MD))
    parser.add_argument("--docx", default=str(DEFAULT_DOCX))
    parser.add_argument("--pdf", default=str(DEFAULT_PDF))
    parser.add_argument("--toc-pages", help="JSON file with heading -> body page numbers")
    parser.add_argument("--finalize", action="store_true", help="build, export PDF, fix TOC pages, re-export")
    args = parser.parse_args(argv)

    md_path = Path(args.md)
    docx_path = Path(args.docx)
    pdf_path = Path(args.pdf)
    if args.finalize:
        info = finalize(md_path, docx_path, pdf_path)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    toc_pages: dict[str, int] = {}
    if args.toc_pages:
        toc_pages = {str(k): int(v) for k, v in json.loads(Path(args.toc_pages).read_text(encoding="utf-8-sig")).items()}
    info = build_document(md_path, docx_path, toc_pages)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
