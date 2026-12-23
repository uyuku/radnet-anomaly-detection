"""
Shared DOCX (OpenXML) and PDF (LaTeX) Document Builder for MUH401 Reports.

Produces:
- report.docx with CEV309/MUH401 cover page (including Hacettepe University logo),
  Times New Roman typography, centered Abstract heading, automatic Word fields for
  Table of Contents (TOC), List of Tables (LOT), and List of Figures (LOF), SEQ fields
  on all Table/Figure captions, single-page 4-column List of Abbreviations, embedded
  300 dpi PNGs, a. b. c. enumerated procedures, formatted tables, numbered equations,
  clean Unicode inline math, and clickable [1], [2] bookmark-linked references.
- report.pdf compiled with pdflatex or tectonic (see latex_command) using Times New Roman (ptm), CEV309/MUH401
  cover page with Hacettepe logo, centered Abstract heading, black TOC/LOT/LOF links,
  single-page 4-column List of Abbreviations, strict [H] float placement (no mid-sentence
  float interruptions), multi-page longtable support for long tables, proper inline $...$
  LaTeX math, aligned multi-line equations, and clickable \\cite{...} numbered references.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import unicodedata
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from word_math import MATH_NS, equation_lines

ROOT = Path(__file__).resolve().parent.parent
REFERENCES_JSON = ROOT / "report_work" / "references.json"


def load_reference_pool() -> dict[str, dict]:
    """Bibliography entries by citation key, each with `intext_author` and `full_ref`."""
    return json.loads(REFERENCES_JSON.read_text(encoding="utf-8"))


def latex_command() -> list[str]:
    """
    Command that compiles a .tex file in the current directory.

    The environment variable RADNET_LATEX names the engine (pdflatex, xelatex or tectonic, or a
    path to one). Without it, the first of pdflatex and tectonic on the PATH is used.
    """
    choice = os.environ.get("RADNET_LATEX", "")
    engine = shutil.which(choice) if choice else shutil.which("pdflatex") or shutil.which("tectonic")
    if engine is None:
        wanted = f"RADNET_LATEX={choice}" if choice else "pdflatex or tectonic"
        raise RuntimeError(f"No LaTeX engine found ({wanted}). report.docx and report.tex were written; report.pdf was not.")
    if "tectonic" in Path(engine).stem.lower():
        return [engine, "-X", "compile", "--keep-logs", "report.tex"]
    return [engine, "-interaction=nonstopmode", "-halt-on-error", "report.tex"]


def compile_pdf(out_dir: Path) -> Path:
    """Compiles report.tex; raises when the engine fails or a reference stays undefined."""
    pdf_path = out_dir / "report.pdf"
    command = latex_command()
    passes = 1 if "compile" in command else 3
    for _ in range(passes):
        res = subprocess.run(command, cwd=str(out_dir), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            raise RuntimeError(f"{command[0]} failed in {out_dir}:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    log_path = out_dir / "report.log"
    log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    problems = [
        line for line in log.splitlines()
        if "undefined" in line.lower() or "Missing character" in line or "multiply defined" in line
    ]
    for ext in (".aux", ".log", ".toc", ".lot", ".lof", ".out"):
        (out_dir / f"report{ext}").unlink(missing_ok=True)
    if problems:
        raise RuntimeError("LaTeX reported problems:\n" + "\n".join(sorted(set(problems))[:20]))
    return pdf_path


TEXT_WIDTH_DXA = 9072  # A4 with margins of 2.5 cm, in twentieths of a point
SUB, SUP, END = "\ue000", "\ue001", "\ue002"  # private-use marks for sub/superscript spans


def store_page_numbers(docx_path: Path) -> None:
    """Writes the page numbers of the lists into the Word file if RADNET_OFFICE_PYTHON names a LibreOffice Python."""
    office_python = os.environ.get("RADNET_OFFICE_PYTHON")
    if not office_python:
        return
    out = subprocess.run([office_python, str(Path(__file__).with_name("word_pages.py")), str(docx_path)], capture_output=True, text=True, check=True).stdout
    pages = json.loads(out.strip().splitlines()[-1])
    with zipfile.ZipFile(docx_path) as zf:
        parts = [(item, zf.read(item)) for item in zf.infolist()]
    pattern = re.compile(r"( PAGEREF (\w+) \\h </w:instrText></w:r><w:r><w:fldChar w:fldCharType=\"separate\"/></w:r><w:r>.*?<w:t[^>]*>)[^<]*(</w:t>)")
    with zipfile.ZipFile(docx_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item, data in parts:
            if item.filename == "word/document.xml":
                data = pattern.sub(lambda m: f"{m.group(1)}{pages[m.group(2)]}{m.group(3)}", data.decode("utf-8")).encode("utf-8")
            zf.writestr(item, data)


def latex_inline_to_docx_text(s: str) -> str:
    """
    Converts inline LaTeX math ($...$) into Unicode text for DOCX. Sub- and superscripts are
    marked with SUB/SUP ... END; `_w_run` turns the marks into raised or lowered runs.
    """
    def _conv_math(m: re.Match) -> str:
        expr = m.group(1)
        reps = [
            ("\\Delta ", "Δ"),
            ("\\Delta", "Δ"),
            ("\\Omega", "Ω"),
            ("\\Phi", "Φ"),
            ("\\mu", "μ"),
            ("\\sigma", "σ"),
            ("\\varepsilon", "ε"),
            ("\\epsilon", "ε"),
            ("\\alpha", "α"),
            ("\\beta", "β"),
            ("\\gamma", "γ"),
            ("\\lambda", "λ"),
            ("\\tau", "τ"),
            ("\\pi", "π"),
            ("\\to", "→"),
            ("\\in", "∈"),
            ("\\neq", "≠"),
            ("\\le", "≤"),
            ("\\ge", "≥"),
            ("\\gg", "≫"),
            ("\\approx", "≈"),
            ("\\sim", "~"),
            ("\\times", "×"),
            ("\\pm", "±"),
            ("\\dots", "..."),
            ("\\sum", "∑"),
            ("\\cdot", "·"),
            ("\\ln", "ln"),
            ("\\max", "max"),
            ("\\bar{L}", "L̄"),
            ("\\bar{Z}", "Z̄"),
            ("\\mathbf{C}", "C"),
            ("\\mathbf{s}", "s"),
            ("\\;", " "),
            ("\\,", " "),
            ("\\%", "%"),
            ("\\{", "{"),
            ("\\}", "}"),
            ("\\|", "||"),
        ]
        for old, new in reps:
            expr = expr.replace(old, new)
        expr = re.sub(r"\\hat\{(\w)\}", "\\1\u0302", expr)
        expr = re.sub(r"\\text\{([^{}]+)\}", r"\1", expr)
        expr = re.sub(r"\\mathbf\{([^{}]+)\}", r"\1", expr)
        for _ in range(3):
            expr = re.sub(r"_\{([^{}]*)\}", SUB + r"\1" + END, expr)
            expr = re.sub(r"\^\{([^{}]*)\}", SUP + r"\1" + END, expr)
        expr = re.sub(r"_(\w)", SUB + r"\1" + END, expr)
        expr = re.sub(r"\^(\w)", SUP + r"\1" + END, expr)
        return re.sub(r"(?<=\d)-(?=\d)|(?<![\w)])-(?=\d)", "\u2212", expr)

    return re.sub(r"\$([^$]+)\$", _conv_math, str(s))


TEX_ACCENTS = {
    "\u0300": "\\`", "\u0301": "\\'", "\u0302": "\\^", "\u0303": "\\~", "\u0304": "\\=", "\u0306": "\\u",
    "\u0307": "\\.", "\u0308": '\\"', "\u030a": "\\r", "\u030b": "\\H", "\u030c": "\\v", "\u0327": "\\c", "\u0328": "\\k",
}
TEX_LETTERS = {"ı": "{\\i}", "ł": "{\\l}", "Ł": "{\\L}", "ø": "{\\o}", "Ø": "{\\O}", "ß": "{\\ss}", "’": "'", "‘": "`", "“": "``", "”": "''"}


def tex_letter(ch: str) -> str:
    """LaTeX command for a letter outside ASCII, so that every engine prints it correctly."""
    if ord(ch) < 128:
        return ch
    if ch in TEX_LETTERS:
        return TEX_LETTERS[ch]
    parts = unicodedata.normalize("NFD", ch)
    if len(parts) == 2 and parts[1] in TEX_ACCENTS and ord(parts[0]) < 128:
        return f"{TEX_ACCENTS[parts[1]]}{{{parts[0]}}}"
    raise ValueError(f"No LaTeX form for character {ch!r} (U+{ord(ch):04X})")


def get_png_dimensions(png_path: Path) -> tuple[int, int]:
    """Reads width and height in pixels from a PNG file header."""
    with open(png_path, "rb") as f:
        header = f.read(24)
    w, h = struct.unpack(">II", header[16:24])
    return w, h


def _w_run(text: str, bold: bool = False, italic: bool = False, size_half_pt: int = 24, color: str = "000000", underline: bool = False) -> str:
    """Creates a WordprocessingML w:r element with Times New Roman formatting."""
    rpr = [
        '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>',
    ]
    if bold:
        rpr.append("<w:b/>")
    if italic:
        rpr.append("<w:i/>")
    rpr += [f'<w:color w:val="{color}"/>', f'<w:sz w:val="{size_half_pt}"/>', f'<w:szCs w:val="{size_half_pt}"/>']
    if underline:
        rpr.append('<w:u w:val="single"/>')
    rpr_str = "".join(rpr)
    runs = []
    for part in re.split(f"([{SUB}{SUP}][^{SUB}{SUP}{END}]*{END})", text):
        if not part:
            continue
        shift = {SUB: '<w:vertAlign w:val="subscript"/>', SUP: '<w:vertAlign w:val="superscript"/>'}.get(part[0], "")
        clean = xml_escape(re.sub(f"[{SUB}{SUP}{END}]", "", part))
        runs.append(f'<w:r><w:rPr>{rpr_str}{shift}</w:rPr><w:t xml:space="preserve">{clean}</w:t></w:r>')
    return "".join(runs)


def _w_runs_with_citations(text: str, key_to_num: dict[str, int], size_half_pt: int = 24, bold: bool = False, italic: bool = False) -> str:
    """
    Converts inline $...$ math to clean Unicode and parses [[CITE:k1,k2,...]] tokens into
    clickable Word internal bookmark hyperlinks [1], [1, 2], etc.
    """
    clean_text = latex_inline_to_docx_text(text)
    pattern = re.compile(r"\[\[CITE:([A-Za-z0-9_,\s]+)\]\]")
    pos = 0
    out: list[str] = []
    for m in pattern.finditer(clean_text):
        if m.start() > pos:
            out.append(_w_run(clean_text[pos:m.start()], bold=bold, italic=italic, size_half_pt=size_half_pt))
        keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
        nums = [key_to_num[k] for k in keys if k in key_to_num]
        if nums:
            out.append(_w_run("[", bold=bold, italic=italic, size_half_pt=size_half_pt, color="000000"))
            for idx, n in enumerate(nums):
                if idx > 0:
                    out.append(_w_run(", ", bold=bold, italic=italic, size_half_pt=size_half_pt, color="000000"))
                run_link = _w_run(str(n), bold=bold, italic=italic, size_half_pt=size_half_pt, color="000000")
                out.append(f'<w:hyperlink w:anchor="ref_{n}" w:history="1">{run_link}</w:hyperlink>')
            out.append(_w_run("]", bold=bold, italic=italic, size_half_pt=size_half_pt, color="000000"))
        pos = m.end()
    if pos < len(clean_text):
        out.append(_w_run(clean_text[pos:], bold=bold, italic=italic, size_half_pt=size_half_pt))
    return "".join(out)


def _w_para(runs_xml: str, style: str = "Normal", align: str = "both", space_before: int = 0, space_after: int = 140,
            line_spacing: int = 276, page_break_before: bool = False, keep_next: bool = False, indent_first: int = 0,
            indent_hanging: int = 0, indent_left: int = 0, tabs: str = "") -> str:
    """Creates a WordprocessingML w:p element."""
    ppr = [f'<w:pStyle w:val="{style}"/>']
    if keep_next:
        ppr.append("<w:keepNext/>")
    if page_break_before:
        ppr.append("<w:pageBreakBefore/>")
    if tabs:
        ppr.append(f"<w:tabs>{tabs}</w:tabs>")
    ppr.append(f'<w:spacing w:before="{space_before}" w:after="{space_after}" w:line="{line_spacing}" w:lineRule="auto"/>')
    if indent_first or indent_hanging or indent_left:
        ind_attrs = []
        if indent_left:
            ind_attrs.append(f'w:left="{indent_left}"')
        if indent_first:
            ind_attrs.append(f'w:firstLine="{indent_first}"')
        if indent_hanging:
            ind_attrs.append(f'w:hanging="{indent_hanging}"')
        ppr.append(f'<w:ind {" ".join(ind_attrs)}/>')
    ppr.append(f'<w:jc w:val="{align}"/>')
    return f'<w:p><w:pPr>{"".join(ppr)}</w:pPr>{runs_xml}</w:p>'


def _w_bookmark(name: str, bookmark_id: int, runs_xml: str) -> str:
    """Wraps runs in a bookmark, the target of an entry in the lists at the front."""
    return f'<w:bookmarkStart w:id="{bookmark_id}" w:name="{name}"/>{runs_xml}<w:bookmarkEnd w:id="{bookmark_id}"/>'


def _w_field_block(instr: str, entries: list[tuple[str, str]]) -> str:
    """
    A Word field (table of contents, list of tables or figures) with stored entries (text, bookmark).
    Word fills the page numbers when it updates the fields on opening.
    """
    out = [
        '<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="120" w:lineRule="auto"/></w:pPr>'
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        f'<w:r><w:instrText xml:space="preserve"> {xml_escape(instr)} </w:instrText></w:r>'
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r></w:p>'
    ]
    for text, bookmark in entries:
        indent = 280 if text.startswith(" ") else 0
        runs = (
            _w_run(latex_inline_to_docx_text(text.strip()), size_half_pt=22)
            + "<w:r><w:tab/></w:r>"
            + '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
            + f'<w:r><w:instrText xml:space="preserve"> PAGEREF {bookmark} \\h </w:instrText></w:r>'
            + '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            + _w_run(" ", size_half_pt=22)
            + '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
        )
        out.append(_w_para(
            f'<w:hyperlink w:anchor="{bookmark}" w:history="1">{runs}</w:hyperlink>', align="left", space_before=20, space_after=40, line_spacing=240,
            indent_left=indent, tabs=f'<w:tab w:val="right" w:leader="dot" w:pos="{TEXT_WIDTH_DXA}"/>',
        ))
    out.append('<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="120" w:lineRule="auto"/></w:pPr><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')
    return "".join(out)


def _w_equation(latex: str, number: int) -> str:
    """A numbered Word equation: a table without borders that keeps the number at the right margin."""
    widths = [TEXT_WIDTH_DXA // 12, TEXT_WIDTH_DXA - 2 * (TEXT_WIDTH_DXA // 12), TEXT_WIDTH_DXA // 12]
    formula = "".join(
        '<w:p><w:pPr><w:keepNext/><w:spacing w:before="40" w:after="40"/><w:jc w:val="center"/></w:pPr>'
        f'<m:oMathPara><m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr>{line}</m:oMathPara></w:p>'
        for line in equation_lines(latex)
    )
    cells = [_w_para("", space_after=0, keep_next=True), formula, _w_para(_w_run(f"({number})"), align="right", space_after=0, keep_next=True)]
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    row = "".join(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>{cell}</w:tc>' for w, cell in zip(widths, cells))
    return (
        f'<w:tbl><w:tblPr><w:tblW w:w="{TEXT_WIDTH_DXA}" w:type="dxa"/><w:tblLayout w:type="fixed"/></w:tblPr>'
        f'<w:tblGrid>{grid}</w:tblGrid><w:tr><w:trPr><w:cantSplit/></w:trPr>{row}</w:tr></w:tbl>'
    )


def _w_caption(kind: str, num: int, text: str) -> str:
    """Creates a Word Caption paragraph with a native SEQ field so LOT/LOF fields index it."""
    clean_cap = latex_inline_to_docx_text(text)
    runs = (
        _w_run(f"{kind} ", bold=True, size_half_pt=20)
        + f'<w:fldSimple w:instr="SEQ {kind} \\* ARABIC"><w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:b/><w:sz w:val="20"/></w:rPr><w:t>{num}</w:t></w:r></w:fldSimple>'
        + _w_run(f". {clean_cap}", bold=False, size_half_pt=20)
    )
    runs = _w_bookmark(f"_Toc_{kind}_{num}", (2000 if kind == "Table" else 3000) + num, runs)
    return _w_para(runs, style="Caption", align="both", space_before=80, space_after=120 if kind == "Table" else 220, line_spacing=240, keep_next=(kind == "Table"))


def _w_table(headers: list[str], rows: list[list[str]], col_pcts: list[float] | None = None, width_pct: int = 5000,
             align_table: str = "center", key_to_num: dict[str, int] | None = None, font_half_pt: int = 19, center_from: int = 99) -> str:
    """
    A Word table in Times New Roman with fixed column widths. Columns from `center_from` on are centred.
    Tables of up to 20 rows are kept on one page.
    """
    borders = (
        '<w:tblBorders>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/><w:left w:val="nil"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/><w:right w:val="nil"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/><w:insideV w:val="nil"/>'
        '</w:tblBorders>'
    )
    tbl_pr = (
        f'<w:tblPr><w:tblW w:w="{TEXT_WIDTH_DXA * width_pct // 5000}" w:type="dxa"/>'
        f'<w:jc w:val="{align_table}"/>'
        f'{borders}<w:tblLayout w:type="fixed"/>'
        '<w:tblCellMar><w:top w:w="55" w:type="dxa"/><w:bottom w:w="55" w:type="dxa"/>'
        '<w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar>'
        '</w:tblPr>'
    )

    ncols = len(headers)
    if not col_pcts or len(col_pcts) != ncols:
        col_pcts = [1.0 / ncols] * ncols
    total_pct = sum(col_pcts)
    col_units = [int(round(p / total_pct * TEXT_WIDTH_DXA * width_pct / 5000)) for p in col_pcts]
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_units)
    keep_together = len(rows) <= 20

    h_cells = []
    for c_idx, (h, cw) in enumerate(zip(headers, col_units)):
        cell_p = _w_para(
            _w_run(latex_inline_to_docx_text(h), bold=True, size_half_pt=font_half_pt, color="000000"),
            align="center" if c_idx >= center_from else "left", space_before=16, space_after=16, line_spacing=215, keep_next=True,
        )
        h_cells.append(
            f'<w:tc><w:tcPr><w:tcW w:w="{cw}" w:type="dxa"/>'
            '<w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders>'
            '<w:shd w:val="clear" w:color="auto" w:fill="EFEFEF"/></w:tcPr>'
            f'{cell_p}</w:tc>'
        )
    tr_list = [f'<w:tr><w:trPr><w:tblHeader/></w:trPr>{"".join(h_cells)}</w:tr>']

    for r_idx, row in enumerate(rows):
        fill = "FAFAFA" if r_idx % 2 == 1 else "FFFFFF"
        if len(row) == 1:  # subheading over all columns
            text = _w_para(_w_run(str(row[0]), bold=True, size_half_pt=font_half_pt), align="left", space_before=16, space_after=16, line_spacing=215, keep_next=True)
            tr_list.append(
                f'<w:tr><w:trPr><w:cantSplit/></w:trPr><w:tc><w:tcPr><w:tcW w:w="{sum(col_units)}" w:type="dxa"/><w:gridSpan w:val="{ncols}"/>'
                f'<w:shd w:val="clear" w:color="auto" w:fill="FFFFFF"/></w:tcPr>{text}</w:tc></w:tr>'
            )
            continue
        c_list = []
        for c_idx, (cell, cw) in enumerate(zip(row, col_units)):
            if key_to_num:
                cell_runs = _w_runs_with_citations(str(cell), key_to_num, size_half_pt=font_half_pt)
            else:
                cell_runs = _w_run(latex_inline_to_docx_text(str(cell)), bold=False, size_half_pt=font_half_pt)
            cell_p = _w_para(
                cell_runs, align="center" if c_idx >= center_from else "left", space_before=16, space_after=16, line_spacing=215,
                keep_next=keep_together and r_idx < len(rows) - 1,
            )
            c_list.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{cw}" w:type="dxa"/>'
                f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/></w:tcPr>'
                f'{cell_p}</w:tc>'
            )
        tr_list.append(f'<w:tr><w:trPr><w:cantSplit/></w:trPr>{"".join(c_list)}</w:tr>')

    return f'<w:tbl>{tbl_pr}<w:tblGrid>{grid}</w:tblGrid>{"".join(tr_list)}</w:tbl>' + _w_para("", space_before=0, space_after=80)


def _w_image(rel_id: str, doc_pr_id: int, width_emu: int, height_emu: int, space_before: int = 100, space_after: int = 60) -> str:
    """Creates a centered inline drawing paragraph for a PNG image."""
    drawing = (
        '<w:r><w:drawing>'
        '<wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{width_emu}" cy="{height_emu}"/>'
        f'<wp:docPr id="{doc_pr_id}" name="Picture {doc_pr_id}"/>'
        '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:nvPicPr><pic:cNvPr id="{doc_pr_id}" name="fig_{doc_pr_id}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{width_emu}" cy="{height_emu}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>'
    )
    return _w_para(drawing, align="center", space_before=space_before, space_after=space_after, keep_next=True)


def build_docx_and_pdf(spec: dict, out_dir: Path) -> tuple[Path, Path]:
    """
    Builds both report.docx and report.pdf in out_dir from a unified report specification.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    docx_path = out_dir / "report.docx"
    pdf_path = out_dir / "report.pdf"
    pdf_path.unlink(missing_ok=True)
    tex_path = out_dir / "report.tex"

    body_xml: list[str] = []
    media_files: list[tuple[str, Path]] = []

    cited_keys: list[str] = spec.get("cited_keys", [])
    key_to_num: dict[str, int] = {k: i + 1 for i, k in enumerate(cited_keys)}

    toc_entries: list[tuple[str, str]] = []
    lot_entries: list[tuple[str, str]] = []
    lof_entries: list[tuple[str, str]] = []

    def heading(text: str, level: int = 1, **layout) -> str:
        """Heading paragraph with the bookmark that its entry in the table of contents points to."""
        number = len(headings)
        headings.append(text)
        runs = _w_bookmark(f"_Toc_Heading_{number}", 1000 + number, _w_run(text, bold=True, size_half_pt=28 if level == 1 else 24))
        return _w_para(runs, style=f"Heading{level}", align="left", **{"keep_next": True, **layout})

    headings: list[str] = []
    front = ["Abstract", "Table of Contents", "List of Tables", "List of Figures", "List of Abbreviations"]
    back = ["References"] + (["Task Distribution"] if spec.get("task_distribution") else [])
    all_headings = [(h, 1) for h in front]
    for sec in spec["sections"]:
        all_headings.append((f"{sec['number']} {sec['title']}", 1))
        all_headings += [(f"{sub['number']} {sub['title']}", 2) for sub in sec.get("subsections", [])]
    all_headings += [(h, 1) for h in back]
    toc_entries = [("    " * (level - 1) + text, f"_Toc_Heading_{i}") for i, (text, level) in enumerate(all_headings) if text != "Table of Contents"]
    t_counter = 0
    f_counter = 0
    for sec in spec["sections"]:
        for blk in sec.get("blocks", []):
            if blk["type"] == "table":
                t_counter += 1
                lot_entries.append((f"Table {t_counter}. {blk['caption']}", f"_Toc_Table_{t_counter}"))
            elif blk["type"] == "figure":
                f_counter += 1
                lof_entries.append((f"Figure {f_counter}. {blk['caption']}", f"_Toc_Figure_{f_counter}"))
        for sub in sec.get("subsections", []):
            for blk in sub.get("blocks", []):
                if blk["type"] == "table":
                    t_counter += 1
                    lot_entries.append((f"Table {t_counter}. {blk['caption']}", f"_Toc_Table_{t_counter}"))
                elif blk["type"] == "figure":
                    f_counter += 1
                    lof_entries.append((f"Figure {f_counter}. {blk['caption']}", f"_Toc_Figure_{f_counter}"))

    # 1. Cover Page (Hacettepe University MUH401 Template with Logo)
    cov = spec["cover"]
    logo_path = Path(cov.get("logo_path", ROOT / "report_work/hacettepe_logo.png"))
    if logo_path.exists():
        rel_logo = "rIdLogo"
        media_files.append((rel_logo, logo_path))
        lw, lh = get_png_dimensions(logo_path)
        logo_w_emu = int(2.6 / 2.54 * 914400)
        logo_h_emu = int(logo_w_emu * (lh / float(lw)))
        body_xml.append(_w_image(rel_logo, 999, logo_w_emu, logo_h_emu, space_before=20, space_after=100))

    body_xml.append(_w_para(_w_run("HACETTEPE UNIVERSITY", bold=True, size_half_pt=26), align="center", space_before=40, space_after=40))
    body_xml.append(_w_para(_w_run("FACULTY OF ENGINEERING", bold=True, size_half_pt=24), align="center", space_before=0, space_after=40))
    dept_line = cov.get("departments", "DEPARTMENT OF ENVIRONMENTAL ENGINEERING")
    body_xml.append(_w_para(_w_run(dept_line, bold=False, size_half_pt=22), align="center", space_before=0, space_after=220))

    body_xml.append(_w_para(_w_run(cov["course"], bold=False, size_half_pt=26), align="center", space_before=80, space_after=100))
    body_xml.append(_w_para(_w_run(cov["report_type"].upper(), bold=True, size_half_pt=26), align="center", space_before=40, space_after=180))
    body_xml.append(_w_para(_w_run(cov["title"], bold=True, size_half_pt=30), align="center", space_before=80, space_after=200, line_spacing=300))

    if cov.get("group_members"):
        if cov.get("group_name"):
            body_xml.append(_w_para(_w_run(cov["group_name"], bold=False, size_half_pt=24), align="center", space_before=60, space_after=100))
        member_rows = [[m[0], m[1], m[2]] for m in cov["group_members"]]
        body_xml.append(
            _w_table(
                ["Name", "Student ID", "Department"],
                member_rows,
                col_pcts=[0.36, 0.24, 0.40],
                width_pct=4600,
                align_table="center",
                font_half_pt=20,
            )
        )
        body_xml.append(_w_para(_w_run(cov["date"], bold=False, size_half_pt=22), align="center", space_before=140, space_after=60))
    else:
        if cov.get("supervisor"):
            body_xml.append(_w_para(_w_run("Supervisor", bold=True, size_half_pt=22), align="center", space_before=80, space_after=40))
            body_xml.append(_w_para(_w_run(cov["supervisor"], bold=False, size_half_pt=22), align="center", space_before=0, space_after=180))
        if cov.get("semester"):
            body_xml.append(_w_para(_w_run(f"Academic Year and Semester: {cov['semester']}", bold=False, size_half_pt=22), align="center", space_before=0, space_after=60))
        body_xml.append(_w_para(_w_run(f"Submission Date: {cov['date']}", bold=False, size_half_pt=22), align="center", space_before=0, space_after=260))
        body_xml.append(
            _w_table(
                ["Student Name", "Student ID"],
                [[cov["student"], cov["student_id"]]],
                col_pcts=[0.60, 0.40],
                width_pct=3400,
                align_table="center",
            )
        )

    # 2. Abstract (Times New Roman) + Optional Keywords
    body_xml.append(heading("Abstract", space_before=120, space_after=180, page_break_before=True))
    body_xml.append(_w_para(_w_runs_with_citations(spec["abstract"], key_to_num, size_half_pt=24), align="both", space_before=0, space_after=160))
    if spec.get("keywords"):
        kw_runs = _w_run("Keywords: ", bold=True, size_half_pt=24) + _w_run(spec["keywords"], size_half_pt=24)
        body_xml.append(_w_para(kw_runs, align="both", space_before=40, space_after=180))

    # 3. TOC, LOT, LOF, Single-Page 4-Column List of Abbreviations
    body_xml.append(heading("Table of Contents", space_before=120, space_after=120, page_break_before=True))
    body_xml.append(_w_field_block('TOC \\o "1-3" \\h \\z \\u', toc_entries))

    body_xml.append(heading("List of Tables", space_before=240, space_after=120))
    body_xml.append(_w_field_block('TOC \\h \\z \\c "Table"', lot_entries))

    body_xml.append(heading("List of Figures", space_before=240, space_after=120))
    body_xml.append(_w_field_block('TOC \\h \\z \\c "Figure"', lof_entries))

    abbr_list = spec["abbreviations"]
    half_len = (len(abbr_list) + 1) // 2
    abbr_4col_rows: list[list[str]] = []
    for i in range(half_len):
        left_pair = abbr_list[i]
        right_pair = abbr_list[i + half_len] if (i + half_len) < len(abbr_list) else ["", ""]
        abbr_4col_rows.append([left_pair[0], left_pair[1], right_pair[0], right_pair[1]])

    body_xml.append(heading("List of Abbreviations", space_before=120, space_after=120, page_break_before=True))
    body_xml.append(_w_table(["Abbr.", "Definition", "Abbr.", "Definition"], abbr_4col_rows, col_pcts=[0.13, 0.37, 0.13, 0.37], font_half_pt=17))

    # 4. Numbered Sections
    t_num = 0
    f_num = 0
    e_num = 0

    def render_blocks_docx(blocks: list[dict]) -> None:
        nonlocal t_num, f_num, e_num
        for blk in blocks:
            btype = blk["type"]
            if btype == "p":
                runs_xml = _w_runs_with_citations(blk["text"], key_to_num, size_half_pt=24)
                body_xml.append(_w_para(runs_xml, align="both", space_before=0, space_after=140))
            elif btype == "procedure":
                for idx, item in enumerate(blk["items"]):
                    letter = chr(ord("a") + idx)
                    runs = _w_run(f"{letter}. ", bold=True, size_half_pt=24) + _w_runs_with_citations(item, key_to_num, size_half_pt=24)
                    body_xml.append(_w_para(runs, align="both", space_before=30, space_after=90, indent_left=420, indent_hanging=280))
            elif btype == "equation":
                e_num += 1
                body_xml.append(_w_equation(blk["latex_formula"], e_num))
                body_xml.append(_w_para(_w_runs_with_citations(blk["where"], key_to_num, size_half_pt=24), align="both", space_before=0, space_after=140))
            elif btype == "table":
                t_num += 1
                body_xml.append(_w_caption("Table", t_num, blk["caption"]))
                body_xml.append(_w_table(blk["headers"], blk["rows"], col_pcts=blk.get("col_pcts"), key_to_num=key_to_num, center_from=blk.get("center_from", 99)))
            elif btype == "figure":
                f_num += 1
                png_path = Path(blk["png_path"])
                rel_id = f"rIdImg{f_num}"
                media_files.append((rel_id, png_path))
                pw, ph = get_png_dimensions(png_path)
                w_emu = int(15.6 / 2.54 * 914400)
                h_emu = int(w_emu * (ph / float(pw)))
                body_xml.append(_w_image(rel_id, f_num, w_emu, h_emu))
                body_xml.append(_w_caption("Figure", f_num, blk["caption"]))

    for s_idx, sec in enumerate(spec["sections"]):
        body_xml.append(
            heading(f"{sec['number']} {sec['title']}", space_before=220, space_after=140, page_break_before=(s_idx == 0))
        )
        render_blocks_docx(sec.get("blocks", []))
        for sub in sec.get("subsections", []):
            body_xml.append(
                heading(f"{sub['number']} {sub['title']}", level=2, space_before=180, space_after=100)
            )
            render_blocks_docx(sub.get("blocks", []))

    # 5. Numbered References [1], [2], ... with Bookmarks
    body_xml.append(heading("References", space_before=240, space_after=160, page_break_before=True))
    for idx, ref_str in enumerate(spec["references"], start=1):
        bm_start = f'<w:bookmarkStart w:id="{idx}" w:name="ref_{idx}"/>'
        bm_end = f'<w:bookmarkEnd w:id="{idx}"/>'
        runs = bm_start + _w_run(f"[{idx}] ", bold=True, size_half_pt=22, color="000000") + bm_end + _w_run(ref_str, size_half_pt=22)
        body_xml.append(_w_para(runs, align="left", space_before=0, space_after=120, indent_left=480, indent_hanging=480))

    # 6. Optional Task Distribution Section
    if spec.get("task_distribution"):
        td = spec["task_distribution"]
        body_xml.append(heading("Task Distribution", space_before=240, space_after=140, page_break_before=True))
        body_xml.append(_w_para(_w_runs_with_citations(td["intro"], key_to_num, size_half_pt=24), align="both", space_before=0, space_after=140))
        t_num += 1
        body_xml.append(_w_caption("Table", t_num, td["caption"]))
        td_rows_docx = [([r[0].replace("SUBHEADER:", "").strip()] if len(r) == 1 and str(r[0]).startswith("SUBHEADER:") else r) for r in td["rows"]]
        body_xml.append(_w_table(td["headers"], td_rows_docx, col_pcts=td.get("col_pcts"), key_to_num=key_to_num, font_half_pt=19))

    sect_pr = (
        '<w:sectPr>'
        '<w:footerReference w:type="default" r:id="rIdFooter"/>'
        '<w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1417" w:right="1417" w:bottom="1417" w:left="1417" w:header="708" w:footer="708" w:gutter="0"/>'
        '<w:titlePg/>'
        '</w:sectPr>'
    )

    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        f'xmlns:m="{MATH_NS}">'
        f'<w:body>{"".join(body_xml)}{sect_pr}</w:body></w:document>'
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
        '<w:name w:val="Normal"/><w:qFormat/>'
        '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:sz w:val="24"/></w:rPr>'
        '</w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading1">'
        '<w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>'
        '<w:pPr><w:outlineLvl w:val="0"/></w:pPr>'
        '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:b/><w:sz w:val="28"/><w:color w:val="000000"/></w:rPr>'
        '</w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading2">'
        '<w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>'
        '<w:pPr><w:outlineLvl w:val="1"/></w:pPr>'
        '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:b/><w:sz w:val="24"/><w:color w:val="000000"/></w:rPr>'
        '</w:style>'
        '<w:style w:type="paragraph" w:styleId="Caption">'
        '<w:name w:val="caption"/><w:basedOn w:val="Normal"/><w:qFormat/>'
        '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:sz w:val="20"/></w:rPr>'
        '</w:style>'
        '</w:styles>'
    )

    settings_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:updateFields w:val="true"/>'
        '</w:settings>'
    )

    footer_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
        '<w:fldSimple w:instr=" PAGE "><w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="22"/></w:rPr>'
        '<w:t>1</w:t></w:r></w:fldSimple></w:p></w:ftr>'
    )

    rels_items = [
        '<Relationship Id="rIdFooter" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>',
        '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
        '<Relationship Id="rIdSettings" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>',
    ]
    for idx, (rel_id, _) in enumerate(media_files, start=1):
        rels_items.append(
            f'<Relationship Id="{rel_id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/image{idx}.png"/>'
        )
    doc_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'{"".join(rels_items)}</Relationships>'
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '</Relationships>'
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="png" ContentType="image/png"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        '<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>'
        '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
        '</Types>'
    )

    if headings != [text for text, _ in all_headings]:
        raise ValueError("The headings of the document and of the table of contents differ")
    with zipfile.ZipFile(docx_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", root_rels_xml)
        zf.writestr("word/document.xml", doc_xml)
        zf.writestr("word/styles.xml", styles_xml)
        zf.writestr("word/settings.xml", settings_xml)
        zf.writestr("word/footer1.xml", footer_xml)
        zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
        for idx, (_, png_p) in enumerate(media_files, start=1):
            zf.write(png_p, f"word/media/image{idx}.png")
    store_page_numbers(docx_path)

    # -------------------------------------------------------------------------
    # Build LaTeX and compile the PDF
    # -------------------------------------------------------------------------
    def tex_caption(caption: str) -> str:
        """Caption with its title (text before the first colon, semicolon or full stop) for the lists of tables and figures."""
        title = re.split(r"[:;] |\. (?=[A-Z])", caption, maxsplit=1)[0].rstrip(".")
        return f"\\caption[{{{tex_escape(title)}}}]{{{tex_escape(caption)}}}"

    def tex_escape(s: str) -> str:
        """
        Preserves both [[CITE:...]] tokens and inline $...$ LaTeX math segments
        while escaping plain-text special characters.
        """
        placeholders: list[str] = []

        def _save_cite(m: re.Match) -> str:
            keys_clean = ",".join([k.strip() for k in m.group(1).split(",") if k.strip()])
            idx = len(placeholders)
            placeholders.append(f"\\cite{{{keys_clean}}}")
            return f"@@TOKENPLACEHOLDER{idx}@@"

        def _save_math(m: re.Match) -> str:
            idx = len(placeholders)
            placeholders.append(f"${m.group(1)}$")
            return f"@@TOKENPLACEHOLDER{idx}@@"

        s_tagged = re.sub(r"\[\[CITE:([A-Za-z0-9_,\s]+)\]\]", _save_cite, str(s))
        s_tagged = re.sub(r"\$([^$]+)\$", _save_math, s_tagged)

        replacements = [
            ("\\", "\\textbackslash{}"),
            ("&", "\\&"),
            ("%", "\\%"),
            ("$", "\\$"),
            ("#", "\\#"),
            ("_", "\\_"),
            ("{", "\\{"),
            ("}", "\\}"),
            ("~", "\\textasciitilde{}"),
            ("^", "\\textasciicircum{}"),
            ("–", "--"),
            ("—", "---"),
            ("→", "$\\to$"),
            ("±", "$\\pm$"),
            ("×", "$\\times$"),
            ("÷", "$\\div$"),
            ("≤", "$\\le$"),
            ("≥", "$\\ge$"),
            ("μ", "$\\mu$"),
            ("σ", "$\\sigma$"),
            ("λ", "$\\lambda$"),
            ("γ", "$\\gamma$"),
            ("−", "$-$"),
            ("°", "\\textdegree{}"),
        ]
        out_s = s_tagged
        for old, new in replacements:
            out_s = out_s.replace(old, new)
        out_s = "".join(tex_letter(ch) for ch in out_s)

        for idx, token_val in enumerate(placeholders):
            out_s = out_s.replace(f"@@TOKENPLACEHOLDER{idx}@@", token_val)
        return out_s

    rel_logo_tex = "../hacettepe_logo.png"
    if (out_dir / "figures/hacettepe_logo.png").exists():
        rel_logo_tex = "figures/hacettepe_logo.png"

    header_left = spec.get("header_left", "")
    header_right = spec.get("header_right", "")
    tex_lines = [
        "\\documentclass[12pt,a4paper]{article}",
        "\\usepackage[utf8]{inputenc}",
        "\\usepackage[T1]{fontenc}",
        "\\renewcommand{\\rmdefault}{ptm}",
        "\\usepackage[a4paper,top=2.5cm,bottom=2.4cm,left=2.4cm,right=2.4cm,headheight=15pt]{geometry}",
        "\\usepackage{amsmath,amssymb}",
        "\\usepackage{graphicx}",
        "\\usepackage{booktabs}",
        "\\usepackage{tabularx}",
        "\\usepackage{longtable}",
        "\\usepackage{array}",
        "\\usepackage{caption}",
        "\\usepackage{float}",
        "\\usepackage{fancyhdr}",
        "\\usepackage{xcolor}",
        "\\usepackage[colorlinks=true,linkcolor=black,citecolor=black,urlcolor=black]{hyperref}",
        "\\usepackage{parskip}",
        "\\setlength{\\parindent}{0pt}",
        "\\setlength{\\parskip}{5.5pt}",
        "\\renewcommand{\\baselinestretch}{1.12}",
        "\\sloppy",
        "\\captionsetup{font=small,labelfont=bf,labelsep=period}",
        "\\setcounter{secnumdepth}{3}",
        "\\setcounter{tocdepth}{3}",
    ]
    if header_left or header_right:
        tex_lines += [
            "\\pagestyle{fancy}",
            "\\fancyhf{}",
            f"\\fancyhead[L]{{\\small {tex_escape(header_left)}}}",
            f"\\fancyhead[R]{{\\small {tex_escape(header_right)}}}",
            "\\fancyfoot[C]{\\thepage}",
            "\\renewcommand{\\headrulewidth}{0.4pt}",
        ]
    tex_lines += [
        "\\begin{document}",
        "\\begin{titlepage}",
        "\\thispagestyle{empty}",
        "\\centering",
        "\\vspace*{0.1cm}",
        f"\\includegraphics[width=2.6cm]{{{rel_logo_tex}}}\\\\[0.35cm]",
        "{\\large HACETTEPE UNIVERSITY\\\\[0.15cm] FACULTY OF ENGINEERING\\\\[0.18cm]",
        f"{{\\normalsize {tex_escape(cov.get('departments', 'DEPARTMENT OF ENVIRONMENTAL ENGINEERING'))}}}\\par}}",
        "\\vspace{0.75cm}",
        f"{{\\large {tex_escape(cov['course'])}\\par}}",
        "\\vspace{0.25cm}",
        f"{{\\large\\bfseries {tex_escape(cov['report_type'].upper())}\\par}}",
        "\\vspace{0.65cm}",
        f"{{\\LARGE\\bfseries {tex_escape(cov['title'])}\\par}}",
        "\\vspace{0.75cm}",
    ]
    if cov.get("group_members"):
        if cov.get("group_name"):
            tex_lines.append(f"{{\\large {tex_escape(cov['group_name'])}\\par}}")
            tex_lines.append("\\vspace{0.35cm}")
        tex_lines += [
            "{\\normalsize\\begin{tabular}{lll}",
            "\\toprule",
            "\\textbf{Name} & \\textbf{Student ID} & \\textbf{Department} \\\\",
            "\\midrule",
        ]
        prev_dept = None
        for m_name, m_id, m_dept in cov["group_members"]:
            if prev_dept is not None and m_dept != prev_dept:
                tex_lines.append("\\midrule")
            tex_lines.append(f"{tex_escape(m_name)} & {tex_escape(m_id)} & {tex_escape(m_dept)} \\\\")
            prev_dept = m_dept
        tex_lines += [
            "\\bottomrule",
            "\\end{tabular}}",
            "\\vfill",
            f"{{\\normalsize {tex_escape(cov['date'])}\\par}}",
            "\\vspace*{0.3cm}",
        ]
    else:
        tex_lines += [
            "\\vspace{0.4cm}",
            "{\\normalsize\\bfseries Supervisor\\par}",
            "\\vspace{0.15cm}",
            f"{{\\large {tex_escape(cov.get('supervisor', ''))}\\par}}",
            "\\vspace{0.6cm}",
            f"{{\\normalsize Academic Year and Semester: {tex_escape(cov.get('semester', ''))}\\\\[0.15cm] Submission Date: {tex_escape(cov['date'])}\\par}}",
            "\\vfill",
            "\\begin{tabular}{ll}",
            "\\toprule",
            "\\textbf{Student Name} & \\textbf{Student ID} \\\\",
            "\\midrule",
            f"{tex_escape(cov['student'])} & {tex_escape(cov['student_id'])} \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\vspace*{0.8cm}",
        ]
    tex_lines += [
        "\\end{titlepage}",
        "\\newpage",
        "\\pagenumbering{roman}",
        "\\phantomsection",
        "\\addcontentsline{toc}{section}{Abstract}",
        "\\section*{Abstract}",
        tex_escape(spec["abstract"]) + "\n",
    ]
    if spec.get("keywords"):
        tex_lines.append(f"\\vspace{{0.3cm}}\n\\textbf{{Keywords:}} {tex_escape(spec['keywords'])}\n")
    tex_lines += [
        "\\newpage",
        "{\\setlength{\\parskip}{0pt}\\renewcommand{\\baselinestretch}{1.0}\\selectfont",
        "\\tableofcontents",
        "\\newpage",
        "\\listoftables",
        "\\vspace{0.4cm}",
        "\\listoffigures",
        "\\par}",
        "\\newpage",
        "\\phantomsection",
        "\\section*{List of Abbreviations}",
        "\\addcontentsline{toc}{section}{List of Abbreviations}",
        "{\\footnotesize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\renewcommand{\\arraystretch}{1.12}",
        "\\noindent\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.11\\textwidth}>{\\raggedright\\arraybackslash}p{0.36\\textwidth}>{\\raggedright\\arraybackslash}p{0.11\\textwidth}>{\\raggedright\\arraybackslash}p{0.36\\textwidth}@{}}",
        "\\toprule",
        "\\textbf{Abbr.} & \\textbf{Definition} & \\textbf{Abbr.} & \\textbf{Definition} \\\\",
        "\\midrule",
    ]
    for row4 in abbr_4col_rows:
        tex_lines.append(" & ".join([tex_escape(c) for c in row4]) + " \\\\")
    tex_lines += [
        "\\bottomrule",
        "\\end{tabular}\\par}",
        "\\newpage",
        "\\pagenumbering{arabic}",
    ]

    def render_blocks_tex(blocks: list[dict]) -> None:
        for blk in blocks:
            btype = blk["type"]
            if btype == "p":
                tex_lines.append(tex_escape(blk["text"]) + "\n")
            elif btype == "procedure":
                tex_lines.append("\\begin{enumerate}")
                tex_lines.append("\\renewcommand{\\labelenumi}{\\textbf{\\alph{enumi}.}}")
                tex_lines.append("\\setlength{\\itemsep}{3pt}")
                for item in blk["items"]:
                    tex_lines.append(f"  \\item {tex_escape(item)}")
                tex_lines.append("\\end{enumerate}\n")
            elif btype == "equation":
                tex_lines.append("\\begin{equation}")
                tex_lines.append(blk["latex_formula"])
                tex_lines.append("\\end{equation}")
                tex_lines.append(tex_escape(blk["where"]) + "\n")
            elif btype == "table":
                ncols = len(blk["headers"])
                col_spec = blk.get("tex_col_spec")
                if not col_spec:
                    w_frac = round(0.90 / ncols, 3)
                    col_spec = "@{}" + "".join([f">{{\\raggedright\\arraybackslash}}p{{{w_frac}\\textwidth}}" for _ in range(ncols)]) + "@{}"
                is_long = len(blk["rows"]) > 14
                if is_long:
                    tex_lines.append("{\\footnotesize")
                    tex_lines.append("\\setlength{\\tabcolsep}{3.5pt}")
                    tex_lines.append("\\renewcommand{\\arraystretch}{1.12}")
                    tex_lines.append(f"\\begin{{longtable}}{{{col_spec}}}")
                    tex_lines.append(tex_caption(blk["caption"]) + "\\\\")
                    tex_lines.append("\\toprule")
                    header_line = " & ".join([f"\\textbf{{{tex_escape(h)}}}" for h in blk["headers"]]) + " \\\\"
                    tex_lines.append(header_line)
                    tex_lines.append("\\midrule")
                    tex_lines.append("\\endfirsthead")
                    tex_lines.append(f"\\multicolumn{{{ncols}}}{{l}}{{\\small\\textit{{Table \\thetable\\ (continued)}}}}\\\\")
                    tex_lines.append("\\toprule")
                    tex_lines.append(header_line)
                    tex_lines.append("\\midrule")
                    tex_lines.append("\\endhead")
                    tex_lines.append("\\bottomrule")
                    tex_lines.append("\\endlastfoot")
                    for row in blk["rows"]:
                        tex_lines.append(" & ".join([tex_escape(str(c)) for c in row]) + " \\\\")
                    tex_lines.append("\\end{longtable}\\par}\n")
                else:
                    tex_lines.append("\\begin{table}[H]")
                    tex_lines.append("\\centering")
                    tex_lines.append("\\footnotesize")
                    tex_lines.append("\\setlength{\\tabcolsep}{4pt}")
                    tex_lines.append("\\renewcommand{\\arraystretch}{1.16}")
                    tex_lines.append(tex_caption(blk["caption"]))
                    tex_lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
                    tex_lines.append("\\toprule")
                    tex_lines.append(" & ".join([f"\\textbf{{{tex_escape(h)}}}" for h in blk["headers"]]) + " \\\\")
                    tex_lines.append("\\midrule")
                    for row in blk["rows"]:
                        tex_lines.append(" & ".join([tex_escape(str(c)) for c in row]) + " \\\\")
                    tex_lines.append("\\bottomrule")
                    tex_lines.append("\\end{tabular}")
                    tex_lines.append("\\end{table}\n")
            elif btype == "figure":
                pdf_fig = Path(blk["png_path"]).with_suffix(".pdf")
                rel_fig = pdf_fig.relative_to(out_dir)
                fig_width = blk.get("tex_width", "0.90\\textwidth")
                tex_lines.append("\\begin{figure}[H]")
                tex_lines.append("\\centering")
                tex_lines.append(f"\\includegraphics[width={fig_width}]{{{rel_fig.as_posix()}}}")
                tex_lines.append(tex_caption(blk["caption"]))
                tex_lines.append("\\end{figure}\n")

    for sec in spec["sections"]:
        tex_lines.append(f"\\section{{{tex_escape(sec['title'])}}}")
        render_blocks_tex(sec.get("blocks", []))
        for sub in sec.get("subsections", []):
            tex_lines.append(f"\\subsection{{{tex_escape(sub['title'])}}}")
            render_blocks_tex(sub.get("blocks", []))

    tex_lines += [
        "\\newpage",
        "\\phantomsection",
        "\\addcontentsline{toc}{section}{References}",
        "\\begin{thebibliography}{99}",
        "\\setlength{\\itemsep}{4pt}",
    ]
    for k, ref_str in zip(cited_keys, spec["references"]):
        tex_lines.append(f"\\bibitem{{{k}}} {tex_escape(ref_str)}")
    tex_lines += [
        "\\end{thebibliography}",
    ]
    if spec.get("task_distribution"):
        td = spec["task_distribution"]
        ncols_td = len(td["headers"])
        col_spec_td = td.get("tex_col_spec") or "@{}>{\\raggedright\\arraybackslash}p{0.21\\textwidth}>{\\raggedright\\arraybackslash}p{0.17\\textwidth}>{\\raggedright\\arraybackslash}p{0.56\\textwidth}@{}"
        tex_lines += [
            "\\newpage",
            "\\phantomsection",
            "\\section*{Task Distribution}",
            "\\addcontentsline{toc}{section}{Task Distribution}",
            tex_escape(td["intro"]) + "\n",
            "\\begin{table}[H]",
            "\\centering",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\renewcommand{\\arraystretch}{1.16}",
            tex_caption(td["caption"]),
            f"\\begin{{tabular}}{{{col_spec_td}}}",
            "\\toprule",
            " & ".join([f"\\textbf{{{tex_escape(h)}}}" for h in td["headers"]]) + " \\\\",
            "\\midrule",
        ]
        for row in td["rows"]:
            if len(row) == 1 and str(row[0]).startswith("SUBHEADER:"):
                sh = str(row[0]).replace("SUBHEADER:", "").strip()
                tex_lines.append(f"\\multicolumn{{{ncols_td}}}{{@{{}}l}}{{\\textbf{{\\textit{{{tex_escape(sh)}}}}}}} \\\\")
            else:
                tex_lines.append(" & ".join([tex_escape(str(c)) for c in row]) + " \\\\")
        tex_lines += [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
    tex_lines.append("\\end{document}")

    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    compile_pdf(out_dir)
    return docx_path, pdf_path
