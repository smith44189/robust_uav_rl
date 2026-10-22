"""군 특화 AI 교육 개인 연구보고서(.docx)를 만든다.

사용법:
    python make_figures.py                  # 그림·수식 이미지 생성
    python build_report.py [toc_pages.json] # 보고서 생성 (목차 쪽번호는 JSON에서 읽음)

본문 내용은 report_content.py 에 있다. 수치는 기존 결과 문서에서 옮긴 값이며,
새로운 실험을 수행하지 않는다.
"""

import json
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import (WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX,
                            WD_TAB_ALIGNMENT, WD_TAB_LEADER)
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.packuri import PackURI
from docx.opc.part import Part
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "개인연구보고서_서민석.docx"

KFONT = "맑은 고딕"
MONO = "Consolas"
PAGE_W, PAGE_H = 21.0, 29.7
MARGIN_LR, MARGIN_TOP, MARGIN_BOTTOM = 2.2, 2.0, 1.8
CONTENT_W = PAGE_W - 2 * MARGIN_LR          # 16.6 cm
TABLE_W = 16.0

ALIGN = {
    "left": WD_ALIGN_PARAGRAPH.LEFT,
    "center": WD_ALIGN_PARAGRAPH.CENTER,
    "right": WD_ALIGN_PARAGRAPH.RIGHT,
    "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
}

from report_content import (ADVISOR, AUTHOR, BLOCKS, COURSE, DATE,  # noqa: E402
                            REFS, TITLE_EN_LINES, TITLE_LINES)


# --------------------------------------------------------------------------- #
# 저수준 도우미
# --------------------------------------------------------------------------- #
def insert_ordered(parent, child, successors):
    """스키마 순서를 지키도록 successors 중 처음 나오는 요소 앞에 넣는다."""
    for tag in successors:
        found = parent.find(qn(tag))
        if found is not None:
            found.addprevious(child)
            return child
    parent.append(child)
    return child


def clear_theme_fonts(rfonts):
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(attr)) is not None:
            del rfonts.attrib[qn(attr)]


def set_style(style, size, bold=False, color=RGBColor(0, 0, 0)):
    style.font.name = KFONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = False
    style.font.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    clear_theme_fonts(rfonts)
    rfonts.set(qn("w:eastAsia"), KFONT)
    rfonts.set(qn("w:cs"), KFONT)
    col = rpr.find(qn("w:color"))
    if col is not None:
        for attr in ("w:themeColor", "w:themeShade", "w:themeTint"):
            if col.get(qn(attr)) is not None:
                del col.attrib[qn(attr)]


def run(p, text, size=12, bold=False, sub=False, sup=False, mark=False,
        mono=False, color=None):
    r = p.add_run(text)
    f = r.font
    f.size = Pt(size)
    f.bold = bold
    f.name = MONO if mono else KFONT
    r._element.rPr.rFonts.set(qn("w:eastAsia"), KFONT)
    if sub:
        f.subscript = True
    if sup:
        f.superscript = True
    if mark:
        f.highlight_color = WD_COLOR_INDEX.YELLOW
    if color is not None:
        f.color.rgb = color
    return r


FN_ORDER = []          # 각주 키를 처음 인용된 순서대로 담는다 (= 참고문헌 번호)
PENDING_BREAK = [False]
TOKEN = re.compile(r"(\*\*.+?\*\*|\{\{fn:[a-z_0-9]+\}\}|\[\[.+?\]\]|_\{[^}]*\}|\^\{[^}]*\})")


def rich(p, text, size=12, bold=False):
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**"):
            run(p, part[2:-2], size, bold=True)
        elif part.startswith("{{fn:"):
            key = part[5:-2]
            if key not in REFS:
                raise KeyError(f"참고문헌 키 없음: {key}")
            if key in FN_ORDER:
                raise ValueError(f"각주는 첫 인용에만 단다: {key}")
            FN_ORDER.append(key)
            n = len(FN_ORDER)
            r = run(p, "", size, sup=True)
            ref = OxmlElement("w:footnoteReference")
            ref.set(qn("w:id"), str(n))
            r._element.append(ref)
            run(p, ")", size, sup=True)
        elif part.startswith("[["):
            run(p, "[" + part[2:-2] + "]", size, bold=bold, mark=True)
        elif part.startswith("_{"):
            run(p, part[2:-1], size, bold=bold, sub=True)
        elif part.startswith("^{"):
            run(p, part[2:-1], size, bold=bold, sup=True)
        else:
            run(p, part, size, bold=bold)


def para(doc, text="", size=12, bold=False, align="justify", first=None,
         left=None, hanging=None, before=0, after=4, line=20, keep=False,
         style=None, page_break=False):
    p = doc.add_paragraph(style=style)
    pf = p.paragraph_format
    pf.alignment = ALIGN[align]
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    # 4 미만은 배수(그림 문단), 그 이상은 고정 줄 간격(pt) — 한글에서도 같은 간격
    pf.line_spacing = line if line < 4 else Pt(line)
    if left is not None:
        pf.left_indent = left
    if first is not None:
        pf.first_line_indent = first
    if hanging is not None:
        pf.first_line_indent = -hanging
    pf.keep_with_next = keep
    if page_break or PENDING_BREAK[0]:
        pf.page_break_before = True
        PENDING_BREAK[0] = False
    if text:
        rich(p, text, size, bold)
    return p


def shade(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    insert_ordered(tcpr, shd, ["w:noWrap", "w:tcMar", "w:textDirection",
                               "w:tcFitText", "w:vAlign", "w:hideMark"])


TBLPR_ORDER_AFTER_BORDERS = ["w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook",
                             "w:tblCaption", "w:tblDescription"]


def table_frame(table, widths_cm, borders):
    """표 폭·열 폭을 고정하고 테두리를 지정한다."""
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tblpr = table._tbl.tblPr
    total = int(sum(widths_cm) / 2.54 * 1440)
    tblw = tblpr.find(qn("w:tblW"))
    if tblw is None:
        tblw = OxmlElement("w:tblW")
        insert_ordered(tblpr, tblw, ["w:jc", "w:tblCellSpacing", "w:tblInd",
                                     "w:tblBorders"] + TBLPR_ORDER_AFTER_BORDERS)
    tblw.set(qn("w:type"), "dxa")
    tblw.set(qn("w:w"), str(total))
    old = tblpr.find(qn("w:tblBorders"))
    if old is not None:
        tblpr.remove(old)
    tb = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        val, sz, color = borders.get(edge, ("nil", 0, "auto"))
        el.set(qn("w:val"), val)
        if val != "nil":
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        tb.append(el)
    insert_ordered(tblpr, tb, TBLPR_ORDER_AFTER_BORDERS)
    for i, w in enumerate(widths_cm):
        table.columns[i].width = Cm(w)
        for cell in table.columns[i].cells:
            cell.width = Cm(w)


def cell_text(cell, text, size, bold=False, align="center", line=15):
    p = cell.paragraphs[0]
    pf = p.paragraph_format
    pf.alignment = ALIGN[align]
    pf.space_before = Pt(2)
    pf.space_after = Pt(2)
    pf.line_spacing = Pt(line)
    for k, piece in enumerate(text.split("\n")):
        if k:
            p.add_run().add_break()
        rich(p, piece, size, bold)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def no_split(row, header=False):
    trpr = row._tr.get_or_add_trPr()
    cant = OxmlElement("w:cantSplit")
    trpr.append(cant)
    if header:
        th = OxmlElement("w:tblHeader")
        trpr.append(th)


# --------------------------------------------------------------------------- #
# 블록 렌더러
# --------------------------------------------------------------------------- #
def add_caption(doc, text, keep):
    return para(doc, text, size=11, align="center", before=6, after=4, line=16,
                keep=keep)


def add_notes(doc, notes, align, last_after=10):
    for k, note in enumerate(notes):
        para(doc, note, size=10, align=align, before=0,
             after=last_after if k == len(notes) - 1 else 0, line=14)


def add_table(doc, caption, header, rows, widths, aligns, notes, bold_rows):
    add_caption(doc, caption, keep=True)
    t = doc.add_table(rows=len(rows) + 1, cols=len(header))
    table_frame(t, widths, {
        "top": ("single", 12, "000000"), "bottom": ("single", 12, "000000"),
        "insideH": ("single", 4, "8C8C8C"), "insideV": ("single", 4, "8C8C8C"),
    })
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]
        cell_text(c, h, 10.5, bold=True, align="center")
        shade(c, "E7E6E6")
    no_split(t.rows[0], header=True)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            c = t.rows[i].cells[j]
            cell_text(c, val, 10.5, bold=(i - 1) in bold_rows, align=aligns[j])
            if (i - 1) in bold_rows:
                shade(c, "EAF1FB")
        no_split(t.rows[i])
    # Keep these short comparison tables together in the HWP import as well.
    for i, row in enumerate(t.rows):
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.keep_with_next = i < len(t.rows) - 1
                p.paragraph_format.keep_together = True
    para(doc, "", size=4, before=0, after=2 if notes else 8, line=6)
    add_notes(doc, notes, align="left")


def add_figure(doc, image, width_cm, caption, notes):
    p = para(doc, "", align="center", before=6, after=0, line=1.0, keep=True)
    p.add_run().add_picture(str(FIG / image), width=Cm(width_cm))
    cap = add_caption(doc, caption, keep=bool(notes))
    if not notes:
        cap.paragraph_format.space_after = Pt(10)
    add_notes(doc, notes, align="center" if len(notes) == 1 else "left")


def add_equation(doc, image, number):
    p = para(doc, "", align="left", before=4, after=6, line=1.0)
    ts = p.paragraph_format.tab_stops
    ts.add_tab_stop(Cm(CONTENT_W / 2), WD_TAB_ALIGNMENT.CENTER)
    ts.add_tab_stop(Cm(CONTENT_W), WD_TAB_ALIGNMENT.RIGHT)
    run(p, "\t")
    from PIL import Image
    with Image.open(FIG / image) as im:
        w_px = im.size[0]
    p.add_run().add_picture(str(FIG / image), width=Cm(w_px / 300 * 2.54))
    run(p, "\t" + number, 12)




def add_code(doc, code):
    t = doc.add_table(rows=1, cols=1)
    table_frame(t, [CONTENT_W - 0.2], {
        "top": ("single", 4, "A6A6A6"), "bottom": ("single", 4, "A6A6A6"),
        "left": ("single", 4, "A6A6A6"), "right": ("single", 4, "A6A6A6"),
    })
    cell = t.rows[0].cells[0]
    shade(cell, "F6F6F4")
    lines = code.split("\n")
    for k, line in enumerate(lines):
        p = cell.paragraphs[0] if k == 0 else cell.add_paragraph()
        pf = p.paragraph_format
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.space_before = Pt(3 if k == 0 else 0)
        pf.space_after = Pt(3 if k == len(lines) - 1 else 0)
        pf.line_spacing = Pt(11.5)
        run(p, line if line else " ", 8.5, mono=True)
    para(doc, "", size=4, before=0, after=2, line=6)


# --------------------------------------------------------------------------- #
# 표지 · 목차 · 꼬리말
# --------------------------------------------------------------------------- #
def cover(doc):
    para(doc, COURSE, size=12, bold=True, align="left", before=0, after=0, line=18)
    para(doc, "개인 연구보고서", size=13, bold=True, align="left", left=Cm(1.6),
         before=120, after=0, line=20)
    for k, line in enumerate(TITLE_LINES):
        para(doc, line, size=21, bold=True, align="center",
             before=40 if k == 0 else 0, after=0, line=32)
    for k, line in enumerate(TITLE_EN_LINES):
        para(doc, line, size=13.5, bold=True, align="center",
             before=36 if k == 0 else 0, after=0, line=21)
    para(doc, ADVISOR, size=14, bold=True, align="center", before=130, after=0,
         line=22)
    para(doc, AUTHOR, size=14, bold=True, align="center", before=64, after=0,
         line=22)
    para(doc, DATE, size=14, bold=True, align="center", before=24, after=0,
         line=22)


def toc_entries():
    out = []
    for b in BLOCKS:
        if b[0] in ("h1", "h1x"):
            out.append((1, b[1]))
        elif b[0] == "h2":
            out.append((2, b[1]))
    return out


def toc(doc, pages):
    para(doc, "목     차", size=16, bold=True, align="center", before=0, after=18,
         line=26)
    entries = toc_entries()
    for k, (level, text) in enumerate(entries):
        gap = 10 if level == 1 and k > 0 else 0
        p = para(doc, "", align="left", before=gap, after=2,
                 line=22 if level == 1 else 20,
                 left=Cm(0.0 if level == 1 else 0.5))
        p.paragraph_format.tab_stops.add_tab_stop(
            Cm(CONTENT_W), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        size = 12 if level == 1 else 11.5
        run(p, text, size, bold=(level == 1))
        page = pages.get(text, "")
        run(p, "\t" + str(page), size)


def page_number_footer(section):
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run(p, "- ", 10)
    r = run(p, "", 10)
    fc = OxmlElement("w:fldChar")
    fc.set(qn("w:fldCharType"), "begin")
    r._element.append(fc)
    r = run(p, "", 10)
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = " PAGE "
    r._element.append(it)
    r = run(p, "", 10)
    fc = OxmlElement("w:fldChar")
    fc.set(qn("w:fldCharType"), "separate")
    r._element.append(fc)
    run(p, "1", 10)
    r = run(p, "", 10)
    fc = OxmlElement("w:fldChar")
    fc.set(qn("w:fldCharType"), "end")
    r._element.append(fc)
    run(p, " -", 10)
    # 본문 첫 쪽을 1쪽으로
    sectpr = section._sectPr
    pg = OxmlElement("w:pgNumType")
    pg.set(qn("w:start"), "1")
    insert_ordered(sectpr, pg, ["w:cols", "w:formProt", "w:vAlign", "w:noEndnote",
                                "w:titlePg", "w:textDirection", "w:bidi",
                                "w:rtlGutter", "w:docGrid", "w:printerSettings"])


# --------------------------------------------------------------------------- #
# 각주 파트
# --------------------------------------------------------------------------- #
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def add_footnotes_part(doc):
    font = (f'<w:rFonts w:ascii="{KFONT}" w:hAnsi="{KFONT}" w:eastAsia="{KFONT}" '
            f'w:cs="{KFONT}"/>')
    rpr = f"<w:rPr>{font}<w:sz w:val=\"20\"/><w:szCs w:val=\"20\"/></w:rPr>"
    ppr = ('<w:pPr><w:spacing w:before="0" w:after="20" w:line="260" '
           'w:lineRule="auto"/><w:ind w:left="340" w:hanging="340"/>'
           '<w:jc w:val="both"/></w:pPr>')
    sep = ('<w:p><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/>'
           '</w:pPr><w:r><w:{0}/></w:r></w:p>')
    parts = [
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:footnotes xmlns:w="{W_NS}">',
        f'<w:footnote w:type="separator" w:id="-1">{sep.format("separator")}'
        f'</w:footnote>',
        f'<w:footnote w:type="continuationSeparator" w:id="0">'
        f'{sep.format("continuationSeparator")}</w:footnote>',
    ]
    for n, key in enumerate(FN_ORDER, start=1):
        parts.append(
            f'<w:footnote w:id="{n}"><w:p>{ppr}'
            f'<w:r>{rpr}<w:footnoteRef/></w:r>'
            f'<w:r>{rpr}<w:t xml:space="preserve">) {escape(REFS[key][0])}</w:t></w:r>'
            f'</w:p></w:footnote>')
    parts.append("</w:footnotes>")
    blob = "".join(parts).encode("utf-8")
    part = Part(PackURI("/word/footnotes.xml"),
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.footnotes+xml",
                blob, doc.part.package)
    doc.part.relate_to(part, RT.FOOTNOTES)

    settings = doc.settings.element
    zoom = settings.find(qn("w:zoom"))
    if zoom is not None and zoom.get(qn("w:percent")) is None:
        zoom.set(qn("w:percent"), "100")
    fpr = OxmlElement("w:footnotePr")
    for i in ("-1", "0"):
        f = OxmlElement("w:footnote")
        f.set(qn("w:id"), i)
        fpr.append(f)
    insert_ordered(settings, fpr, [
        "w:endnotePr", "w:compat", "w:docVars", "w:rsids", "m:mathPr",
        "w:attachedSchema", "w:themeFontLang", "w:clrSchemeMapping",
        "w:doNotIncludeSubdocsInStats", "w:doNotAutoCompressPictures",
        "w:forceUpgrade", "w:captions", "w:readModeInkLockDown", "w:smartTagType",
        "w:schemaLibrary", "w:shapeDefaults", "w:doNotEmbedSmartTags",
        "w:decimalSymbol", "w:listSeparator"])


# --------------------------------------------------------------------------- #
# 문서 조립
# --------------------------------------------------------------------------- #
def setup(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(PAGE_W), Cm(PAGE_H)
    sec.left_margin = sec.right_margin = Cm(MARGIN_LR)
    sec.top_margin, sec.bottom_margin = Cm(MARGIN_TOP), Cm(MARGIN_BOTTOM)
    sec.header_distance, sec.footer_distance = Cm(1.0), Cm(1.0)

    styles = doc.styles
    rpr_default = (styles.element.find(qn("w:docDefaults"))
                   .find(qn("w:rPrDefault")).find(qn("w:rPr")))
    rfonts = rpr_default.find(qn("w:rFonts"))
    clear_theme_fonts(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), KFONT)
    lang = rpr_default.find(qn("w:lang"))
    if lang is not None:
        lang.set(qn("w:eastAsia"), "ko-KR")

    set_style(styles["Normal"], 12)
    for name, size in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)):
        st = styles[name]
        set_style(st, size, bold=True)
        pf = st.paragraph_format
        pf.keep_with_next = True
        pf.line_spacing = 1.3
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)

    cp = doc.core_properties
    cp.title = " ".join(TITLE_LINES)
    cp.author = "서민석"
    cp.last_modified_by = "서민석"
    cp.subject = COURSE
    cp.comments = ""


def build(pages):
    FN_ORDER.clear()
    PENDING_BREAK[0] = False
    doc = Document()
    setup(doc)

    cover(doc)
    doc.add_section(WD_SECTION.NEW_PAGE)
    toc(doc, pages)
    body = doc.add_section(WD_SECTION.NEW_PAGE)
    page_number_footer(body)

    for b in BLOCKS:
        kind = b[0]
        if kind == "h1":
            para(doc, b[1], size=16, bold=True, align="center", before=0,
                 after=16, line=26, keep=True, style="Heading 1",
                 page_break=b[2])
        elif kind == "h1x":
            para(doc, b[1], size=12, bold=True, align="left", before=0,
                 after=10, line=20, keep=True, style="Heading 1",
                 page_break=True)
        elif kind == "h2":
            para(doc, b[1], size=14, bold=True, align="left", before=14,
                 after=6, line=22, keep=True, style="Heading 2")
        elif kind == "h3":
            para(doc, b[1], size=12, bold=True, align="left", before=8,
                 after=3, line=20, keep=True, style="Heading 3")
        elif kind in ("p", "p_keep"):
            para(doc, b[1], first=Pt(12), keep=kind == "p_keep")
        elif kind == "item":
            p = para(doc, "", left=Cm(1.25), hanging=Cm(0.75), after=2)
            rich(p, f"{b[1]}\t{b[2]}")
            p.paragraph_format.tab_stops.add_tab_stop(Cm(1.25))
        elif kind == "eq":
            add_equation(doc, b[1], b[2])
        elif kind == "fig":
            add_figure(doc, b[1], b[2], b[3], b[4])
        elif kind == "table":
            add_table(doc, *b[1:])
        elif kind == "codehead":
            para(doc, b[1], size=11, bold=True, align="left", before=10, after=4,
                 line=17, keep=False)
        elif kind == "code":
            add_code(doc, b[1])
        elif kind == "pagebreak":
            PENDING_BREAK[0] = True
        elif kind == "refs":
            unused = [k for k in REFS if k not in FN_ORDER]
            if unused:
                raise ValueError(f"본문에서 인용하지 않은 참고문헌: {unused}")
            for n, key in enumerate(FN_ORDER, start=1):
                para(doc, f"{n}. {REFS[key][1]}", size=11, align="left",
                     left=Cm(0.6), hanging=Cm(0.6), after=6, line=17)
        else:
            raise ValueError(kind)

    add_footnotes_part(doc)
    doc.save(OUT)
    return OUT


if __name__ == "__main__":
    pages = {}
    if len(sys.argv) > 1 and Path(sys.argv[1]).exists():
        pages = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = build(pages)
    print(out)
