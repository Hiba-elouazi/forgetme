"""Build build/report_<lang>.docx from build/report_<lang>.md.

pandoc writes the body; python-docx sets the styles, the page and the footer; a first
LibreOffice render gives the page of every heading, which fills a table of contents made
of PAGEREF fields inside a real TOC field (Word refreshes it on open).

Usage: python3 build_docx.py en|fr
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys
from xml.sax.saxutils import escape

from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm

ROOT = pathlib.Path(__file__).resolve().parent
BUILD = ROOT / "build"
SOFFICE = "/root/.claude/skills/synced/ff5b04bd-747b-406e-935d-a1337ea90e92_e627580d-cd83-4abc-a2dc-17618b0d45af/docx/scripts/office/soffice.py"

NAVY = "14213D"
BLUE = "1F5FAE"
GREY = "4B5563"
RULE = "C9CFD8"

TEXT = {
    "en": {
        "school": "École Nationale des Sciences Appliquées d'Al Hoceima (ENSAH)",
        "program": "Transformation Digitale et Intelligence Artificielle (TDIA), fifth year",
        "course": "Advanced AI Technologies: project report",
        "title": "ForgetMe: when to stop unlearning",
        "subtitle": "A retrain-free stopping rule, audited against retraining oracles",
        "by_label": "By", "by": "Hiba El Ouazi and Nourhane Elhouari",
        "sup_label": "Supervisor", "sup": "M. Bahri",
        "date_label": "Defence", "date": "date to be confirmed",
        "year": "Academic year 2026-2027",
        "toc": "Contents", "appendix": "# Appendix A.", "lang": "en-US",
    },
    "fr": {
        "school": "École Nationale des Sciences Appliquées d'Al Hoceima (ENSAH)",
        "program": "Filière Transformation Digitale et Intelligence Artificielle (TDIA), 5e année",
        "course": "Module Advanced AI Technologies : rapport de projet",
        "title": "ForgetMe : quand arrêter le désapprentissage",
        "subtitle": "Une règle d'arrêt sans réentraînement, auditée contre des oracles "
                    "de réentraînement",
        "by_label": "Réalisé par", "by": "Hiba El Ouazi et Nourhane Elhouari",
        "sup_label": "Encadré par", "sup": "M. Bahri",
        "date_label": "Soutenance", "date": "date à confirmer",
        "year": "Année universitaire 2026-2027",
        "toc": "Table des matières", "appendix": "# Annexe A.", "lang": "fr-FR",
    },
}

W = nsdecls("w")
SETTINGS_ORDER = """writeProtection view zoom removePersonalInformation removeDateAndTime
doNotDisplayPageBoundaries displayBackgroundShape printPostScriptOverText
printFractionalCharacterWidth printFormsData embedTrueTypeFonts embedSystemFonts
saveSubsetFonts saveFormsData mirrorMargins alignBordersAndEdges bordersDoNotSurroundHeader
bordersDoNotSurroundFooter gutterAtTop hideSpellingErrors hideGrammaticalErrors
activeWritingStyle proofState formsDesign attachedTemplate linkStyles stylePaneFormatFilter
stylePaneSortMethod documentType mailMerge revisionView trackRevisions doNotTrackMoves
doNotTrackFormatting documentProtection autoFormatOverride styleLockTheme styleLockQFSet
defaultTabStop autoHyphenation consecutiveHyphenLimit hyphenationZone doNotHyphenateCaps
showEnvelope summaryLength clickAndTypeStyle defaultTableStyle evenAndOddHeaders
bookFoldRevPrinting bookFoldPrinting bookFoldPrintingSheets drawingGridHorizontalSpacing
drawingGridVerticalSpacing displayHorizontalDrawingGridEvery displayVerticalDrawingGridEvery
doNotUseMarginsForDrawingGridOrigin drawingGridHorizontalOrigin drawingGridVerticalOrigin
doNotShadeFormData noPunctuationKerning characterSpacingControl printTwoOnOne
strictFirstAndLastChars noLineBreaksAfter noLineBreaksBefore savePreviewPicture
doNotValidateAgainstSchema saveInvalidXml ignoreMixedContent alwaysShowPlaceholderText
doNotDemarcateInvalidXml saveXmlDataOnly useXSLTWhenSaving saveThroughXslt showXMLTags
alwaysMergeEmptyNamespace updateFields hdrShapeDefaults footnotePr endnotePr compat docVars
rsids mathPr attachedSchema themeFontLang clrSchemeMapping doNotIncludeSubdocsInStats
doNotAutoCompressPictures forceUpgrade captions readModeInkLockDown smartTagType
schemaLibrary shapeDefaults doNotEmbedSmartTags decimalSymbol listSeparator"""


def run(text: str, size: int, *, color: str = NAVY, bold: bool = False,
        italic: bool = False, font: str = "Calibri") -> str:
    props = (f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>'
             + ("<w:b/>" if bold else "") + ("<w:i/>" if italic else "")
             + f'<w:color w:val="{color}"/><w:sz w:val="{size}"/><w:szCs w:val="{size}"/>')
    return f'<w:r><w:rPr>{props}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def para(runs: str, *, before: int = 0, after: int = 80, style: str | None = None) -> str:
    pstyle = f'<w:pStyle w:val="{style}"/>' if style else ""
    return (f'<w:p><w:pPr>{pstyle}<w:spacing w:before="{before}" w:after="{after}"/>'
            f'<w:jc w:val="center"/></w:pPr>{runs}</w:p>')


def cover(t: dict) -> str:
    rule = ('<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="8" w:space="1" '
            f'w:color="{NAVY}"/></w:pBdr><w:spacing w:before="0" w:after="0"/></w:pPr></w:p>')
    parts = [
        para(run(t["school"], 26, bold=True), after=60),
        para(run(t["program"], 22, color=GREY), after=60),
        para(run(t["course"], 22, color=GREY), after=240),
        rule,
        para(run(t["title"], 52, bold=True), before=2600, after=240),
        para(run(t["subtitle"], 30, color=BLUE), after=2000),
        para(run(t["by_label"], 20, color=GREY), after=40),
        para(run(t["by"], 28, bold=True), after=480),
        para(run(t["sup_label"], 20, color=GREY), after=40),
        para(run(t["sup"], 24), after=480),
        para(run(t["date_label"], 20, color=GREY), after=40),
        para(run(t["date"], 24), after=1400),
        rule,
        para(run(t["year"], 22, color=GREY), before=120),
        f'<w:p><w:pPr><w:pStyle w:val="TOCHeading"/></w:pPr>{run(t["toc"], 36, bold=True)}</w:p>',
        '<w:p><w:r><w:t>TOC-PLACEHOLDER</w:t></w:r></w:p>',
    ]
    return "```{=openxml}\n" + "\n".join(parts) + "\n```\n"


def split_cells(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def table_widths(md: str) -> str:
    """Set each pipe table's separator dashes in proportion to its columns' content."""
    lines = md.split("\n")
    i = 0
    while i < len(lines):
        if (lines[i].startswith("|") and i + 1 < len(lines)
                and re.match(r"^\|(\s*:?-+:?\s*\|)+\s*$", lines[i + 1])):
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            rows = [split_cells(lines[k]) for k in [i, *range(i + 2, j)]]
            ncol = len(rows[0])
            longest = [max(len(r[c]) if c < len(r) else 0 for r in rows) for c in range(ncol)]
            weights = [min(max(n, 10), 45) for n in longest]
            lines[i + 1] = "|" + "|".join(" " + "-" * w + " " for w in weights) + "|"
            i = j
        else:
            i += 1
    return "\n".join(lines)


def no_false_lists(md: str) -> str:
    """Join wrapped lines that pandoc would read as a new list item ("(2026) ...", "0013) ...")
    and escape item labels such as "- (a) ..." that would open a nested ordered list."""
    out: list[str] = []
    false_start = re.compile(r"^\s*(\(\d+\)|0\d*[.)]|\d{2,}[.)])(\s|$)")
    for line in md.split("\n"):
        if (out and out[-1].strip() and not out[-1].startswith("|")
                and false_start.match(line)):
            out[-1] = out[-1].rstrip() + " " + line.strip()
            continue
        out.append(re.sub(r"^(\s*- )\(([a-z])\) ", r"\1\\(\2) ", line))
    return "\n".join(out)


def prepare(lang: str) -> pathlib.Path:
    t = TEXT[lang]
    md = (BUILD / f"report_{lang}.md").read_text(encoding="utf-8")
    md = re.sub(r"\A---\n.*?\n---\n", "", md, flags=re.S)
    refs = (ROOT / f"references_{lang}.md").read_text(encoding="utf-8")
    if lang == "fr":
        from fixes_fr import typography
        refs = typography(refs)
    assert md.count(t["appendix"]) == 1
    md = md.replace(t["appendix"], refs.strip() + "\n\n" + t["appendix"])
    md = md.replace("D \\ F", "D \\\\ F")  # a backslash-space is a no-break space in pandoc
    md = no_false_lists(md)
    md = table_widths(md)
    md = f"---\nlang: {t['lang']}\n---\n\n" + cover(t) + "\n" + md
    out = BUILD / f"docx_{lang}.md"
    out.write_text(md, encoding="utf-8")
    return out


def set_rpr(style, *, font=None, size=None, color=None, bold=None, italic=None):
    rpr = style.element.get_or_add_rPr()
    for tag in ("w:rFonts", "w:b", "w:bCs", "w:i", "w:color", "w:sz", "w:szCs"):
        changed = {"w:rFonts": font, "w:b": bold, "w:bCs": bold, "w:i": italic,
                   "w:color": color, "w:sz": size, "w:szCs": size}[tag]
        if changed is not None:
            for el in rpr.findall(qn(tag)):
                rpr.remove(el)
    xml = ""
    if font:
        xml += f'<w:rFonts {W} w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}" w:eastAsia="{font}"/>'
    if bold is not None:
        xml += f'<w:b {W} w:val="{int(bold)}"/><w:bCs {W} w:val="{int(bold)}"/>'
    if italic is not None:
        xml += f'<w:i {W} w:val="{int(italic)}"/>'
    if color:
        xml += f'<w:color {W} w:val="{color}"/>'
    if size:
        xml += f'<w:sz {W} w:val="{size}"/><w:szCs {W} w:val="{size}"/>'
    for el in parse_xml(f"<w:rPr {W}>{xml}</w:rPr>"):
        rpr.append(el)
    # keep the schema order Word expects
    order = ["rFonts", "b", "bCs", "i", "iCs", "color", "sz", "szCs", "lang"]
    kids = sorted(list(rpr), key=lambda e: order.index(e.tag.split("}")[1])
                  if e.tag.split("}")[1] in order else 99)
    for k in kids:
        rpr.remove(k)
        rpr.append(k)


def set_ppr(style, xml: str, drop: tuple[str, ...] = ()):
    ppr = style.element.get_or_add_pPr()
    for tag in drop:
        for el in ppr.findall(qn(tag)):
            ppr.remove(el)
    for el in parse_xml(f"<w:pPr {W}>{xml}</w:pPr>"):
        ppr.append(el)
    order = ["pStyle", "keepNext", "keepLines", "pageBreakBefore", "pBdr", "shd", "tabs",
             "spacing", "ind", "jc", "outlineLvl"]
    kids = sorted(list(ppr), key=lambda e: order.index(e.tag.split("}")[1])
                  if e.tag.split("}")[1] in order else 99)
    for k in kids:
        ppr.remove(k)
        ppr.append(k)


def style_document(doc: Document) -> None:
    st = {k.style_id: k for k in doc.styles}
    st = {**st, **{n: st[n.replace(' ', '')] for n in ('Body Text', 'Heading 1', 'Heading 2', 'Heading 3', 'TOC Heading', 'Captioned Figure', 'Verbatim Char')}}
    defaults = doc.styles.element.find(qn("w:docDefaults"))
    rpr = defaults.find(qn("w:rPrDefault")).find(qn("w:rPr"))
    for tag in ("w:rFonts", "w:sz", "w:szCs"):
        for el in rpr.findall(qn(tag)):
            rpr.remove(el)
    for el in reversed(list(parse_xml(
            f'<w:rPr {W}><w:rFonts w:ascii="Cambria" w:hAnsi="Cambria" w:cs="Cambria" '
            f'w:eastAsia="Cambria"/><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr>'))):
        rpr.insert(0, el)

    set_ppr(st["Body Text"], '<w:spacing w:before="0" w:after="120" w:line="276" '
            'w:lineRule="auto"/><w:jc w:val="both"/>', drop=("w:spacing", "w:jc"))
    set_ppr(st["Compact"], '<w:spacing w:before="20" w:after="40" w:line="264" '
            'w:lineRule="auto"/><w:jc w:val="left"/>', drop=("w:spacing", "w:jc"))
    for name, size, before, after, color in (("Heading 1", 36, 0, 280, NAVY),
                                             ("Heading 2", 28, 320, 120, NAVY),
                                             ("Heading 3", 24, 220, 80, BLUE)):
        s = st[name]
        extra = "<w:pageBreakBefore/>" if name == "Heading 1" else ""
        set_ppr(s, f'{extra}<w:spacing w:before="{before}" w:after="{after}"/>',
                drop=("w:spacing", "w:pageBreakBefore"))
        set_rpr(s, font="Calibri", size=size, color=color, bold=True)
        s.element.get_or_add_rPr()
        for el in s.element.rPr.findall(qn("w:rFonts")):
            for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
                el.attrib.pop(qn(f"w:{a}"), None)
    set_rpr(st["TOC Heading"], font="Calibri", size=36, color=NAVY, bold=True)
    set_ppr(st["TOC Heading"], '<w:spacing w:before="0" w:after="280"/>', drop=("w:spacing",))
    set_rpr(st["Title"], font="Calibri", color=NAVY)
    set_rpr(st["Caption"], size=18, color=GREY, italic=True)
    set_ppr(st["Caption"], '<w:spacing w:before="60" w:after="240"/><w:jc w:val="both"/>',
            drop=("w:spacing", "w:jc"))
    set_ppr(st["Captioned Figure"], '<w:jc w:val="center"/>', drop=("w:jc",))
    set_rpr(st["Verbatim Char"], font="Consolas", size=18, color="374151")
    set_rpr(st["Hyperlink"], color=BLUE)

    table = st["Table"].element
    tblpr = table.find(qn("w:tblPr"))
    for el in parse_xml(
            f'<w:tblPr {W}><w:tblBorders>'
            f'<w:top w:val="single" w:sz="8" w:space="0" w:color="{NAVY}"/>'
            f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY}"/>'
            f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{RULE}"/>'
            f'</w:tblBorders></w:tblPr>'):
        tblpr.insert(1, el)
    cellmar = tblpr.find(qn("w:tblCellMar"))
    for side in ("top", "bottom"):
        cellmar.find(qn(f"w:{side}")).set(qn("w:w"), "40")
    for el in parse_xml(f'<w:style {W}><w:rPr><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr>'
                        f'</w:style>'):
        table.insert(list(table).index(tblpr), el)
    first = table.find(qn("w:tblStylePr"))
    first.insert(0, parse_xml(f'<w:rPr {W}><w:b/><w:bCs/><w:color w:val="{NAVY}"/></w:rPr>'))
    tcpr = first.find(qn("w:tcPr"))
    tcpr.append(parse_xml(f'<w:shd {W} w:val="clear" w:color="auto" w:fill="EEF1F6"/>'))
    for b in tcpr.find(qn("w:tcBorders")):
        b.set(qn("w:sz"), "8")
        b.set(qn("w:color"), NAVY)


def page_setup(doc: Document) -> None:
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.3)
    sec.top_margin, sec.bottom_margin = Cm(2.2), Cm(2.2)
    sec.different_first_page_header_footer = True
    p = sec.footer.paragraphs[0]
    p.alignment = 1
    for xml in ('<w:r {W}><w:fldChar w:fldCharType="begin"/></w:r>',
                '<w:r {W}><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>',
                '<w:r {W}><w:fldChar w:fldCharType="separate"/></w:r>',
                '<w:r {W}><w:t>1</w:t></w:r>',
                '<w:r {W}><w:fldChar w:fldCharType="end"/></w:r>'):
        r = parse_xml(xml.format(W=W))
        r.insert(0, parse_xml(f'<w:rPr {W}><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/>'
                              f'<w:color w:val="{GREY}"/><w:sz w:val="18"/></w:rPr>'))
        p._p.append(r)
    settings = doc.settings.element
    settings.append(parse_xml(f'<w:updateFields {W} w:val="true"/>'))
    order = SETTINGS_ORDER.split()
    kids = sorted(list(settings), key=lambda e: order.index(e.tag.split("}")[1])
                  if e.tag.split("}")[1] in order else len(order))
    for k in kids:  # pandoc's settings are out of schema order; Word wants it
        settings.remove(k)
        settings.append(k)


def headings(doc: Document) -> list[tuple[int, str, str]]:
    found = []
    for p in doc.paragraphs:
        sid = p.style.style_id if p.style is not None else ""
        if sid in ("Heading1", "Heading2"):
            marks = p._p.findall(qn("w:bookmarkStart"))
            prev = p._p.getprevious()
            while prev is not None and prev.tag == qn("w:bookmarkStart"):
                marks.append(prev)  # pandoc puts a section's bookmark before its heading
                prev = prev.getprevious()
            if marks:
                found.append((1 if sid == "Heading1" else 2, p.text.strip(),
                              marks[0].get(qn("w:name"))))
    return found


def toc_xml(entries: list[tuple[int, str, str]], pages: dict[str, int]) -> str:
    out = [f'<w:sdt {W}><w:sdtPr><w:docPartObj><w:docPartGallery w:val="Table of Contents"/>'
           '<w:docPartUnique/></w:docPartObj></w:sdtPr><w:sdtContent>']
    for i, (level, text, mark) in enumerate(entries):
        ind = 0 if level == 1 else 360
        bold = "<w:b/>" if level == 1 else ""
        before = 120 if level == 1 else 0
        begin = ('<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText '
                 'xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u </w:instrText></w:r>'
                 '<w:r><w:fldChar w:fldCharType="separate"/></w:r>') if i == 0 else ""
        end = '<w:r><w:fldChar w:fldCharType="end"/></w:r>' if i == len(entries) - 1 else ""
        rpr = f'<w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/>{bold}<w:sz w:val="21"/></w:rPr>'
        out.append(
            f'<w:p><w:pPr><w:pStyle w:val="TOC{level}"/><w:tabs><w:tab w:val="right" '
            f'w:leader="dot" w:pos="9060"/></w:tabs><w:spacing w:before="{before}" w:after="40"/>'
            f'<w:ind w:left="{ind}"/></w:pPr>{begin}'
            f'<w:hyperlink w:anchor="{mark}" w:history="1">'
            f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'
            f'<w:r>{rpr}<w:tab/></w:r>'
            f'<w:r>{rpr}<w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r>{rpr}<w:instrText xml:space="preserve"> PAGEREF {mark} \\h </w:instrText></w:r>'
            f'<w:r>{rpr}<w:fldChar w:fldCharType="separate"/></w:r>'
            f'<w:r>{rpr}<w:t>{pages.get(mark, 0)}</w:t></w:r>'
            f'<w:r>{rpr}<w:fldChar w:fldCharType="end"/></w:r>'
            f'</w:hyperlink>{end}</w:p>')
    out.append("</w:sdtContent></w:sdt>")
    return "".join(out)


def write_with_toc(base: pathlib.Path, out: pathlib.Path, pages: dict[str, int]) -> list:
    doc = Document(str(base))
    entries = headings(doc)
    for p in doc.paragraphs:
        if p.text == "TOC-PLACEHOLDER":
            p._p.addprevious(parse_xml(toc_xml(entries, pages)))
            p._p.getparent().remove(p._p)
            break
    else:
        raise SystemExit("no TOC placeholder")
    doc.save(str(out))
    return entries


def render(docx: pathlib.Path) -> list[str]:
    subprocess.run([sys.executable, SOFFICE, "--headless", "--convert-to", "pdf", "--outdir",
                    str(docx.parent), str(docx)], check=True, capture_output=True)
    pdf = docx.with_suffix(".pdf")
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], check=True,
                          capture_output=True, text=True).stdout
    return text.split("\f")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def is_heading_line(line: str, text: str) -> bool:
    full = norm(text)
    return line == full or (len(full) > 50 and line.startswith(full[:50]))


def find_pages(entries, page_texts, start: int) -> dict[str, int]:
    pages, cur = {}, start
    for level, text, mark in entries:
        for k in range(cur, len(page_texts)):
            if any(is_heading_line(norm(x), text) for x in page_texts[k].split("\n")):
                pages[mark] = k + 1
                cur = k
                break
        else:
            print("not found:", text)
    return pages


def main(lang: str) -> None:
    md = prepare(lang)
    base = BUILD / f"base_{lang}.docx"
    subprocess.run(["pandoc", str(md), "-f", "markdown+lists_without_preceding_blankline", "-t", "docx", "-o", str(base),
                    f"--resource-path={BUILD}"], check=True)
    doc = Document(str(base))
    style_document(doc)
    page_setup(doc)
    for table in doc.tables:  # repeat the header row on a new page; never split a row
        for i, row in enumerate(table.rows):
            trpr = row._tr.get_or_add_trPr()
            trpr.append(parse_xml(f"<w:cantSplit {W}/>"))
            if i == 0:
                trpr.append(parse_xml(f"<w:tblHeader {W}/>"))
    doc.save(str(base))

    draft = BUILD / f"draft_{lang}.docx"
    entries = write_with_toc(base, draft, {})
    page_texts = render(draft)
    pages = find_pages(entries, page_texts, 1)
    final = BUILD / f"report_{lang}.docx"
    write_with_toc(base, final, pages)
    texts = render(final)
    print(f"{final.name}: {len(texts) - 1} pages, {len(entries)} contents entries, "
          f"{len(pages)} with a page")


if __name__ == "__main__":
    main(sys.argv[1])
