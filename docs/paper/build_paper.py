"""Build the paper as a two-column Word document (same layout as the team's KSL paper).

    python docs/paper/make_figures.py     # figures first (also draws the print versions of the diagrams)
    python docs/paper/build_paper.py      # -> docs/paper/khmer_ocr_paper.docx

Then export the PDF from Word. Results come from each run's test_results.json (scripts/evaluate.py),
metrics.csv and benchmark_<device>.json (evaluation/benchmark.py). Numbers that do not exist yet can be
written as [TBD]; they are highlighted yellow so they are easy to find.

Citations are written as {key} and numbered in order of first appearance (IEEE style); REFS holds the
entries by key, and every entry must be cited. Never put CADT gold images in a figure: that set is course-only.
"""
import os
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "khmer_ocr_paper.docx")
FONT = "Times New Roman"
TBD = "[TBD]"

doc = Document()
TARGET = [doc]            # where para()/table() write: the document, or the cell of a floating frame
TEXT_W = 6.5              # text width between the margins, inches
CITED = []                # reference keys in order of first citation


# ----------------------------------------------------------------------------- helpers

def _new_paragraph():
    t = TARGET[-1]
    if t is not doc and getattr(t, "_fresh", False):     # reuse the cell's last, still empty paragraph
        t._fresh = False
        return t.paragraphs[-1]
    return t.add_paragraph()


def _tiny(p):
    """Shrink an empty paragraph to (almost) nothing: Word needs one after a table in a cell."""
    pf = p.paragraph_format
    pf.space_before = pf.space_after = Pt(0)
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    pf.line_spacing = Pt(1)


def set_cols(section, n, space_cm=0.75):
    cols = section._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        section._sectPr.append(cols)
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), str(int(space_cm * 567)))


def new_section(n_cols):
    s = doc.add_section(WD_SECTION.CONTINUOUS)
    set_cols(s, n_cols)
    return s


def cite(m):
    key = m.group(1)
    if key not in REFS:
        raise KeyError(f"unknown reference {key!r}")
    if key not in CITED:
        CITED.append(key)
    return f"[{CITED.index(key) + 1}]"


def add_runs(p, text, size=11, bold=False, italic=False):
    """Text with *italic*, **bold**, {citation} and [TBD] markers; \\n is a line break."""
    text = re.sub(r"\{(\w+)\}", cite, text)
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|\[TBD\])", text):
        if not part:
            continue
        b, i, hl = bold, italic, False
        if part.startswith("**"):
            part, b = part[2:-2], True
        elif part.startswith("*"):
            part, i = part[1:-1], True
        elif part == TBD:
            hl = True
        r = p.add_run(part)
        r.font.name, r.font.size, r.bold, r.italic = FONT, Pt(size), b, i
        r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        if hl:
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return p


def para(text, size=11, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=True, after=4, bold=False, italic=False,
         before=0, keep_next=False):
    p = _new_paragraph()
    pf = p.paragraph_format
    pf.alignment = align
    pf.space_after, pf.space_before = Pt(after), Pt(before)
    pf.line_spacing = 1.0
    pf.keep_with_next = keep_next
    if indent:
        pf.first_line_indent = Cm(0.5)
    return add_runs(p, text, size, bold, italic)


def heading(text, level):
    size = 14 if level == 1 else 12
    return para(text, size=size, align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, bold=True,
                before=10 if level == 1 else 6, after=4, keep_next=True)


def bullet(text, size=11):
    """Bullet with a hanging indent: the tab after the bullet lands on a tab stop, so the gap never stretches."""
    p = para("", size=size, indent=False, after=2)
    pf = p.paragraph_format
    pf.left_indent = Cm(0.5)
    pf.first_line_indent = Cm(-0.5)
    pf.tab_stops.add_tab_stop(Cm(0.5))
    add_runs(p, "\u2022\t" + text, size)
    return p


def figure(path, width_in, caption):
    p = _new_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(4)
    p.add_run().add_picture(path, width=Inches(width_in))
    para(caption, size=10, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=8)


def _border(cell, edge, sz):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders")
        tcPr.append(b)
    e = OxmlElement(f"w:{edge}")
    e.set(qn("w:val"), "single")
    e.set(qn("w:sz"), str(sz))
    e.set(qn("w:color"), "000000")
    b.append(e)


def table(caption, header, rows, widths_in, note=None, size=9, bold_rows=(), bold_cells=()):
    """Three-line (booktabs-style) table: caption above, rule above and below the header, rule at the end.
    bold_rows: whole rows (1 = first data row); bold_cells: (row, column) pairs."""
    para(caption, size=10, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=3, keep_next=True)
    host = TARGET[-1]
    t = host.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for r_i, row in enumerate([header] + rows):
        for c_i, val in enumerate(row):
            cell = t.cell(r_i, c_i)
            cell.width = Inches(widths_in[c_i])
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.space_before = Pt(1)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            add_runs(p, str(val), size, bold=(r_i == 0 or r_i in bold_rows or (r_i, c_i) in bold_cells))
            if r_i < len(rows):
                p.paragraph_format.keep_with_next = True     # keep the table in one piece
            if r_i == 0:
                _border(cell, "top", 12)
                _border(cell, "bottom", 6)
            if r_i == len(rows):
                _border(cell, "bottom", 12)
    if host is not doc:
        host._fresh = True        # a cell gets an empty paragraph after a table: use it for what follows
    if note:
        para(note, size=9, align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, before=3, after=8)
    elif host is doc:
        para("", size=4, indent=False, after=4)
    return t


def best_cells(rows, cols, lower=True, start=1):
    """(row, col) of the best value in each column; rows hold strings such as '13.53%' or '-'."""
    out = set()
    for c in cols:
        vals = [(float(r[c].rstrip("%")), i) for i, r in enumerate(rows, start) if r[c] not in ("-", "")]
        lo = (min if (lower if isinstance(lower, bool) else lower[c]) else max)(vals)
        out.add((lo[1], c))
    return out


class Float:
    """A borderless one-cell table that floats at the top or bottom of the page, full text width, so
    wide figures and tables span both columns and the column text flows around them (no empty gaps).

        with Float("top"):
            figure(...)
    """
    def __init__(self, where="top"):
        self.where = where

    def __enter__(self):
        t = doc.add_table(rows=1, cols=1)
        t.autofit = False
        tblPr = t._tbl.tblPr
        pos = OxmlElement("w:tblpPr")
        for k, v in {"leftFromText": "0", "rightFromText": "0", "topFromText": "120" if self.where == "bottom" else "0",
                     "bottomFromText": "0" if self.where == "bottom" else "200", "vertAnchor": "margin",
                     "horzAnchor": "margin", "tblpXSpec": "center", "tblpYSpec": self.where}.items():
            pos.set(qn(f"w:{k}"), v)
        tblPr.append(pos)
        ov = OxmlElement("w:tblOverlap")
        ov.set(qn("w:val"), "never")
        tblPr.append(ov)
        cell = t.cell(0, 0)
        cell.width = Inches(TEXT_W)
        mar = OxmlElement("w:tcMar")
        for edge in ("left", "right"):
            m = OxmlElement(f"w:{edge}")
            m.set(qn("w:w"), "0")
            m.set(qn("w:type"), "dxa")
            mar.append(m)
        cell._tc.get_or_add_tcPr().append(mar)
        cell._fresh = True
        TARGET.append(cell)
        return cell

    def __exit__(self, *exc):
        cell = TARGET.pop()
        if getattr(cell, "_fresh", False):                    # the trailing empty paragraph was not used
            _tiny(cell.paragraphs[-1])
        return False


def settings(**flags):
    """Document settings, inserted in schema order: autoHyphenation, doNotAutoCompressPictures."""
    order = ["defaultTabStop", "autoHyphenation", "consecutiveHyphenLimit", "hyphenationZone",
             "characterSpacingControl", "compat", "rsids", "mathPr", "themeFontLang", "clrSchemeMapping",
             "doNotIncludeSubdocsInStats", "doNotAutoCompressPictures", "forceUpgrade", "captions",
             "shapeDefaults", "decimalSymbol", "listSeparator"]
    st_el = doc.settings.element
    for name in flags:
        if st_el.find(qn(f"w:{name}")) is not None:       # the template may already have it
            continue
        el = OxmlElement(f"w:{name}")
        later = order[order.index(name) + 1:]
        nxt = next((c for c in st_el if c.tag.split("}")[1] in later), None)
        if nxt is None:
            st_el.append(el)
        else:
            nxt.addprevious(el)


def page_numbers(section):
    """Centred page number in the footer (later sections inherit it)."""
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    for tag, val in (("w:rFonts", FONT), ("w:sz", "18")):
        e = OxmlElement(tag)
        if tag == "w:rFonts":
            e.set(qn("w:ascii"), val)
            e.set(qn("w:hAnsi"), val)
        else:
            e.set(qn("w:val"), val)
        rpr.append(e)
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(rpr)
    r.append(t)
    fld.append(r)
    p._p.append(fld)


# ----------------------------------------------------------------------------- references (by key)

REFS = {
    "unicode": "The Unicode Consortium, *The Unicode Standard, Version 16.0.0*. South San Francisco, CA, USA: The "
               "Unicode Consortium, 2024, ch. 16, \"Southeast Asia-I.\" ISBN 978-1-936213-34-4.",
    "valy": "D. Valy, M. Verleysen, S. Chhun, and J.-C. Burie, \"A new Khmer palm leaf manuscript dataset for "
            "document analysis and recognition: SleukRith set,\" in *Proc. Int. Workshop Historical Document "
            "Imaging and Processing (HIP)*, 2017, pp. 1-6.",
    "buoy": "R. Buoy, M. Iwamura, S. Srun, and K. Kise, \"Toward a low-resource non-Latin-complete baseline: An "
            "exploration of Khmer optical character recognition,\" *IEEE Access*, vol. 11, pp. 128044-128060, "
            "2023, doi: 10.1109/ACCESS.2023.3332361.",
    "soy": "SoyVitou, \"khmer handwritten dataset 4.2k images,\" Hugging Face, 2025. [Online]. Available: "
           "https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k (accessed Dec. 23, 2026).",
    "thareah": "Thareah, \"Khmer Handwriting Lines,\" Hugging Face, 2026. [Online]. Available: "
               "https://huggingface.co/datasets/Thareah/khmer-handwriting (accessed Dec. 23, 2026).",
    "lay": "L. Ly, S. Lay, S. Narith, S. Hinge, and S. Sok, \"Khmer Handwritten OCR Dataset (CADT Capstone),\" "
           "GitHub, 2025. [Online]. Available: https://github.com/LaySopanha/Khmer-Handwritten-Dataset "
           "(accessed Dec. 23, 2026).",
    "graves": "A. Graves, S. Fern\u00e1ndez, F. Gomez, and J. Schmidhuber, \"Connectionist temporal classification: "
              "Labelling unsegmented sequence data with recurrent neural networks,\" in *Proc. Int. Conf. Mach. "
              "Learn. (ICML)*, 2006, pp. 369-376.",
    "shi": "B. Shi, X. Bai, and C. Yao, \"An end-to-end trainable neural network for image-based sequence "
           "recognition and its application to scene text recognition,\" *IEEE Trans. Pattern Anal. Mach. "
           "Intell.*, vol. 39, no. 11, pp. 2298-2304, 2017.",
    "hochreiter": "S. Hochreiter and J. Schmidhuber, \"Long short-term memory,\" *Neural Computation*, vol. 9, "
                  "no. 8, pp. 1735-1780, 1997.",
    "schuster": "M. Schuster and K. K. Paliwal, \"Bidirectional recurrent neural networks,\" *IEEE Trans. Signal "
                "Process.*, vol. 45, no. 11, pp. 2673-2681, 1997.",
    "puig": "J. Puigcerver, \"Are multidimensional recurrent layers really necessary for handwritten text "
            "recognition?\" in *Proc. IAPR Int. Conf. Document Anal. Recognit. (ICDAR)*, 2017, pp. 67-72.",
    "iam": "U.-V. Marti and H. Bunke, \"The IAM-database: An English sentence database for offline handwriting "
           "recognition,\" *Int. J. Document Anal. Recognit.*, vol. 5, no. 1, pp. 39-46, 2002.",
    "svtr": "Y. Du et al., \"SVTR: Scene text recognition with a single visual model,\" in *Proc. Int. Joint "
            "Conf. Artif. Intell. (IJCAI)*, 2022, pp. 884-890.",
    "trocr": "M. Li et al., \"TrOCR: Transformer-based optical character recognition with pre-trained models,\" "
             "in *Proc. AAAI Conf. Artif. Intell.*, vol. 37, no. 11, 2023, pp. 13094-13102.",
    "vit": "A. Dosovitskiy et al., \"An image is worth 16x16 words: Transformers for image recognition at "
           "scale,\" in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2021.",
    "vaswani": "A. Vaswani et al., \"Attention is all you need,\" in *Proc. Adv. Neural Inf. Process. Syst. "
               "(NIPS)*, 2017, pp. 5998-6008.",
    "sennrich": "R. Sennrich, B. Haddow, and A. Birch, \"Neural machine translation of rare words with subword "
                "units,\" in *Proc. Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2016, pp. 1715-1725.",
    "beit": "H. Bao, L. Dong, S. Piao, and F. Wei, \"BEiT: BERT pre-training of image transformers,\" in "
            "*Proc. Int. Conf. Learn. Represent. (ICLR)*, 2022.",
    "uax29": "The Unicode Consortium, \"Unicode Standard Annex #29: Unicode text segmentation,\" Revision 45 "
             "(Unicode 16.0.0), 2024. [Online]. Available: https://www.unicode.org/reports/tr29/tr29-45.html "
             "(accessed Dec. 23, 2026).",
    "wavenet": "A. van den Oord et al., \"WaveNet: A generative model for raw audio,\" arXiv:1609.03499, 2016.",
    "simonyan": "K. Simonyan and A. Zisserman, \"Very deep convolutional networks for large-scale image "
                "recognition,\" in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2015.",
    "imagenet": "J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, \"ImageNet: A large-scale "
                "hierarchical image database,\" in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, "
                "2009, pp. 248-255.",
    "he": "K. He, X. Zhang, S. Ren, and J. Sun, \"Deep residual learning for image recognition,\" in *Proc. IEEE "
          "Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770-778.",
    "adamw": "I. Loshchilov and F. Hutter, \"Decoupled weight decay regularization,\" in *Proc. Int. Conf. Learn. "
             "Represent. (ICLR)*, 2019.",
    "sgdr": "I. Loshchilov and F. Hutter, \"SGDR: Stochastic gradient descent with warm restarts,\" in *Proc. "
            "Int. Conf. Learn. Represent. (ICLR)*, 2017.",
    "simclr": "T. Chen, S. Kornblith, M. Norouzi, and G. Hinton, \"A simple framework for contrastive learning of "
              "visual representations,\" in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2020, pp. 1597-1607.",
    "supcon": "P. Khosla et al., \"Supervised contrastive learning,\" in *Proc. Adv. Neural Inf. Process. Syst. "
              "(NeurIPS)*, 2020, pp. 18661-18673.",
    "dbnet": "M. Liao, Z. Zou, Z. Wan, C. Yao, and X. Bai, \"Real-time scene text detection with differentiable "
             "binarization and adaptive scale fusion,\" *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 45, "
             "no. 1, pp. 919-931, 2023.",
}

# ----------------------------------------------------------------------------- page setup and styles

sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.2)
sec.top_margin, sec.bottom_margin = Cm(2.5), Cm(2.5)
set_cols(sec, 1)
page_numbers(sec)
settings(autoHyphenation=True, doNotAutoCompressPictures=True)
st = doc.styles["Normal"]
st.font.name, st.font.size = FONT, Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)

# ----------------------------------------------------------------------------- title block (one column)

para("One Pipeline, Six Recognizers: A Controlled Comparison\nof Text-Line Recognition Models for Handwritten "
     "Khmer", size=16, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=10)
para("Sovandy Phal, Vat Vann, Hangcheav Chhi, Meakputsoktheara Mony,", size=12, bold=True,
     align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=0)
para("Panhaprasith Chim, Soklong Him\u2020, Rottana Ly\u2020", size=12, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
     indent=False, after=2)
para("Department of Computer Science, Cambodia Academy of Digital Technology,\nPhnom Penh, Cambodia",
     size=12, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=2)
para("\u2020 Course tutors, Computer Vision, CADT", size=10, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER,
     indent=False, after=2)
para("sovandy.phal@student.cadt.edu.kh", size=11, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=10)

new_section(2)

# ----------------------------------------------------------------------------- abstract

para("Abstract", size=12, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=4)
para("Handwritten Khmer text recognition has few public resources, and the results that exist are hard to "
     "compare: each study uses its own data, its own label unit and its own metric. We present a controlled "
     "comparison of six text-line recognizers: five CTC "
     "models (SVTR-T, a WaveNet-style variant of it, CRNN, CNN-BiLSTM and a ResNet-18 CRNN) and TrOCR. All "
     "share one pipeline: the same four-source dataset of 12,635 handwritten lines (10,821 train, 935 "
     "validation, 879 test), the same text normalization, preprocessing and augmentation, the same optimizer "
     "and schedule shape, checkpoint selection on validation only, and one metric, character error rate (CER) "
     "computed over Khmer orthographic clusters (graphemes) rather than Unicode code points, so a wrong "
     "subscript consonant counts as one error, not two. The models differ in their network, input size and "
     "training hyperparameters, and every line fits every model, so all are trained and tested on exactly the "
     "same lines. The combined dataset removes 372 training lines whose text also appears in validation or "
     "test, and keeps the writer-disjoint split of its curated gold subset. On the 879 test lines, CNN-BiLSTM "
     "reaches the lowest CER, 13.53% (43.9% of lines exactly right), followed by ResNet-18 CRNN at 15.92%, "
     "WaveNet-SVTR at 16.60%, SVTR-T at 17.47% and CRNN at 19.52%; on the writer-disjoint gold subset "
     "CNN-BiLSTM's lead over the next model grows from 2.4 to 4.2 points (11.43% vs 15.64%). Replacing "
     "SVTR-T's attention with gated and dilated convolutions lowers its test CER from 17.47% to 16.60% at a "
     "similar size. TrOCR, with 334M parameters, could not be trained to completion before the project "
     "deadline. Four of the CTC runs are unfinished and are scored at their best checkpoint so far.",
     size=10, indent=False, after=4)
kw = para("", size=10, indent=False, after=8)
add_runs(kw, "Keywords: ", 10, bold=True, italic=True)
add_runs(kw, "Khmer Handwriting Recognition, Text-Line Recognition, CTC, Vision Transformer, TrOCR, CRNN, "
         "Low-Resource OCR", 10, italic=True)

# ----------------------------------------------------------------------------- 1 introduction

heading("1 Introduction", 1)
para("Khmer is the official language of Cambodia and is written in its own script, an abugida in which a "
     "syllable is built around a base consonant: a following consonant can be stacked beneath it as a "
     "subscript form, written with the invisible sign COENG (U+17D2), and dependent vowels and signs are "
     "placed above, below, before or after the base {unicode}. Words are not separated by spaces. A single "
     "visual cluster is therefore often several Unicode code points, and handwriting makes the small "
     "subscripts and diacritics easy to merge, drop or misplace.")
para("Optical character recognition (OCR) for Khmer has mostly targeted printed text and historical palm-leaf "
     "manuscripts {valy}, {buoy}. For modern handwriting, a few community datasets have appeared recently "
     "{soy}, {thareah}, {lay}. Results on such data are hard to compare, for three reasons. Studies can use "
     "different data, often a single dataset with its own split. They can use different label units, some "
     "code points and some clusters, which changes both the vocabulary and the error count. And a split by "
     "row can place the same sentence in both train and test.")
para("This paper comes from a team project in which the five student authors built six recognizers. "
     "Rather than reporting six separate "
     "results, we shared everything around the networks that we could: one dataset, one label unit, one "
     "preprocessing and augmentation, one trainer and one metric. Each model keeps its own input size and "
     "training hyperparameters, so the comparison measures each architecture as it was tuned, on the same "
     "data and under the same metric.")
para("The rest of this paper is organized as follows. Section 2 reviews related work. Section 3 describes "
     "the shared pipeline and the models. Section 4 describes the data, the training protocol and the "
     "evaluation protocol. Section 5 reports results, Section 6 discusses limitations, and Section 7 "
     "concludes.")
para("The contributions of this work are:")
bullet("A combined handwritten Khmer line dataset of 12,635 lines from four sources, with per-source splits, "
       "text-level leakage removal across all sources (372 training lines removed) and the writer-disjoint "
       "split of the curated CADT gold set kept intact.")
bullet("A shared recognition pipeline (data, preprocessing, augmentation, optimizer, schedule shape and "
       "metric) with a grapheme-level vocabulary (1,870 units plus the CTC blank) and grapheme-level CER, in "
       "which every line fits every model, so all models are trained and tested on the same lines.")
bullet("Six recognizers covering the main design families (CNN with recurrent decoder, pretrained ResNet "
       "with recurrent decoder, single-visual-model transformer, and pretrained encoder-decoder transformer), "
       "from 4.0M to 334M parameters, including a WaveNet-style convolutional variant of SVTR-T.")
bullet("A data analysis of the four sources and test results of every trained model, overall and per "
       "dataset, including the writer-disjoint gold subset.")

# ----------------------------------------------------------------------------- 2 related work

heading("2 Related Work", 1)
heading("2.1 Text-Line Recognition with CTC", 2)
para("Line-level recognition avoids segmenting characters: a network maps the whole line image to a sequence "
     "of per-column predictions, and connectionist temporal classification (CTC) {graves} aligns that "
     "sequence to the label by summing over all alignments, with a blank symbol between repeats. CRNN {shi} "
     "made this the standard design: a convolutional feature extractor collapses the image height, and a "
     "bidirectional LSTM {hochreiter}, {schuster} reads the resulting sequence. Puigcerver {puig} showed that "
     "a convolutional network followed by one-dimensional recurrent layers is enough for strong handwritten "
     "text recognition on benchmarks such as IAM {iam}. Three of our models (CRNN, CNN-BiLSTM, ResNet-18 "
     "CRNN) follow this pattern; they differ in the feature extractor.", indent=False)
heading("2.2 Transformers for Text Recognition", 2)
para("SVTR {svtr} removes the recurrent part: a single vision transformer over small image patches mixes "
     "features locally (windowed attention) and globally (full attention) across three stages, then a "
     "linear CTC head predicts each column. Its tiny variant has only a few million parameters. TrOCR {trocr} "
     "instead treats recognition as image-to-text generation: a pretrained ViT-style encoder {vit} encodes "
     "the image and a pretrained Transformer decoder {vaswani} produces subword tokens {sennrich} "
     "autoregressively. Pretraining makes it strong on Latin script, but its English subword vocabulary "
     "represents Khmer poorly, which we measure in Section 6.", indent=False)
heading("2.3 Khmer OCR", 2)
para("Work on Khmer recognition includes the SleukRith palm-leaf manuscript set {valy} and deep OCR baselines "
     "for printed Khmer {buoy}. For modern handwriting, the public resources we found are two Hugging Face "
     "datasets {soy}, {thareah} and a GitHub dataset of word and phrase crops from scanned handwritten pages "
     "{lay}. We are not aware of a study that compares several recognizers for handwritten Khmer lines under "
     "one protocol, and the label unit is rarely discussed. Unicode's default grapheme clusters {uax29} are "
     "not designed around Khmer stacking, so we define Khmer orthographic clusters directly (Section 3.1).",
     indent=False)

# ----------------------------------------------------------------------------- 3 methodology

heading("3 Methodology", 1)
para("Figure 1 summarizes the pipeline. Every model reads the same lines, preprocessed and augmented the "
     "same way; only the Model box and its training hyperparameters change between experiments.",
     indent=False)

with Float("top"):
    figure(os.path.join(FIG, "pipeline.png"), 6.6,
           "Figure 1. Shared pipeline. Data, preprocessing and scoring are the same for every model; the five "
           "CTC models share greedy decoding, and TrOCR decodes token by token.")

heading("3.1 Label Unit: Khmer Graphemes", 2)
para("Labels are normalized to Unicode NFC, zero-width characters (U+200B\u2013U+200D, U+FEFF) are removed and "
     "whitespace is collapsed. Text is then split into orthographic clusters: a base consonant or "
     "independent vowel followed by its dependent vowels, signs and COENG + consonant pairs; every other "
     "character (space, Latin letter, digit and punctuation, Khmer digits and punctuation included) is a "
     "unit of its own (Appendix A). The vocabulary is the set of clusters in the training labels: 1,870 "
     "units, plus the CTC blank. Clusters seen only in validation or test (0.34% and 0.42% of units) cannot "
     "be predicted and count as errors.", indent=False)
para("The cluster is also the unit of the metric. With code points, a missed subscript (COENG + consonant) "
     "costs two errors while a missed base consonant costs one; with clusters, both cost one, which is "
     "closer to how a reader counts mistakes.")
heading("3.2 Preprocessing and Augmentation", 2)
para("A line image is resized to the model's height with its aspect ratio kept and squashed horizontally "
     "only if it is still wider than the model's width; pixel values are scaled to [\u22121, 1], and the line "
     "is padded on the right to the model's width with zeros, i.e. mid-grey. At SVTR-T's 48 \u00d7 1100 input, "
     "0.99% of training lines are squashed.", indent=False)
para("Training images are augmented with probability 0.8 by a mild random mix of small rotation (up to "
     "3\u00b0) and horizontal shear (shear factor up to 0.3, about 17\u00b0), horizontal scaling (0.8\u20131.2), padding, "
     "stroke thinning or thickening, Gaussian blur, contrast and brightness changes, noise and grayscale "
     "conversion. Strengths are deliberately low: Khmer diacritics and subscripts are only a few pixels tall "
     "and strong distortion erases them.")
heading("3.3 Decoding Interfaces", 2)
para("A CTC model maps a batch of images to logits of shape (B, T, C) with class 0 as blank, where T is the "
     "image width divided by four; it is decoded greedily (best class per step, merge repeats, remove "
     "blanks). TrOCR is not a CTC model: it provides its own loss on its own tokens and its own "
     "autoregressive decoding, and the trainer and evaluator call these instead. In both cases the output "
     "is a string, scored identically.", indent=False)
with Float("top"):
    figure(os.path.join(FIG, "fig_ctc.png"), 6.6,
           "Figure 2. The four CTC models: SVTR-T (top left), CRNN (top right), CNN-BiLSTM (bottom left) and "
           "ResNet-18 CRNN (bottom right). Block height shows the feature-map height; the label under each block "
           "is its output shape; vermilion marks the part that reads the whole line in context.")

heading("3.4 The Models", 2)
para("Figure 2 shows four of the CTC models (WaveNet-SVTR differs from SVTR-T only in its mixers) and "
     "Figure 3 shows TrOCR; Table 1 lists their sizes and settings. Each model was chosen and implemented by "
     "one author: SVTR-T and TrOCR follow published architectures, and the others are their authors' own "
     "designs. When a model was ported into the shared pipeline its layers were kept unchanged, while data, "
     "label unit, preprocessing, augmentation and schedule shape came from the pipeline; ResNet-18 CRNN was "
     "rebuilt from its author's description (Section 6).", indent=False)
figure(os.path.join(FIG, "trocr.png"), 2.4,
       "Figure 3. TrOCR: a pretrained ViT-style encoder and an autoregressive Transformer decoder over subword "
       "tokens.")
para("**SVTR-T**. The tiny SVTR {svtr} with three stages of local and global mixing blocks, patch "
     "merging between stages and a linear CTC head, trained from scratch at 48 \u00d7 1100 (T = 275).")
para("**WaveNet-SVTR**. SVTR-T with only its token mixers replaced, inspired by WaveNet {wavenet}: each "
     "local mixer is a depthwise 3 \u00d7 3 convolution with a gated tanh-sigmoid activation, and each global "
     "mixer is a stack of four non-causal dilated convolutions (dilations 1, 2, 4, 8) along the width, with "
     "WaveNet's residual and skip connections. Everything else, including stages, merging, head and training "
     "settings, is SVTR-T's, so the pair isolates the effect of the mixer. Unlike global attention, the "
     "receptive field is bounded: 197 time steps (791 px) of the 275 at 48 \u00d7 1100.")
para("**TrOCR**. The pretrained *trocr-base-handwritten* checkpoint {trocr}, a ViT-style encoder "
     "initialized from BEiT {beit} and a Transformer decoder, fine-tuned end to end. Lines are resized into "
     "its fixed 384 \u00d7 384 input and decoded greedily.")
with Float("bottom"):
    table("Table 1. Models and training settings. Parameters of the CTC models are counted with our 1,871-class "
          "output layer; TrOCR keeps its 50,265-token vocabulary. Input is H \u00d7 W; T is the number of CTC time "
          "steps.",
          ["Model", "Type", "Params", "Input", "T", "Epochs", "Batch", "LR"],
          [["SVTR-T", "ViT, CTC", "4.7M", "48 \u00d7 1100", "275", "500", "64", "5e-4"],
           ["WaveNet-SVTR", "Conv. mixers, CTC", "4.6M", "48 \u00d7 1100", "275", "500", "64", "5e-4"],
           ["TrOCR", "ViT + Transformer", "334M", "384 \u00d7 384", "\u2013", "20", "8", "5e-5"],
           ["CRNN", "VGG + BiLSTM, CTC", "9.1M", "32 \u00d7 1100", "275", "120", "32", "5e-4"],
           ["CNN-BiLSTM", "CNN + BiLSTM, CTC", "7.2M", "64 \u00d7 1464", "366", "500", "16", "1e-3"],
           ["ResNet-18 CRNN", "ResNet + BiLSTM, CTC", "4.0M", "64 \u00d7 1464", "366", "100\u2020", "16",
            "2e-3/5e-4"]],
          [1.2, 1.6, 0.6, 0.85, 0.42, 0.6, 0.55, 0.78],
          note="Epochs are as scheduled; Table 3 gives the checkpoint each result comes from. \u2020 Cosine schedule "
               "sized for 500 epochs, stopped at 100 (Section 4.3). ResNet-18 CRNN: head / backbone learning "
               "rate. TrOCR decodes up to 510 subword tokens. Weight decay: 0.05 (SVTR-T, WaveNet-SVTR), 0.01 "
               "(TrOCR, CNN-BiLSTM, ResNet-18 CRNN), 1e-4 (CRNN).", size=8)

para("**CRNN**. A VGG-style {simonyan} convolutional network that reduces the height from 32 to 1, "
     "followed by a two-layer bidirectional LSTM with 256 units and a CTC head, at 32 \u00d7 1100 (T = 275).")
para("**CNN-BiLSTM**. A convolution, batch-normalization and ReLU stack whose output height is "
     "flattened into the channel dimension and projected by a linear layer with ReLU to 256 features, then a "
     "two-layer bidirectional LSTM with 256 units, at 64 \u00d7 1464 (T = 366). The model converts its input to "
     "grayscale, as in the original.")
para("**ResNet-18 CRNN**. An ImageNet-pretrained {imagenet} ResNet-18 {he} (stem and the first three "
     "stages) with a single-channel first layer, whose weights are the sum of the pretrained filters over the "
     "three color channels, and stride (2, 1) in stages 2 and 3, so the width is reduced only four times; "
     "features are averaged over the height and read by a two-layer bidirectional LSTM with 128 units, at "
     "64 \u00d7 1464 (T = 366). The backbone uses a lower learning rate than the head.")

heading("3.5 Equal Data for Every Model", 2)
para("A CTC model can emit a label of L units in T steps only if L + R \u2264 T, where R is the number of adjacent "
     "repeated units (Appendix B). A model with too few steps cannot learn long lines, and models with "
     "different widths could end up trained and tested on different sets. Over all three splits the largest "
     "L + R is 89, well below the 275 steps of the narrowest CTC input (1100 / 4), so every line fits every "
     "model. A shared cap of 200 graphemes is kept only as a safeguard: longer lines would be dropped and "
     "counted, and none is. Every run that wrote a data report records the same fingerprint of its splits; "
     "the CNN-BiLSTM run, copied back from Kaggle, has no report.", indent=False)

# ----------------------------------------------------------------------------- 4 experimental setup

heading("4 Experimental Setup", 1)
with Float("top"):
    table("Table 2. The four datasets after cleaning. Length is the median label length in graphemes; width is the "
          "median line width after resizing to a height of 48 px.",
          ["Dataset", "Source", "License", "Train", "Val", "Test", "Length", "Width (px)"],
          [["SoyVitou {soy}", "Hugging Face", "MIT*", "3,710", "232", "225", "5", "121"],
           ["Thareah {thareah}", "Hugging Face", "MIT", "2,598", "132", "133", "25", "737"],
           ["LaySopanha {lay}", "GitHub", "CC BY 4.0", "2,939", "378", "304", "9", "205"],
           ["CADT gold", "Course release", "Course only", "1,574", "193", "217", "19", "316"],
           ["Total", "", "", "10,821", "935", "879", "9", "213"]],
          [1.35, 1.1, 0.95, 0.65, 0.5, 0.5, 0.6, 0.8], bold_rows=(5,),
          note="Length and width are computed on the training split; the total row gives the median over all "
               "training lines. Splits: SoyVitou and Thareah by text hash, LaySopanha by page, CADT gold "
               "writer-disjoint (as released). * From the dataset's Hugging Face license tag; its README leaves "
               "the license section empty.")
    figure(os.path.join(FIG, "fig_data.png"), 6.6,
           "Figure 4. Training-split statistics per dataset: (a) label length in graphemes; (b) line width after "
           "resizing to a height of 48 px, with SVTR-T's input width of 1100 px marked. Lengths above 70 "
           "graphemes and widths above 1,500 px are counted in the last bin.")

heading("4.1 Datasets", 2)
para("The data combines four handwritten Khmer datasets (Table 2). Two come from Hugging Face: SoyVitou "
     "{soy}, short words and phrases, and Thareah {thareah}, long lines cut from handwritten essays. "
     "LaySopanha {lay} provides word and short-phrase crops of scanned handwritten pages. The CADT gold set "
     "is a course release in which two annotators agreed on every label, with a writer-disjoint split; it is "
     "course-only and is not redistributed.", indent=False)
para("Each dataset keeps its own split. The two Hugging Face datasets are split by a hash of the text, so "
     "the same sentence never appears in two splits, and LaySopanha is split by page (80/10/10). Across "
     "datasets, any validation or test text that also appears in the training data of any dataset is "
     "removed from training (372 lines), and test text found in validation is removed from validation "
     "(18 lines). Empty labels are dropped; the two Hugging Face sources are also checked for duplicate "
     "images, and none were found.")

heading("4.2 Exploratory Data Analysis", 2)
para("The four sources differ strongly (Figure 4). SoyVitou lines are short (median 5 graphemes) and "
     "Thareah lines long (median 25, maximum 89); LaySopanha and the gold set lie between. Over all training "
     "lines the median length is 9 graphemes, the mean 13.1 and the 99th percentile 40. Widths follow the "
     "same pattern: after resizing to 48 px, the median line is 213 px wide, but Thareah lines are mostly "
     "between 600 and 1100 px. A fixed input width therefore wastes much of each image on padding (71% on "
     "average at 1100 px) to avoid squashing the long Thareah lines. At 48 px, 8.5% of training images are "
     "smaller than the model height and are upscaled; at 64 px the share is higher.", indent=False)
para("The vocabulary is long-tailed: of the 1,870 training clusters, 469 occur only once, and 102 units are "
     "not Khmer (Latin letters, digits and punctuation). Figure 5 shows samples. The data is not free of "
     "label noise: in the first SoyVitou sample the image reads one word more than its label, and "
     "SoyVitou also contains English words.")

heading("4.3 Training Protocol", 2)
para("Every model is trained by the same trainer: AdamW {adamw}, a linear warm-up followed by a single cosine "
     "decay of the learning rate {sgdr}, gradient clipping, and mixed precision (bf16 on GPUs that support "
     "it in hardware, such as our NVIDIA RTX 5060 Ti, fp16 with loss scaling otherwise), with the CTC loss "
     "computed in 32-bit precision. After every epoch the model is evaluated on the validation set, and the "
     "checkpoint with the lowest validation CER is kept. The vocabulary is built from training labels only. "
     "Learning rate, batch size and weight decay follow each author's configuration (Table 1), except that "
     "CRNN was trained with batch 32 instead of its author's 16. The epoch budgets were set by the team: "
     "500 epochs for SVTR-T, WaveNet-SVTR and CNN-BiLSTM, 120 for CRNN and 100 for ResNet-18 CRNN, and 20 for "
     "TrOCR, which starts from a pretrained checkpoint. CRNN's cosine schedule was sized to its 120 epochs, "
     "but ResNet-18 CRNN kept the schedule of a 500-epoch run and was stopped at epoch 100, when its head "
     "learning rate was still 1.82 \u00d7 10\u207b\u00b3, 91% of its 2 \u00d7 10\u207b\u00b3 peak; its learning rate never decayed, so "
     "its result is that of an unfinished run. Section 6 discusses what this means for the comparison. All "
     "runs use seed 42.", indent=False)

with Float("top"):
    figure(os.path.join(FIG, "fig_samples.png"), 6.0,
           "Figure 5. Test lines from the three public datasets with their ground truth underneath (median and "
           "70th-percentile label length per dataset). The first SoyVitou label is shorter than the image text "
           "(label noise). CADT gold images are course-only and not shown.")

heading("4.4 Evaluation Protocol", 2)
para("The main metric is the character error rate over graphemes, computed over the whole split: the sum of "
     "edit distances between predicted and reference cluster sequences divided by the total number of "
     "reference clusters (Appendix A). We also report exact-match accuracy, the fraction of lines predicted "
     "without any error. Word error rate, computed on spaces, is reported only for the preliminary run "
     "(Appendix C): Khmer uses spaces between phrases rather than words, so it is indicative only. CER is "
     "reported overall and per dataset, so the writer-disjoint gold test set can be read separately. "
     "Checkpoints are selected on validation only, and the test set is used only for reporting, never for "
     "selection or tuning. The four unfinished runs were evaluated on their best checkpoint so far, which is "
     "reported with its epoch; the three still training will be evaluated again when they end.", indent=False)

# ----------------------------------------------------------------------------- 5 results

RESULTS = [["SVTR-T", "4.7M", "206/500*", "17.47%", "35.95%", "10.65%", "27.08%", "9.00%", "17.62%"],
           ["WaveNet-SVTR", "4.6M", "189/500*", "16.60%", "38.79%", "9.41%", "25.92%", "8.77%", "16.60%"],
           ["TrOCR", "334M", "1/20", "\u2013", "\u2013", "\u2013", "\u2013", "\u2013", "\u2013"],
           ["CRNN", "9.1M", "115/120", "19.52%", "34.47%", "12.06%", "27.34%", "9.99%", "22.23%"],
           ["CNN-BiLSTM", "7.2M", "261/500*", "13.53%", "43.91%", "9.00%", "23.39%", "6.78%", "11.43%"],
           ["ResNet-18 CRNN", "4.0M", "99/100*", "15.92%", "41.98%", "10.32%", "25.17%", "7.91%", "15.64%"]]
with Float("top"):
    table("Table 3. Test results on the combined test set (879 lines) and CER per dataset. Lower CER is better; "
          "the best value in each metric column is in bold.",
          ["Model", "Params", "Epoch", "CER", "Exact", "SoyVitou", "Thareah", "LaySopanha", "Gold"],
          RESULTS, [1.2, 0.62, 0.7, 0.62, 0.62, 0.72, 0.62, 0.9, 0.62],
          bold_cells=best_cells([[c.replace("\u2013", "-") for c in r] for r in RESULTS], range(3, 9),
                                lower={3: True, 4: False, 5: True, 6: True, 7: True, 8: True}),
          note="Epoch: the checkpoint scored (best validation CER) out of the scheduled epochs. * Unfinished: "
               "SVTR-T, WaveNet-SVTR and CNN-BiLSTM are still training and are scored on their best checkpoint "
               "so far; ResNet-18 CRNN was stopped while its learning rate was still 91% of its peak (Section "
               "4.3). TrOCR: not trained to completion (Section 5.1). Gold: the writer-disjoint CADT gold set. "
               "Per-dataset test sizes: SoyVitou 225, Thareah 133, LaySopanha 304, gold 217.")

heading("5 Results", 1)
heading("5.1 Comparison of the Models", 2)
para("Table 3 is the main result of the study: every model under the final protocol, on the same 879 test "
     "lines, with the table layout and per-dataset columns fixed before any test evaluation. CNN-BiLSTM has "
     "the lowest CER overall (13.53%) and on every dataset, and the highest exact-match accuracy (43.9%). "
     "ResNet-18 CRNN is second (15.92%), then WaveNet-SVTR (16.60%), SVTR-T (17.47%) and CRNN (19.52%). The "
     "ranking on the test set is the same as on validation (Figure 6), with test CER 1.2 to 2.1 points above "
     "the best validation CER for every model, so checkpoint selection did not favor any one of them.",
     indent=False)

para("The sources differ more than the models. LaySopanha and SoyVitou are read with 6.8\u201312.1% CER by every "
     "model, while Thareah, whose lines are long (median 25 graphemes) and cut from handwritten essays, costs "
     "every model 23.4\u201327.3%. The gold subset, whose writers never appear in training, separates the "
     "models most: CNN-BiLSTM reaches 11.43% there, more than four points below ResNet-18 CRNN (15.64%), "
     "while CRNN rises to 22.23%. About 0.42% of test units are clusters never seen in training, a floor no "
     "model can go below.")
para("WaveNet-SVTR improves on SVTR-T on all four datasets (16.60% against 17.47% overall, 16.60% against "
     "17.62% on gold) with slightly fewer parameters. It also learns faster: it falls below 20% validation "
     "CER at epoch 55 instead of 93, and reaches SVTR-T's best validation CER (16.03%, epoch 206) by epoch "
     "116. CNN-BiLSTM and ResNet-18 CRNN converge fastest of all, below 20% within 20\u201324 epochs "
     "(Figure 6).")
para("TrOCR has no result in Table 3. At 334M parameters it is 37 to 83 times larger than the CTC models, and "
     "one epoch of fine-tuning took 19 minutes; we did not have time to finish its run before the project "
     "deadline, and only the first of its 20 scheduled epochs completed. After that one epoch its validation "
     "CER is 366.7%: the decoder has not learned when to stop and keeps repeating syllables, and CER counts "
     "every extra unit.")

figure(os.path.join(FIG, "fig_curves.png"), 2.9,
       "Figure 6. Validation CER per epoch (seed 42); dots mark each run's best epoch, and the legend gives its "
       "best validation CER. All runs start at 100% (the all-blank phase of CTC training); the axis starts at "
       "10%.")

heading("5.2 Efficiency", 2)
para("Model size spans nearly two orders of magnitude, from 4.0M (ResNet-18 CRNN) to 334M parameters (TrOCR). "
     "The best model, CNN-BiLSTM, has 7.2M. Size alone does not decide accuracy: ResNet-18 CRNN, the "
     "smallest, is second, and CRNN, the largest CTC model at 9.1M, is last. Table 4 gives the time of one "
     "forward pass per line, measured with the same benchmark script for every model at its own input size: "
     "10 warm-up and 50 timed passes (30 on CPU), median, on an NVIDIA RTX 5060 Ti and on an AMD Ryzen 7 "
     "9800X3D with 8 threads. Every CTC model reads a line in under 21 ms on the GPU and under 80 ms on the "
     "CPU, so all are fast enough for interactive use. ResNet-18 CRNN is the fastest (4.3 ms GPU, 17.5 ms "
     "CPU). CNN-BiLSTM, the most accurate, is the slowest on the GPU for a single line (20.7 ms): its "
     "recurrent layers run step by step over 366 time steps; in batches of 32 it falls to 3.1 ms per line. "
     "SVTR-T is the slowest on the CPU (77.2 ms), and its WaveNet variant, which replaces attention with "
     "convolutions, runs in less than half that time (34.9 ms) and is also faster on the GPU (6.0 against "
     "8.9 ms). Greedy CTC decoding is not included. TrOCR was not timed: without a trained checkpoint its "
     "autoregressive decoding time is not meaningful.", indent=False)
table("Table 4. Time per line (ms, median, forward pass) at each model's input size.",
      ["Model", "GPU b1", "GPU b32", "CPU b1"],
      [["ResNet-18 CRNN", "4.3", "1.2", "17.5"],
       ["WaveNet-SVTR", "6.0", "3.6", "34.9"],
       ["SVTR-T", "8.9", "6.2", "77.2"],
       ["CRNN", "15.0", "1.7", "21.8"],
       ["CNN-BiLSTM", "20.7", "3.1", "40.4"]],
      [1.2, 0.6, 0.65, 0.6],
      note="b1: one line at a time; b32: batch of 32, time divided by 32. Random input of the model's size; "
           "lines are padded to that size, so the time does not depend on the line.")

# ----------------------------------------------------------------------------- 6 discussion

heading("6 Discussion and Limitations", 1)
para("*Input size is not controlled.* The pipeline fixes the data, preprocessing and metric, but not the input "
     "size: the two best models, CNN-BiLSTM and ResNet-18 CRNN, both read 64 \u00d7 1464 images with 366 CTC "
     "steps, while SVTR-T, WaveNet-SVTR and CRNN read 48 or 32 px high lines with 275 steps. A taller input "
     "keeps more detail in the small subscripts and diacritics, and more steps leave more room per grapheme, "
     "so part of their lead may come from the input rather than the architecture. Training every model at "
     "one common size would separate the two.", indent=False)
para("*Unequal and unfinished training.* Each model keeps its author's learning rate, batch size and weight "
     "decay, and the epoch budgets range from 20 (TrOCR) to 500. A model whose settings suit it less may look "
     "weaker than it is. Four CTC runs are unfinished: SVTR-T, WaveNet-SVTR and CNN-BiLSTM were scored before "
     "the end of their 500 epochs, with validation CER still slowly falling (Figure 6), and ResNet-18 CRNN "
     "was stopped at epoch 100 with its learning rate still near its peak, so it never reached the "
     "low-learning-rate end of a cosine schedule. Their final numbers will likely be somewhat lower, and the "
     "gaps between them may change. ResNet-18 CRNN should be re-run with its schedule sized to its epochs; a "
     "fair follow-up is a short learning-rate sweep and a common epoch budget for every model.")
para("*TrOCR and Khmer.* TrOCR could not be compared because it was not trained to completion: with 334M "
     "parameters one epoch took 19 minutes, and we did not have time to finish its run before the deadline. "
     "Its design also suits Khmer poorly: the English subword tokenizer splits Khmer into about 5.2\u20135.4 "
     "tokens per grapheme, and our longest line needs about 490 tokens, so its decoder works on sequences far "
     "longer than in English, and its square 384 \u00d7 384 input squeezes long lines such as Thareah's. A Khmer "
     "tokenizer would shorten its target sequences and make fine-tuning cheaper.")
para("*Reconstructed model.* The author's branch of our repository (feature/khmer-ocr-resnet18-ctc, folder "
     "khmer-ocr-resnet18-ctc/res18_h64_hf) contains their trained ResNet-18 checkpoint and its test result, "
     "but not the ResNet training code: the script there builds only a small CNN. Our implementation "
     "therefore follows the method in the author's report. Trained in the shared pipeline, it scores 15.64% "
     "CER on the gold test set; the author's model, trained for 60 epochs with the public data added, "
     "reports 15.68% on the same 217 lines. The two numbers are not directly comparable, since the metric "
     "(code points against graphemes), the training data and the epochs all differ, but they are consistent "
     "with a faithful rebuild. Our version has 4.0M parameters against their 3.6M; the difference is the "
     "output layer, since our grapheme vocabulary (1,871 classes) is far larger than their code-point one "
     "(168).")
para("*Writers and label noise.* Only the gold set is split by writer; the other three datasets are split by "
     "text, or by page for LaySopanha, so the same writer can appear in training and test, and results on "
     "those parts may overestimate performance on new writers. This makes the gold column of Table 3 the "
     "most reliable estimate for new handwriting. Labels contain some noise (Figure 5), and 0.34% of "
     "validation and 0.42% of test clusters never occur in training.")
para("*Single seed.* Each model is trained once (seed 42). The larger gaps in Table 3, such as CNN-BiLSTM's "
     "four points on the gold set, are unlikely to be noise, but smaller ones, such as WaveNet-SVTR's 0.88 "
     "points over SVTR-T, should be confirmed with more seeds.")

# ----------------------------------------------------------------------------- 7 conclusion

heading("7 Conclusion and Future Work", 1)
para("We presented a controlled protocol for comparing handwritten Khmer text-line recognizers: four "
     "datasets combined with leakage removal, grapheme-level labels and CER, and one pipeline in which the "
     "architectures share data, preprocessing, augmentation, optimizer and metric. Under this protocol a "
     "compact CNN-BiLSTM (7.2M parameters) gives the lowest test CER, 13.53%, and generalizes best to unseen "
     "writers (11.43% on the writer-disjoint gold set), ahead of a pretrained ResNet-18 CRNN, the transformer "
     "SVTR-T and a VGG-style CRNN; replacing SVTR-T's attention with WaveNet-style gated and dilated "
     "convolutions lowers its CER from 17.47% to 16.60%. Long essay lines remain the hardest case for every "
     "model. Next steps are to finish the four open runs (re-running ResNet-18 CRNN with a schedule sized to "
     "its epochs) and TrOCR's fine-tuning, train every model at one input size and epoch budget, and repeat "
     "with more seeds. Further work includes contrastive pretraining of SVTR on synthetic Khmer clusters and "
     "lines {simclr}, {supcon}, a Khmer tokenizer for TrOCR, a writer-disjoint split for all sources, and "
     "full-page OCR with a text detector {dbnet}. Code: https://github.com/Phal\u2011Sovandy/khmer\u2011ocr",
     indent=False)

heading("Acknowledgment", 1)
para("We thank our tutors, Soklong Him and Rottana Ly, for their guidance; the Cambodia Academy of Digital "
     "Technology (CADT) and its Computer Vision course for the gold dataset; and the authors of the SoyVitou, "
     "Thareah and LaySopanha datasets for making their data public.", indent=False)

# ----------------------------------------------------------------------------- references

heading("References", 1)
missing = [k for k in REFS if k not in CITED]
if missing:
    raise SystemExit(f"references never cited: {missing}")
for i, key in enumerate(CITED, 1):
    ref = re.sub(r"(pp\. \d+)-(\d+)", "\\1\u2013\\2", REFS[key])            # page ranges with an en dash
    p = para("", size=9, indent=False, after=2, align=WD_ALIGN_PARAGRAPH.LEFT)
    p.paragraph_format.left_indent = Cm(0.7)
    p.paragraph_format.first_line_indent = Cm(-0.7)
    add_runs(p, f"[{i}]\t" + ref, 9)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(0.7))

# ----------------------------------------------------------------------------- appendices

heading("Appendix A. Graphemes and CER", 1)
para("A label is split into units u\u2081 \u2026 u\u2099. A Khmer unit starts with a base character b, a consonant or "
     "independent vowel (U+1780\u2013U+17B3), and continues with any sequence of dependent vowels and signs m "
     "(U+17B4\u2013U+17D1, U+17D3, U+17DD) and of COENG (U+17D2) followed by one further character x: "
     "u = b (m | COENG x)*. Every other character is a unit by itself, including Khmer digits "
     "(U+17E0\u2013U+17E9), Khmer punctuation (U+17D4\u2013U+17DA) and a sign with no base before it.", indent=False)
para("For a split with predictions p\u1d62 and references r\u1d62, both normalized and split into units,")
para("CER = \u03a3\u1d62 d(p\u1d62, r\u1d62) / \u03a3\u1d62 |r\u1d62|,", align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, italic=True)
para("where d is the Levenshtein distance over units and |r\u1d62| is the number of units in the reference "
     "(at least 1). Exact match is the fraction of lines with d(p\u1d62, r\u1d62) = 0.", indent=False)

heading("Appendix B. CTC Length Constraint", 1)
para("A CTC model with T output steps can emit a label of L units only if L + R \u2264 T, where R is the number of "
     "adjacent repeated units, since a blank must separate repeats. With a downsampling factor of 4 in "
     "width, T = W / 4: 275 steps at W = 1100 and 366 at W = 1464. The largest L + R is 89 in the training "
     "split (a line of 89 graphemes with no repeats), 46 in validation and 48 in test, so every line fits "
     "every CTC model. The label-length cap of 200 graphemes is only a safeguard and drops no line.",
     indent=False)

heading("Appendix C. Preliminary SVTR-T Run", 1)
para("Before the final data recipe was fixed, SVTR-T was trained for 200 epochs on an earlier version of the "
     "data that contained only the two Hugging Face datasets (6,371 training and 364 validation lines) at an "
     "input of 48 \u00d7 800, with the same trainer code but an earlier schedule, cosine annealing with warm "
     "restarts {sgdr}. Table 5 reports its validation results. CER fell from 100% (the usual all-blank phase "
     "of early CTC training) to a best of 29.49% at epoch 196. The gap between training loss (0.27) and "
     "validation loss (3.40) at the end shows strong overfitting on this smaller data, which motivated adding "
     "the two further datasets. An epoch took about 112 s, about 6.2 hours in total.", indent=False)
table("Table 5. Preliminary SVTR-T run (two-source data, validation split, 364 lines).",
      ["Epoch", "Val CER", "Exact match", "Val WER\u2020"],
      [["196 (best)", "29.49%", "20.60%", "75.56%"],
       ["200 (last)", "29.87%", "20.05%", "76.69%"]],
      [0.85, 0.7, 0.85, 0.8],
      note="\u2020 WER splits on spaces; indicative only for Khmer.")

doc.save(OUT)
print("wrote", OUT)
