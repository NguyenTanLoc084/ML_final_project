"""Tự động sinh báo cáo Word tiếng Việt (BaoCao_BNPL_TiengViet.docx) và xuất PDF (BaoCao_BNPL_TiengViet.pdf).

Đọc từ:
    results/placeholders.json
    results/tables.json
    results/model_metadata.json
    results/fig_*.png
    results_real_uci/summary_real_uci.json, main_results.csv, posthoc_calibration.csv, fig_real_imbalance.png

Xuất ra:
    BaoCao_BNPL_TiengViet.docx  (A4, Times New Roman 13 pt toàn bộ thân bài/bảng/chú thích, <= 25 trang)
    BaoCao_BNPL_TiengViet.pdf   (tự động xuất qua Microsoft Word COM)

Cách chạy:
    python build_report_docx.py
    python build_report_docx.py --no-pdf
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REAL_UCI_DIR = ROOT / "results_real_uci"
OUT_DOCX = ROOT / "BaoCao_BNPL_TiengViet.docx"
OUT_PDF = ROOT / "BaoCao_BNPL_TiengViet.pdf"

FONT_NAME = "Times New Roman"
BODY_PT = 13
TABLE_PT = 13
CAPTION_PT = 13


def vn_fmt(text: str) -> str:
    """Chuyển định dạng số kiểu Anh sang chuẩn tiếng Việt (dấu phẩy thập phân, dấu chấm hàng nghìn) và ký hiệu toán."""
    s = str(text)
    s = s.replace("<=", "≤").replace(">=", "≥")
    # 1. Thay dấu phẩy ngăn cách hàng nghìn: 30,000 -> 30.000 (chỉ khi đúng nhóm 3 chữ số)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", ".", s)
    # 2. Thay dấu chấm thập phân: 0.861 -> 0,861 (tránh mã số 50.01.104.084 có nhiều dấu chấm)
    s = re.sub(r"(?<![\d.])(\d+)\.(\d+)(?!\.\d)", r"\1,\2", s)
    # 3. Chuẩn hóa ký hiệu toán học
    s = re.sub(r"\brho\b", "ρ", s)
    return s


def add_h(doc: Document, text: str, level: int = 1):
    p = doc.add_heading("", level=level)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    _set_run_font(r, 14 if level == 1 else 13, bold=True, color=(0, 0, 0))
    return p


def _set_run_font(run, size_pt=BODY_PT, bold=False, italic=False, color=None):
    run.font.name = FONT_NAME
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_NAME)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def _add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r1 = p.add_run("Trang ")
    _set_run_font(r1, size_pt=BODY_PT)
    fld1 = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w"))
    p._p.append(fld1)
    r2 = p.add_run(" / ")
    _set_run_font(r2, size_pt=BODY_PT)
    fld2 = parse_xml(r'<w:fldSimple %s w:instr="NUMPAGES"/>' % nsdecls("w"))
    p._p.append(fld2)


def _configure_styles(doc: Document):
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(2.0)
    sec.right_margin = Cm(2.0)
    _add_page_number_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_NAME)
    normal.font.size = Pt(BODY_PT)
    normal.paragraph_format.line_spacing = 1.05
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(3)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for lvl, sz, sb, sa in [("Heading 1", 14, 8, 3), ("Heading 2", 13, 6, 2)]:
        st = doc.styles[lvl]
        st.font.name = FONT_NAME
        st._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_NAME)
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.paragraph_format.line_spacing = 1.05
        st.paragraph_format.space_before = Pt(sb)
        st.paragraph_format.space_after = Pt(sa)
        st.paragraph_format.keep_with_next = True

    if "Caption" in doc.styles:
        cap = doc.styles["Caption"]
    else:
        cap = doc.styles.add_style("Caption", 1)
    cap.font.name = FONT_NAME
    cap._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_NAME)
    cap.font.size = Pt(CAPTION_PT)
    cap.font.italic = True
    cap.font.bold = False
    cap.font.color.rgb = RGBColor(30, 30, 30)
    cap.paragraph_format.line_spacing = 1.02
    cap.paragraph_format.space_before = Pt(1.5)
    cap.paragraph_format.space_after = Pt(3.5)
    cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_p(doc: Document, text: str, bold_prefix: str | None = None,
          align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=3, italic=False):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.05
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        _set_run_font(r0, BODY_PT, bold=True)
    r = p.add_run(text)
    _set_run_font(r, BODY_PT, italic=italic)
    return p


def add_formula(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.02
    r = p.add_run(text)
    _set_run_font(r, BODY_PT, italic=True)
    return p


def add_bullet(doc: Document, bold_prefix: str, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.04
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(1.5)
    r0 = p.add_run(bold_prefix)
    _set_run_font(r0, BODY_PT, bold=True)
    r1 = p.add_run(text)
    _set_run_font(r1, BODY_PT)
    return p


def _set_cell_borders(table):
    tblPr = table._tbl.tblPr
    for old_w in tblPr.findall(qn("w:tblW")):
        tblPr.remove(old_w)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="5000" w:type="pct"/>'))
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="333333"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="333333"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _set_cell_margins(cell, top=22, bottom=22, left=38, right=38):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_table(doc: Document, caption: str, spec: dict, font_pt=TABLE_PT, note: str | None = None):
    cap = doc.add_paragraph(style="Caption")
    cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
    cap.paragraph_format.space_before = Pt(3.5)
    cap.paragraph_format.space_after = Pt(1.5)
    cap.paragraph_format.keep_with_next = True
    r = cap.add_run(caption)
    _set_run_font(r, CAPTION_PT, bold=True, italic=False)

    header = [vn_fmt(h) for h in spec["header"]]
    rows = [[vn_fmt(v) for v in row] for row in spec["rows"]]
    align = spec.get("align", "l" + "c" * (len(header) - 1))

    tbl = doc.add_table(rows=1 + len(rows), cols=len(header))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = True
    _set_cell_borders(tbl)

    total_rows = 1 + len(rows)

    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for j, h in enumerate(header):
        cell = hdr_row.cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="E8EEF5"/>'))
        _set_cell_margins(cell, top=26, bottom=26, left=38, right=38)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (j < len(align) and align[j] == "l") else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.keep_with_next = True
        run = p.add_run(h)
        _set_run_font(run, font_pt, bold=True)

    for i, row_vals in enumerate(rows):
        row = tbl.rows[i + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        is_last = (i + 1 == total_rows - 1)
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if i % 2 == 1:
                cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F7F9FC"/>'))
            _set_cell_margins(cell, top=20, bottom=20, left=38, right=38)
            p = cell.paragraphs[0]
            al = align[j] if j < len(align) else "c"
            p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if al == "l" else
                           WD_ALIGN_PARAGRAPH.RIGHT if al == "r" else WD_ALIGN_PARAGRAPH.CENTER)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            if not is_last or note is not None:
                p.paragraph_format.keep_with_next = True
            run = p.add_run(val)
            _set_run_font(run, font_pt)

    if note:
        pn = doc.add_paragraph()
        pn.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pn.paragraph_format.space_before = Pt(1.5)
        pn.paragraph_format.space_after = Pt(2.5)
        pn.paragraph_format.line_spacing = 1.02
        rn = pn.add_run(note)
        _set_run_font(rn, BODY_PT, italic=True, color=(50, 50, 50))
    else:
        sp = doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(2)


def add_figure(doc: Document, filename: str, caption: str, width_cm: float = 13.5, base_dir: Path | None = None):
    path = (base_dir or RESULTS) / filename
    if not path.exists():
        raise FileNotFoundError(f"Thiếu tệp biểu đồ: {path}")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2.5)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))

    cap = doc.add_paragraph(style="Caption")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(0)
    cap.paragraph_format.space_after = Pt(3.5)
    r = cap.add_run(caption)
    _set_run_font(r, CAPTION_PT, italic=True)


def add_title_block(doc: Document):
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(4)
    r = p_title.add_run(
        "Dự Đoán Rủi Ro Nợ Xấu 90 Ngày Trong Dịch Vụ Mua Trước Trả Sau (BNPL) Bằng Học Máy"
    )
    _set_run_font(r, 15, bold=True)

    students = [
        ("Nguyễn Tấn Lộc", "50.01.104.084", "2611COMP171201"),
        ("Đặng Trung Tín", "50.01.104.161", "2611COMP171201"),
    ]
    for name, mssv, cls in students:
        p_meta = doc.add_paragraph()
        p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_meta.paragraph_format.space_before = Pt(0)
        p_meta.paragraph_format.space_after = Pt(1)
        p_meta.paragraph_format.line_spacing = 1.05
        parts = [
            ("Họ và tên: ", True), (name, False), ("   |   ", False),
            ("MSSV: ", True), (mssv, False), ("   |   ", False),
            ("Lớp: ", True), (cls, False),
        ]
        for txt, is_bold in parts:
            run = p_meta.add_run(txt)
            _set_run_font(run, BODY_PT, bold=is_bold)

    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_inst.paragraph_format.space_before = Pt(1)
    p_inst.paragraph_format.space_after = Pt(5)
    r_i = p_inst.add_run("Giảng viên: Ngô Quốc Việt   |   Đồ án cuối kỳ môn Học máy (Machine Learning)")
    _set_run_font(r_i, BODY_PT, italic=True)


def export_to_pdf(docx_path: Path, pdf_path: Path):
    """Xuất tệp Word sang PDF bằng Microsoft Word COM trên Windows."""
    if pdf_path.exists():
        pdf_path.unlink()
    ps_script = (
        "$word = New-Object -ComObject Word.Application; "
        "$word.Visible = $false; "
        "$word.DisplayAlerts = 0; "
        "try { "
        f"$doc = $word.Documents.Open('{str(docx_path.resolve())}', $false, $true); "
        "$doc.Fields.Update() | Out-Null; "
        f"$doc.ExportAsFixedFormat('{str(pdf_path.resolve())}', 17); "
        "try { $doc.Close($false); } catch {} "
        "} finally { try { $word.Quit(); } catch {} } "
        "exit 0"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True, text=True, check=False,
    )
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        raise RuntimeError(f"Xuất PDF thất bại (code={res.returncode}): {res.stderr.strip()}")


def load_real_uci_artifacts(P: dict):
    """Đọc kết quả kiểm chứng ngoại lai UCI từ results_real_uci/ và tạo bảng tóm tắt + bảng đối chiếu."""
    import pandas as pd

    u_sum = json.loads((REAL_UCI_DIR / "summary_real_uci.json").read_text(encoding="utf-8"))
    u_main = pd.read_csv(REAL_UCI_DIR / "main_results.csv")
    u_phc = pd.read_csv(REAL_UCI_DIR / "posthoc_calibration.csv")

    def ms(s, d=3):
        return f"{s.mean():.{d}f} ± {s.std(ddof=1):.{d}f}"

    order = u_main.groupby("model")["val_roc_auc"].mean().sort_values(ascending=False).index.tolist()
    model_rows = []
    for m in order:
        s = u_main[u_main.model == m]
        model_rows.append([
            m, ms(s.cv_roc_auc), ms(s.val_roc_auc), ms(s.val_pr_auc),
            ms(s.val_brier, 4), ms(s.val_cost_per_customer),
        ])
    tab_uci_models = {
        "header": ["Mô hình", "CV ROC-AUC", "Kiểm định ROC-AUC", "Kiểm định PR-AUC", "Brier", "Chi phí/KH"],
        "align": "lccccc",
        "rows": model_rows,
    }

    phc_agg = u_phc.groupby("key")[["val_brier", "val_cost_per_customer", "val_mean_p"]].mean()
    uci_none_brier = float(phc_agg.loc["NONE", "val_brier"])
    uci_none_cost = float(phc_agg.loc["NONE", "val_cost_per_customer"])
    phc_best_b = float(phc_agg.loc[["CW_SIG", "CW_ISO", "SM_SIG", "SM_ISO"], "val_brier"].min())
    phc_best_c = float(phc_agg.loc[["CW_SIG", "CW_ISO", "SM_SIG", "SM_ISO"], "val_cost_per_customer"].min())
    phc_note = (
        f"Không vượt (Brier {uci_none_brier:.4f} vs {phc_best_b:.4f}; chi phí {uci_none_cost:.3f} vs {phc_best_c:.3f})"
        if (uci_none_brier <= phc_best_b and uci_none_cost <= phc_best_c)
        else f"Tương đương sát sao (Brier {uci_none_brier:.4f} vs {phc_best_b:.4f}; chi phí {uci_none_cost:.3f} vs {phc_best_c:.3f})"
    )

    tm = u_sum["test_metrics"]
    tab_uci_compare = {
        "header": ["Tiêu chí đánh giá", "BNPL tự sinh (30.000 dòng)", "UCI thẻ tín dụng (30.000 dòng)"],
        "align": "lcc",
        "rows": [
            ["Số đặc trưng / Tỷ lệ nợ xấu", f"{P['N_FEATURES']} / {P['DEFAULT_RATE']}%",
             f"{u_sum['features']} / {100*u_sum['default_rate']:.2f}%"],
            ["Mô hình & chiến lược chọn", f"{P['FINAL_MODEL']} ({P['FINAL_STRATEGY']})",
             f"{u_sum['selected_model']} ({u_sum['selected_strategy']})"],
            ["Ngưỡng tối ưu chi phí 5:1 (t*)", P["THRESHOLD"], f"{u_sum['threshold']:.2f}"],
            ["Test ROC-AUC (seed 42 / TB 5 seed)", f"{P['TEST_ROC_AUC']} ({P['MULTI_TEST_ROC_AUC']})",
             f"{tm['roc_auc']:.3f} ({u_sum['test_roc_auc_multi']})"],
            ["Test PR-AUC (tỷ lệ nền)", f"{P['TEST_PR_AUC']} (nền {P['BASE_PRAUC']})",
             f"{tm['pr_auc']:.3f} (nền {u_sum['default_rate']:.3f})"],
            ["Test KS / Chỉ số Brier", f"{P['TEST_KS']} / {P['TEST_BRIER']}",
             f"{tm['ks']:.3f} / {tm['brier']:.4f}"],
            ["Xác suất dự đoán TB vs thực tế", f"{P['CALF_TEST_MEANP']} vs {P['CALF_TEST_OBS']}",
             f"{tm['mean_p']:.3f} vs {u_sum['default_rate']:.3f}"],
            ["Mức giảm chi phí bất đối xứng 5:1", f"{P['COST_REDUCTION']}%", f"{u_sum['cost_reduction_pct']:.1f}%"],
            ["Hậu hiệu chỉnh Sigmoid/Isotonic", "Không vượt mô hình gốc", phc_note],
        ],
    }
    return u_sum, tab_uci_models, tab_uci_compare, phc_agg


def build(export_pdf: bool = True):
    P_raw = json.loads((RESULTS / "placeholders.json").read_text(encoding="utf-8"))
    P = {k: vn_fmt(v) for k, v in P_raw.items()}
    T = json.loads((RESULTS / "tables.json").read_text(encoding="utf-8"))
    json.loads((RESULTS / "model_metadata.json").read_text(encoding="utf-8"))
    u_sum, tab_uci_models, tab_uci_compare, u_phc_agg = load_real_uci_artifacts(P_raw)
    utm = u_sum["test_metrics"]
    u_rows = vn_fmt(f"{u_sum['rows']:,}")
    u_dr_pct = vn_fmt(f"{100 * u_sum['default_rate']:.2f}")
    u_dr = vn_fmt(f"{u_sum['default_rate']:.3f}")
    u_auc = vn_fmt(f"{utm['roc_auc']:.3f}")
    u_auc_multi = vn_fmt(u_sum["test_roc_auc_multi"])
    u_pr = vn_fmt(f"{utm['pr_auc']:.3f}")
    u_brier = vn_fmt(f"{utm['brier']:.4f}")
    u_meanp = vn_fmt(f"{utm['mean_p']:.3f}")
    u_t = vn_fmt(f"{u_sum['threshold']:.2f}")
    u_cost_red = vn_fmt(f"{u_sum['cost_reduction_pct']:.1f}")
    u_cw_raw_b = vn_fmt(f"{u_phc_agg.loc['CW_RAW', 'val_brier']:.4f}")
    u_cw_best_b = vn_fmt(f"{min(u_phc_agg.loc['CW_SIG', 'val_brier'], u_phc_agg.loc['CW_ISO', 'val_brier']):.4f}")
    u_none_b = vn_fmt(f"{u_phc_agg.loc['NONE', 'val_brier']:.4f}")
    u_none_c = vn_fmt(f"{u_phc_agg.loc['NONE', 'val_cost_per_customer']:.3f}")

    doc = Document()
    _configure_styles(doc)
    add_title_block(doc)

    # =========================================================================
    # TÓM TẮT (ABSTRACT) — Súc tích <= 250 từ
    # =========================================================================
    add_h(doc, "Tóm tắt (Abstract)", level=1)
    add_p(
        doc,
        f"Dịch vụ Mua trước trả sau (BNPL) phê duyệt tín dụng ngắn hạn tại điểm bán, đòi hỏi mô hình rủi ro vừa xếp "
        f"hạng tốt vừa cho xác suất hiệu chỉnh để tối ưu chi phí bất đối xứng. Đồ án xây dựng pipeline dự đoán nợ xấu "
        f"90 ngày (default_90d) trên tập dữ liệu BNPL chính tự sinh ({P['N_ROWS']} khách hàng, {P['N_FEATURES']} đặc "
        f"trưng, tỷ lệ nợ xấu {P['DEFAULT_RATE']}%) hiệu chỉnh định hướng theo báo cáo CFPB và Federal Reserve, gồm "
        f"biến ẩn kỷ luật tài chính, dữ liệu thiếu ({P['MISSING_RATE']}%), ngoại lai ({P['OUTLIER_ROWS']} dòng) và "
        f"hai biến nhiễu. Bảy bộ phân loại (Logistic Regression L1/L2, kNN, Decision Tree Gini/Entropy, Gaussian NB, "
        f"AdaBoost, Gradient Boosting, Random Forest) được đối chiếu qua bốn chiến lược mất cân bằng (Không xử lý, "
        f"Trọng số lớp, SMOTE, Giảm mẫu), kèm đối chứng chuẩn hóa và hậu hiệu chỉnh trong {P['N_SEEDS']} lần chia với "
        f"tập kiểm tra 20% cố định. Theo tiêu chí Brier và chi phí 5:1 trên kiểm định, {P['FINAL_MODEL']} "
        f"({P['FINAL_STRATEGY']}) được chọn; trên tập kiểm tra tại t* = {P['THRESHOLD']} đạt ROC-AUC "
        f"{P['TEST_ROC_AUC']}, Brier {P['TEST_BRIER']} và giảm {P['COST_REDUCTION']}% chi phí. Kiểm chứng ngoại lai "
        f"tách rời trên tập thẻ tín dụng công khai UCI (30.000 mẫu) cho xu hướng phương pháp tương tự "
        f"({u_sum['selected_model']} – {u_sum['selected_strategy']}, ROC-AUC {u_auc}, Brier {u_brier}, giảm "
        f"{u_cost_red}% chi phí)."
    )

    # =========================================================================
    # 1. GIỚI THIỆU (INTRODUCTION)
    # =========================================================================
    add_h(doc, "1. Giới thiệu (Introduction)", level=1)
    add_p(
        doc,
        "Dịch vụ Mua trước trả sau (BNPL) chia nhỏ giao dịch bán lẻ thành các kỳ trả góp ngắn hạn tại bước thanh toán "
        "(thường 4 kỳ cách hai tuần hoặc 3–12 tháng). Theo Cục Bảo vệ Tài chính Người tiêu dùng Hoa Kỳ (CFPB), số "
        "khoản vay BNPL tại năm đơn vị lớn của Hoa Kỳ tăng 970% giai đoạn 2019–2021, từ 16,8 triệu lên 180 triệu "
        "khoản vay (24,2 tỷ USD), với tỷ lệ duyệt 73% năm 2021 [15]. Năm 2022, 21,2% người tiêu dùng có hồ sơ tín "
        "dụng từng dùng BNPL và 63% nắm giữ đồng thời nhiều khoản vay [17]."
    )
    add_p(
        doc,
        "Thẩm định nhanh tại điểm bán đặt ra hai bài toán trọng tâm: người vay trẻ phụ thuộc nhiều vào BNPL nhưng "
        "thường có lịch sử tín dụng mỏng [16, 17], và chi phí sai sót bất đối xứng mạnh giữa duyệt nhầm khách vỡ nợ "
        "(âm tính giả, FN) và từ chối nhầm khách tốt (dương tính giả, FP). Do đó, mô hình cần đồng thời xếp hạng tốt "
        "và xuất xác suất hiệu chỉnh để ngưỡng nhạy chi phí hoạt động chính xác."
    )
    add_p(
        doc,
        "Đồ án xây dựng và kiểm toán pipeline dự đoán rủi ro nợ xấu BNPL 90 ngày khép kín với năm nội dung: "
        "(1) xây dựng bộ dữ liệu BNPL chính tự sinh hiệu chỉnh theo số liệu CFPB và Federal Reserve kèm bộ kiểm thử "
        "toàn vẹn dữ liệu; (2) đánh giá 7 bộ phân loại trên 4 chiến lược mất cân bằng, đối chứng StandardScaler và "
        "RobustScaler, Gini và Entropy, và hậu hiệu chỉnh Sigmoid/Isotonic qua 5 lần chia tách biệt; (3) chẩn đoán "
        "mô hình qua ngưỡng chi phí 5:1, lược bỏ nhóm đặc trưng, tầm quan trọng đặc trưng, đường điều chuẩn L1/L2, "
        "đường học, hiệu chỉnh xác suất và độ bền vững; (4) kiểm tra thêm tính nhất quán của các kết luận phương pháp "
        "bằng kiểm chứng ngoại lai tách rời trên bộ dữ liệu thẻ tín dụng công khai UCI Default of Credit Card Clients "
        "[21, 22]; và (5) minh họa ánh xạ xác suất đã hiệu chỉnh sang tầng rủi ro và hạn mức BNPL."
    )

    # =========================================================================
    # 2. CÁC PHƯƠNG PHÁP LIÊN QUAN (RELATED METHODS)
    # =========================================================================
    add_h(doc, "2. Các phương pháp liên quan (Related methods)", level=1)
    add_p(
        doc,
        "Phân loại nhị phân rủi ro tín dụng truyền thống thường dùng Logistic Regression có điều chuẩn nhờ hệ số "
        "log-odds đơn điệu và dễ diễn giải [1, 6]. Điều chuẩn L2 co mượt trọng số tương quan, còn L1 (lasso) triệt "
        "tiêu các hệ số yếu về 0 để chọn đặc trưng nội tại [5, 7], nhưng mô hình tuyến tính không tự biểu diễn tương "
        "tác phi tuyến nếu không tạo biến thủ công."
    )
    add_p(
        doc,
        "Các mô hình phi tham số và cây quyết định nới lỏng giả định tuyến tính [1, 2, 5]. kNN ước lượng xác suất "
        "theo lân cận trong không gian chuẩn hóa nên nhạy thang đo và đặc trưng nhiễu [5]. Gaussian Naive Bayes (GNB) "
        "huấn luyện nhanh nhưng giả định độc lập có điều kiện bị vi phạm bởi các tỷ số tài chính tương quan mạnh, làm "
        "xác suất lệch về hai cực 0 và 1 [1, 5]. Cây quyết định (CART) tách không gian theo Gini hoặc Entropy để nắm "
        "tương tác trực tiếp nhưng cây sâu không cắt tỉa dễ quá khớp [8]. Các phương pháp tổ hợp giảm sai số qua "
        "bagging (Random Forest [9]) hoặc boosting (AdaBoost [10], Gradient Boosting [11]); trong đó Gradient "
        "Boosting tối ưu trực tiếp log-loss nhị phân nên thường cho xác suất hiệu chỉnh tốt."
    )
    add_p(
        doc,
        "Với dữ liệu mất cân bằng, thực tế hay thử trọng số lớp, giảm mẫu ngẫu nhiên hoặc SMOTE [12]. Tuy nhiên, "
        "việc đẩy tiên nghiệm huấn luyện về gần 0,50 làm méo xác suất thô và xấu chỉ số Brier nếu không hậu hiệu "
        "chỉnh (Sigmoid/Isotonic). Trong triển khai tín dụng, pipeline tái lập được, kiểm thử tự động và đầu ra xác "
        "suất tin cậy là yêu cầu thiết yếu [3, 4]. Toàn bộ quy trình cài đặt bằng scikit-learn [13] và "
        "imbalanced-learn [14]."
    )

    # =========================================================================
    # 3. PHƯƠNG PHÁP ĐỀ XUẤT (PROPOSED)
    # =========================================================================
    add_h(doc, "3. Phương pháp đề xuất (Proposed)", level=1)

    add_h(doc, "3.1 Cấu trúc dữ liệu, hiệu chỉnh ngành và giả định mô phỏng", level=2)
    add_p(
        doc,
        "Dữ liệu chính dùng cho toàn bộ huấn luyện, tinh chỉnh siêu tham số, chọn mô hình, chọn ngưỡng và phân tích "
        "chẩn đoán BNPL được tự sinh bằng một quy trình có cấu trúc minh bạch (gen_data.py, seed 42); bộ dữ liệu "
        "thẻ tín dụng công khai UCI [21, 22] chỉ được sử dụng hoàn toàn tách rời cho mục đích kiểm chứng ngoại lai "
        "các kết luận phương pháp ở mục 4.7. Để dữ liệu BNPL tự sinh phản ánh đúng xu hướng thực tế, phân phối biên "
        "và độ dốc trả trễ được hiệu chỉnh định hướng theo các báo cáo công khai của CFPB và Federal Reserve:"
    )
    add_bullet(
        doc,
        "Độ lệch theo tuổi và thu nhập (CFPB 2023, 2025): ",
        f"Gần 22% người dưới 35 tuổi dùng BNPL so với ~10% trên 65 tuổi, tập trung cao nhất ở thu nhập hộ "
        f"20.001–50.000 USD [16]; BNPL chiếm 28% nợ tín chấp ở nhóm 18–24 tuổi (so với 17% chung) với tỷ lệ nợ xấu "
        f"120+ ngày đạt 2,9% (so với 2,1% chung) [17]. Mẫu mô phỏng có tuổi lệch phải (TB {P['AGE_MEAN']} tuổi, "
        f"{P['AGE_U35']}% dưới 35) và thu nhập tháng log-normal (trung vị {P['INCOME_MEDIAN']} triệu VND)."
    )
    add_bullet(
        doc,
        "Trả trễ và nhiều đơn đồng thời (Fed SHED 2024, CFPB 2022, 2025): ",
        f"Khảo sát SHED 2023 (Bảng 25) ghi nhận 18% người dùng BNPL trả trễ, giảm mạnh theo thu nhập (<25k USD: "
        f"31% xuống ≥100k USD: 9%) và độ tuổi (18–29: 23% xuống 60+: 8%) [18]; CFPB báo cáo 10,5% chịu phí trễ hạn "
        f"[15] và 63% có nhiều khoản vay đồng thời [17]. Mẫu mô phỏng có {P['P_LATE']}% trễ ≥ 1 lần/6 tháng và "
        f"{P['MULTI_ORDER_SHARE']}% có ≥ 2 đơn hàng."
    )
    add_bullet(
        doc,
        "Mục tiêu tỷ lệ nợ xấu: ",
        f"Tỷ lệ xóa nợ BNPL tại Hoa Kỳ là 1,83%–2,59%/khoản vay (2,93%–3,79%/người vay) giai đoạn 2019–2021 [15]; "
        f"báo cáo thường niên của Klarna (2023) [19] và hồ sơ Form 10-K của Affirm (FY2024) [20] cũng ghi nhận mức "
        f"tổn thất/dự phòng một chữ số thấp tại thị trường phát triển. Nhằm phản ánh phân khúc tín chấp rủi ro cao "
        f"hơn ở thị trường mới nổi và đảm bảo đủ mẫu thiểu số ổn định qua 5 lần chia, đồ án đặt mục tiêu tỷ lệ nợ "
        f"xấu 90 ngày là 10% (thực tế: {P['DEFAULT_RATE']}%). Bảng 1 đối chiếu xu hướng trả trễ mô phỏng với Fed "
        f"SHED 2023 [18]."
    )
    add_table(
        doc,
        "Bảng 1. So sánh định hướng tỷ lệ trả trễ mô phỏng với khảo sát Federal Reserve SHED 2023 (Bảng 25) [18].",
        T["TAB_FED_COMPARE"], font_pt=TABLE_PT,
    )

    add_h(doc, "3.2 Quy trình sinh dữ liệu có cấu trúc", level=2)
    add_p(
        doc,
        f"Bộ sinh tạo N = {P['N_ROWS']} khách hàng trên {P['N_FEATURES']} đặc trưng quan sát thuộc 4 nhóm, chịu chi "
        f"phối bởi nhân tố ẩn không quan sát được D ~ Normal(0, 1) (kỷ luật tài chính, không ghi ra tập dữ liệu): "
        f"(1) Nhân khẩu học (5 đặc trưng: age, occupation 6 nhóm, city_tier, num_dependents, monthly_income); "
        f"(2) Hành vi BNPL (9 đặc trưng: account_age_months, num_orders_6m, credit_limit, credit_utilization, "
        f"total_outstanding, debt_to_income, long_tenor_ratio, num_late_payments_6m, avg_days_late); "
        f"(3) Thiết bị & tài khoản (3 đặc trưng: phone_changes_12m, night_activity_ratio, autodebit_failures_6m); và "
        f"(4) Hai biến nhiễu thuần độc lập (noise_uniform, noise_normal) để kiểm chứng khả năng loại bỏ nhiễu."
    )
    add_p(
        doc,
        "Nhãn nhị phân default_90d được lấy mẫu từ Bernoulli(sigmoid(b₀ + ηᵢ)), với b₀ giải bằng chia đôi khớp tỷ lệ "
        "nợ xấu 10% và log-odds kết hợp 13 tác động chính chuẩn hóa, 3 tương tác miền nghiệp vụ, biến ẩn Dᵢ và nhiễu "
        "chuẩn εᵢ ~ Normal(0, 2,1²):"
    )
    add_formula(
        doc,
        "ηᵢ = η_lin,i + 0,40·(z_DTI·z_util + z_late·z_tenor + z_phone·z_auto) − 0,80·Dᵢ + εᵢ"
    )
    add_p(
        doc,
        f"Sau khi sinh nhãn, dữ liệu được cấy {P['MISSING_RATE']}% giá trị thiếu trên 6 cột (MNAR ở monthly_income "
        f"{P['INCOME_MISSING']}% và MAR ở 5 cột khác) cùng {P['OUTLIER_ROWS']} dòng ngoại lai ghi nhận (0,8%). Độ "
        f"lệch chuẩn nhiễu σ được hiệu chỉnh qua 5 vòng lên σ = 2,1 để tránh rò rỉ đơn biến (mọi đặc trưng đơn có "
        f"ROC-AUC ≤ 0,741 < 0,78) và đưa mô hình vào vùng thực tế 0,78–0,88."
    )

    add_h(doc, "3.3 Tiền xử lý, mô hình hóa và quy trình đánh giá", level=2)
    add_p(
        doc,
        f"Dữ liệu chia 60/20/20 phân tầng thành huấn luyện ({P['N_TRAIN']}), kiểm định ({P['N_VAL']}) và kiểm tra "
        f"({P['N_TEST']}). Tập kiểm tra 20% cố định ở seed 42 cho mọi lần chạy; 5 seed ({P['SEEDS']}) chỉ đổi cách "
        f"chia 80% còn lại thành huấn luyện và kiểm định. Mọi bước tiền xử lý (điền trung vị kèm cờ thiếu cho 18 cột "
        f"số, chuẩn hóa StandardScaler — có đối chứng RobustScaler, và one-hot cho occupation tạo thành đúng "
        f"{P['LR_N_COEF']} cột đầu vào) và lấy mẫu lại nằm hoàn toàn trong imbalanced-learn Pipeline [14], chỉ khớp "
        f"trên tập huấn luyện."
    )
    add_p(
        doc,
        "Siêu tham số cả 7 mô hình được chọn bằng 5-fold CV chỉ trên tập huấn luyện (bao gồm tiêu chí Gini và Entropy "
        "cho Decision Tree). Mỗi mô hình đánh giá trên 4 chiến lược mất cân bằng (Không xử lý, Trọng số lớp, SMOTE, "
        "Giảm mẫu), kèm đối chứng hậu hiệu chỉnh Sigmoid/Isotonic cho Gradient Boosting. Ngưỡng t* chọn trên kiểm "
        "định (lưới 0,01–0,99) tối thiểu hóa chi phí bất đối xứng:"
    )
    add_formula(doc, "Cost(t) = 5·FN(t) + FP(t)")
    add_p(
        doc,
        f"Với xác suất hiệu chỉnh tốt, ngưỡng lý thuyết Bayes là t_Bayes = 1/(1 + 5) = {P['THEORY_THRESHOLD']}. Quy "
        f"tắc chọn mô hình trên kiểm định lọc cấu hình có Brier nằm trong biên 10% so với tốt nhất (≤ "
        f"{P['SEL_BRIER_LIMIT']}), sau đó chọn cấu hình có chi phí/KH thấp nhất (phá hòa bằng ROC-AUC)."
    )

    # =========================================================================
    # 4. THỰC NGHIỆM (EXPERIMENTS)
    # =========================================================================
    add_h(doc, "4. Thực nghiệm (Experiments)", level=1)

    add_h(doc, "4.1 Phân tích dữ liệu khám phá (EDA)", level=2)
    add_p(
        doc,
        f"Tập dữ liệu BNPL chính gồm {P['N_ROWS']} khách hàng, {P['N_DEFAULT']} ca nợ xấu ({P['DEFAULT_RATE']}%), "
        f"{P['MISSING_RATE']}% ô thiếu và {P['OUTLIER_ROWS']} dòng ngoại lai. Nhóm từng trễ hạn trong 6 tháng có tỷ "
        f"lệ nợ xấu {P['DR_LATE']}% so với {P['DR_NOTLATE']}% ở nhóm chưa từng trễ. Bảng 2 và Hình 1–2 trình bày "
        f"phân phối lớp, tỷ lệ thiếu và tương quan Spearman với default_90d: mạnh nhất là {P['TOP_CORR_FEATURE']} "
        f"(ρ = {P['TOP_CORR_VALUE']}), còn hai biến nhiễu có |ρ| ≤ {P['NOISE_CORR_MAX']}; các cặp cấu trúc như "
        f"credit_limit–monthly_income (ρ = {P['CORR_LIMIT_INCOME']}) và credit_utilization–debt_to_income "
        f"(ρ = {P['CORR_UTIL_DTI']}) tương quan rõ rệt. (Lưu ý: văn bản và bảng dùng dấu phẩy thập phân theo chuẩn "
        f"tiếng Việt; nhãn trục hình vẽ từ matplotlib giữ dấu chấm mặc định.)"
    )
    add_figure(
        doc, "fig_class_missing.png",
        "Hình 1. Phân phối lớp default_90d (trái) và tỷ lệ giá trị thiếu trên sáu đặc trưng (phải).",
        width_cm=13.4,
    )
    add_table(
        doc,
        "Bảng 2. Tóm tắt 18 đặc trưng số theo lớp nợ xấu và hệ số tương quan Spearman (ρ) với default_90d.",
        T["TAB_FEATURES"], font_pt=TABLE_PT,
    )
    add_figure(
        doc, "fig_corr_heatmap.png",
        "Hình 2. Ma trận tương quan hạng Spearman giữa các đặc trưng số và default_90d.",
        width_cm=11.6,
    )

    add_h(doc, "4.2 So sánh bảy mô hình, bộ chuẩn hóa và tiêu chí tách nút", level=2)
    add_p(
        doc,
        f"Bảng 3 liệt kê siêu tham số tối ưu chọn bằng 5-fold CV ở seed 42 (Logistic Regression chọn "
        f"{P['LR_BEST_PENALTY']} tại C = {P['LR_BEST_C']}; Decision Tree chọn {P['DT_BEST_CRITERION']}). Bảng 4, "
        f"Bảng 5 và Hình 3 tổng hợp hiệu năng kiểm định qua 5 lần chia (không lấy mẫu lại): {P['MAIN_BEST_MODEL']} "
        f"dẫn đầu về ROC-AUC ({P['MAIN_BEST_AUC']}), PR-AUC ({P['MAIN_BEST_PRAUC']}, gấp ~5 lần tỷ lệ nền "
        f"{P['BASE_PRAUC']}), KS, log-loss ({P['LOGLOSS_GRADIENT_BOOSTING']}) và Brier "
        f"({P['BRIER_GRADIENT_BOOSTING']}). {P['MAIN_SECOND_MODEL']} xếp thứ hai ({P['MAIN_SECOND_AUC']}, chênh lệch "
        f"huấn luyện–kiểm định nhỏ nhất {P['GAP_LOGISTIC_REGRESSION']}), Random Forest xếp #{P['RF_RANK']} "
        f"({P['AUC_RANDOM_FOREST']}), còn {P['MAIN_WORST_MODEL']} thấp nhất ({P['MAIN_WORST_AUC']}). Độ lệch chuẩn "
        f"qua 5 seed đều ≤ {P['MAX_STD_AUC']}; Gaussian NB và AdaBoost có log-loss và Brier cao hơn đáng kể."
    )
    add_table(
        doc,
        "Bảng 3. Các siêu tham số chọn qua 5-fold stratified CV trên tập huấn luyện (seed 42).",
        T["TAB_PARAMS"], font_pt=TABLE_PT,
    )
    add_table(
        doc,
        "Bảng 4. Chỉ số xếp hạng trên tập kiểm định qua 5 lần chia của 7 mô hình (không xử lý, TB ± ĐLC).",
        T["TAB_MAIN_RANK"], font_pt=TABLE_PT,
    )
    add_table(
        doc,
        "Bảng 5. Chỉ số tại ngưỡng tối ưu t* và chất lượng xác suất kiểm định qua 5 lần chia (TB ± ĐLC).",
        T["TAB_MAIN_THRESH"], font_pt=TABLE_PT,
    )
    add_figure(
        doc, "fig_model_comparison.png",
        "Hình 3. So sánh ROC-AUC và PR-AUC kiểm định của 7 mô hình (TB ± ĐLC qua 5 lần chia).",
        width_cm=13.4,
    )
    add_p(
        doc,
        f"Do dữ liệu có 0,8% ngoại lai, Bảng 6 đối chứng StandardScaler và RobustScaler trên Logistic Regression và "
        f"kNN qua 5 seed: hai bộ chuẩn hóa cho kết quả tương đương trên Logistic Regression (ROC-AUC "
        f"{P['SCALER_LR_STD_AUC']} vs {P['SCALER_LR_ROB_AUC']}), trong khi StandardScaler vượt RobustScaler trên kNN "
        f"({P['SCALER_KNN_STD_AUC']} vs {P['SCALER_KNN_ROB_AUC']}, chi phí {P['SCALER_KNN_STD_COST']} vs "
        f"{P['SCALER_KNN_ROB_COST']}) vì một số biến đếm lệch 0 có IQR = 0. Bảng 7 đối chứng Gini và Entropy trên "
        f"Decision Tree qua 5 seed: CV chọn Gini ở {P['DT_GINI_WINS']}/5 seed và Entropy ở {P['DT_ENTROPY_WINS']}/5 "
        f"seed với hiệu năng kiểm định rất sát nhau (ROC-AUC {P['DT_GINI_VAL_AUC']} vs {P['DT_ENTROPY_VAL_AUC']})."
    )
    add_table(
        doc,
        "Bảng 6. Đối chứng StandardScaler và RobustScaler trên các mô hình nhạy thang đo (5 seed kiểm định).",
        T["TAB_SCALER"], font_pt=TABLE_PT,
    )
    add_table(
        doc,
        "Bảng 7. Đối chứng tiêu chí tách nút Gini và Entropy của Decision Tree qua 5 seed.",
        T["TAB_DT_CRITERION"], font_pt=TABLE_PT,
    )

    add_h(doc, "4.3 Chiến lược mất cân bằng, hậu hiệu chỉnh và chọn mô hình cuối", level=2)
    add_p(
        doc,
        f"Bảng 8 và Hình 4 so sánh 4 chiến lược mất cân bằng qua 5 lần chia kiểm định (kNN và Gaussian NB không hỗ "
        f"trợ trọng số lớp gốc). Giữ nguyên tiên nghiệm (Không xử lý) đạt Brier trung bình tốt nhất "
        f"({P['IMB_BRIER_NONE']}), còn Trọng số lớp ({P['IMB_BRIER_CLASS_WEIGHT']}), SMOTE ({P['IMB_BRIER_SMOTE']}) "
        f"và Giảm mẫu ({P['IMB_BRIER_UNDERSAMPLE']}) làm Brier tăng gần gấp đôi. Quy tắc lọc Brier ≤ "
        f"{P['SEL_BRIER_LIMIT']} giữ lại {P['SEL_N_ELIGIBLE']}/{P['SEL_N_TOTAL']} cấu hình và chọn {P['SEL_MODEL']} "
        f"({P['SEL_STRATEGY']}) với ROC-AUC {P['SEL_AUC']}, Brier {P['SEL_BRIER']} và chi phí {P['SEL_COST']}/KH."
    )
    add_table(
        doc,
        "Bảng 8. ROC-AUC kiểm định (TB ± ĐLC, 5 lần chia) theo bốn chiến lược xử lý mất cân bằng lớp.",
        T["TAB_IMB_AUC"], font_pt=TABLE_PT,
    )
    add_figure(
        doc, "fig_imbalance.png",
        "Hình 4. PR-AUC, Brier và chi phí/KH (5·FN + FP)/n trên kiểm định theo mô hình và chiến lược mất cân bằng.",
        width_cm=14.0,
    )
    add_p(
        doc,
        f"Để kiểm chứng công bằng xem Trọng số lớp hay SMOTE có vượt mô hình gốc sau khi khắc phục lệch xác suất hay "
        f"không, Bảng 9 áp dụng CalibratedClassifierCV (5-fold CV nội bộ trên tập huấn luyện với Sigmoid và Isotonic) "
        f"đánh giá qua 5 seed kiểm định. Dù hậu hiệu chỉnh kéo xác suất trung bình về đúng tỷ lệ nền (~0,100) và giảm "
        f"mạnh Brier so với bản chưa hiệu chỉnh, không cấu hình nào vượt {P['FINAL_MODEL']} ({P['FINAL_STRATEGY']}) "
        f"về cả Brier ({P['PHC_NONE_BRIER']} vs tốt nhất {P['PHC_CW_ISO_BRIER']}) lẫn chi phí bất đối xứng "
        f"({P['PHC_NONE_COST']} vs tốt nhất {P['PHC_CW_SIG_COST']})."
    )
    add_table(
        doc,
        "Bảng 9. Đối chứng hậu hiệu chỉnh xác suất (CalibratedClassifierCV: Sigmoid và Isotonic) trên 5 seed kiểm định.",
        T["TAB_POSTHOC_CALIB"], font_pt=TABLE_PT,
    )

    add_h(doc, "4.4 Đánh giá trên tập kiểm tra giữ kín và ngưỡng nhạy chi phí", level=2)
    add_p(
        doc,
        f"Đánh giá một lần {P['FINAL_MODEL']} ({P['FINAL_STRATEGY']}) trên tập kiểm tra 20% ({P['N_TEST']} khách "
        f"hàng, {P['TEST_N_POS']} ca nợ xấu) tại t* = {P['THRESHOLD']} (sát t_Bayes = {P['THEORY_THRESHOLD']}) đạt "
        f"ROC-AUC {P['TEST_ROC_AUC']} (TB 5 lần chia {P['MULTI_TEST_ROC_AUC']}), PR-AUC {P['TEST_PR_AUC']}, KS "
        f"{P['TEST_KS']}, Precision {P['TEST_PRECISION']}, Recall {P['TEST_RECALL']}, F1 {P['TEST_F1']}, Log loss "
        f"{P['TEST_LOG_LOSS']} và Brier {P['TEST_BRIER']} (Bảng 10, Hình 5–6). Xác suất dự đoán trung bình kiểm tra "
        f"là {P['CALF_TEST_MEANP']} so với thực tế {P['CALF_TEST_OBS']} (ECE = {P['CALF_TEST_ECE']}). Ma trận nhầm "
        f"lẫn đạt TN = {P['TEST_TN']}, FP = {P['TEST_FP']}, FN = {P['TEST_FN']}, TP = {P['TEST_TP']} (gắn cờ "
        f"{P['TEST_FLAG_RATE']}% hồ sơ), tổng chi phí {P['TEST_COST']} so với {P['COST_APPROVE_ALL']} (duyệt tất cả) "
        f"và {P['COST_REJECT_ALL']} (từ chối tất cả), giảm {P['COST_REDUCTION']}% chi phí."
    )
    add_table(
        doc,
        f"Bảng 10. Đánh giá cuối cùng của {P['FINAL_MODEL']} ({P['FINAL_STRATEGY']}) tại ngưỡng t* = {P['THRESHOLD']}.",
        T["TAB_FINAL"], font_pt=TABLE_PT,
    )
    add_figure(
        doc, "fig_roc_pr_test.png",
        f"Hình 5. Đường cong ROC (trái) và Precision–Recall (phải) trên kiểm định và kiểm tra của {P['FINAL_MODEL']}.",
        width_cm=13.2,
    )
    add_figure(
        doc, "fig_confusion_threshold.png",
        f"Hình 6. Ma trận nhầm lẫn tập kiểm tra tại t* = {P['THRESHOLD']} (trái) và đường cong chi phí kiểm định (phải).",
        width_cm=13.2,
    )

    add_h(doc, "4.5 Lược bỏ nhóm đặc trưng, tầm quan trọng đặc trưng và điều chuẩn", level=2)
    add_p(
        doc,
        f"Bảng 11 và Hình 7 cho thấy loại bỏ nhóm {P['ABL_MOST_IMPORTANT']} gây giảm mạnh nhất "
        f"({P['ABL_MOST_IMPORTANT_DELTA']} ROC-AUC); bỏ cặp trả trễ giảm {P['ABL_DROP_LATE_PAYMENT_PAIR']}, bỏ thiết "
        f"bị & tài khoản giảm {P['ABL_DROP_DEVICE_ACCOUNT']}, còn bỏ nhân khẩu học ({P['ABL_DROP_DEMOGRAPHIC']}) hay "
        f"hai biến nhiễu ({P['ABL_DROP_NOISE']}) hầu như không đổi. Trên Hình 8, ba đặc trưng hoán vị quan trọng nhất "
        f"là {P['PI_TOP1']} (giảm {P['PI_TOP1_VAL']}), {P['PI_TOP2']} và {P['PI_TOP3']}, còn hai biến nhiễu xếp cuối "
        f"(hạng {P['PI_NOISE_RANKS']}, tác động ≤ {P['PI_NOISE_MAX']}). Hình 9 minh họa đường điều chuẩn L1/L2 của "
        f"Logistic Regression: tại C = 0,01, L1 giữ {P['L1_NONZERO_C01']}/{P['LR_N_COEF']} hệ số khác 0 nhưng vẫn "
        f"đạt ROC-AUC {P['L1_AUC_C01']} (so với đỉnh {P['LR_AUC_MAX_PATH']})."
    )
    add_table(
        doc,
        f"Bảng 11. Phân tích lược bỏ nhóm đặc trưng qua 5 lần chia cho {P['FINAL_MODEL']} ({P['FINAL_STRATEGY']}).",
        T["TAB_ABLATION"], font_pt=TABLE_PT,
    )
    add_figure(
        doc, "fig_ablation.png",
        f"Hình 7. Mức thay đổi ROC-AUC kiểm định khi loại bỏ từng nhóm đặc trưng ({P['FINAL_MODEL']}).",
        width_cm=12.2,
    )
    add_figure(
        doc, "fig_feature_importance.png",
        f"Hình 8. Độ quan trọng hoán vị của {P['FINAL_MODEL']} (trái) và giảm độ bất thuần của Random Forest (phải).",
        width_cm=13.6,
    )
    add_figure(
        doc, "fig_regularization_path.png",
        "Hình 9. Đường điều chuẩn L1 và L2: ROC-AUC huấn luyện/kiểm định (trái) và số hệ số khác 0 (phải).",
        width_cm=13.0,
    )

    add_h(doc, "4.6 Đánh đổi độ chệch–phương sai, hiệu chỉnh xác suất và độ bền vững", level=2)
    add_p(
        doc,
        f"Hình 10 đối chiếu đường học: Decision Tree không cắt tỉa quá khớp nặng (huấn luyện {P['LC_DT_TRAIN']} vs "
        f"CV {P['LC_DT_VAL']}), Logistic Regression hội tụ nhanh với chênh lệch nhỏ ({P['LC_LR_TRAIN']} vs "
        f"{P['LC_LR_VAL']}), còn {P['FINAL_MODEL']} thu hẹp chênh lệch từ {P['LC_FINAL_GAP_SMALL']} tại "
        f"{P['LC_N_SMALL']} mẫu xuống {P['LC_FINAL_GAP_FULL']} tại {P['LC_N_FULL']} mẫu (CV AUC "
        f"{P['LC_FINAL_VA_FULL']}). Trên đường cong kiểm định Decision Tree, CV đạt đỉnh tại max_depth = "
        f"{P['VC_BEST_DEPTH']} ({P['VC_BEST_AUC']}), còn độ sâu 1 chưa khớp ({P['VC_DEPTH1_AUC']}) và độ sâu 30 quá "
        f"khớp (huấn luyện {P['VC_DEPTH30_TRAIN']} vs CV {P['VC_DEPTH30_AUC']})."
    )
    add_figure(
        doc, "fig_learning_curves.png",
        "Hình 10. Đường học so sánh đánh đổi độ chệch–phương sai theo quy mô tập huấn luyện.",
        width_cm=13.8,
    )
    add_p(
        doc,
        f"Hình 11 (kiểm định seed 42, tỷ lệ nợ xấu {P['VAL_BASE_RATE']}) cho thấy Gradient Boosting (Brier "
        f"{P['CAL_GB_NONE_BRIER']}, TB {P['CAL_GB_NONE_MEANP']}), Logistic Regression ({P['CAL_LR_BRIER']}) và Random "
        f"Forest ({P['CAL_RF_BRIER']}) bám sát đường chéo lý tưởng, trong khi Trọng số lớp (TB "
        f"{P['CAL_GB_CLASS_WEIGHT_MEANP']}), SMOTE (TB {P['CAL_GB_SMOTE_MEANP']}), Giảm mẫu (TB "
        f"{P['CAL_GB_UNDERSAMPLE_MEANP']}) và Gaussian NB ({P['CAL_GNB_BRIER']}) đều lệch mạnh. Bảng 12 và Hình 12 "
        f"kiểm tra độ bền vững qua 5 seed: tăng hệ số nhiễu 0,5x → 2,0x làm ROC-AUC giảm mượt từ "
        f"{P['ROB_NOISE_05_AUC']} xuống {P['ROB_NOISE_20_AUC']}; tăng tỷ lệ nợ xấu 5% → 20% làm ROC-AUC giảm vừa từ "
        f"{P['ROB_RATE_005_AUC']} xuống {P['ROB_RATE_02_AUC']} trong khi PR-AUC tăng tự nhiên từ "
        f"{P['ROB_RATE_005_PR']} lên {P['ROB_RATE_02_PR']}."
    )
    add_figure(
        doc, "fig_calibration.png",
        "Hình 11. Biểu đồ độ tin cậy xác suất (trái) và phân phối xác suất mô hình cuối trên tập kiểm định (phải).",
        width_cm=13.4,
    )
    add_table(
        doc,
        "Bảng 12. Độ bền vững qua 5 seed trước nhiễu nhãn và biến động tỷ lệ nợ xấu (ROC-AUC và PR-AUC kiểm tra).",
        T["TAB_ROBUST"], font_pt=TABLE_PT,
    )
    add_figure(
        doc, "fig_robustness.png",
        "Hình 12. ROC-AUC và PR-AUC kiểm tra theo hệ số nhiễu logit (trái) và tỷ lệ nợ xấu mục tiêu (phải).",
        width_cm=13.4,
    )

    # =========================================================================
    # 4.7 KIỂM CHỨNG NGOẠI LAI TRÊN DỮ LIỆU CÔNG KHAI UCI (TÁCH RỜI HOÀN TOÀN)
    # =========================================================================
    add_h(doc, "4.7 Kiểm chứng ngoại lai trên dữ liệu thẻ tín dụng công khai UCI", level=2)
    add_p(
        doc,
        f"Để kiểm tra thêm tính nhất quán của các kết luận phương pháp trên một bài toán tín dụng thực tế ngoài dữ "
        f"liệu mô phỏng, chúng tôi thực hiện thí nghiệm kiểm chứng ngoại lai trên bộ dữ liệu công khai Default of "
        f"Credit Card Clients (Yeh và Lien, 2009 [21]; UCI Machine Learning Repository [22]), gồm "
        f"{u_rows} khách hàng thẻ tín dụng tại Đài Loan, {u_sum['features']} đặc trưng (hạn "
        f"mức, nhân khẩu học, lịch sử trễ hạn, hóa đơn và thanh toán 6 tháng) và tỷ lệ vỡ nợ thực tế "
        f"{u_dr_pct}%. Cần nhấn mạnh đây là dữ liệu thẻ tín dụng khác miền với "
        f"BNPL. Quy trình đánh giá áp dụng giống hệt dữ liệu chính nhưng hoàn toàn tách rời (train_real_uci.py): mọi "
        f"bước chia tập, tìm siêu tham số, chọn mô hình và chọn ngưỡng đều thực hiện độc lập trên chính dữ liệu UCI, "
        f"không sử dụng bất kỳ thông tin hay tham số nào từ dữ liệu BNPL mô phỏng."
    )
    add_table(
        doc,
        "Bảng 13. So sánh 7 mô hình trên dữ liệu công khai UCI (30.000 mẫu, 5 lần chia kiểm định, TB ± ĐLC).",
        tab_uci_models, font_pt=TABLE_PT,
    )
    add_figure(
        doc, "fig_real_imbalance.png",
        "Hình 13. Kiểm chứng ngoại lai trên UCI: PR-AUC, Brier và chi phí/KH (5·FN + FP)/n theo mô hình và chiến lược.",
        width_cm=14.0, base_dir=REAL_UCI_DIR,
    )
    add_p(
        doc,
        f"Bảng 13, Hình 13 và Bảng 14 cho thấy xu hướng chung tương tự giữa hai bài toán, đồng thời ghi nhận rõ điểm "
        f"khác biệt cụ thể: mô hình thắng khác nhau giữa hai tập dữ liệu — trên BNPL mô phỏng là {P['FINAL_MODEL']}, "
        f"còn trên UCI là {u_sum['selected_model']} (Test ROC-AUC {u_auc}, TB 5 lần chia "
        f"{u_auc_multi}, PR-AUC {u_pr}, Brier {u_brier}, xác suất TB {u_meanp} khớp tỷ lệ vỡ nợ "
        f"{u_dr}, giảm {u_cost_red}% chi phí tại t* = {u_t}). Điểm chung thực sự xuất hiện trong số liệu là: (1) nhóm "
        f"mô hình tổ hợp cây (Random Forest và Gradient Boosting) dẫn đầu trên cả hai tập; (2) chiến lược "
        f"{u_sum['selected_strategy']} tiếp tục thắng theo quy tắc lọc Brier và chi phí 5:1; và (3) hậu hiệu chỉnh "
        f"Sigmoid/Isotonic dù giảm mạnh Brier so với bản chưa hiệu chỉnh (từ {u_cw_raw_b} xuống {u_cw_best_b}) "
        f"vẫn không vượt đáng kể mô hình gốc không xử lý (Brier {u_none_b}, chi phí {u_none_c})."
    )
    add_table(
        doc,
        "Bảng 14. Đối chiếu kết quả thực nghiệm giữa tập BNPL tự sinh (30.000 dòng) và tập kiểm chứng UCI (30.000 dòng).",
        tab_uci_compare, font_pt=TABLE_PT,
    )

    add_h(doc, "4.8 Tóm tắt giao diện chấm điểm rủi ro", level=2)
    add_p(
        doc,
        f"Pipeline BNPL đã chọn được đóng gói trong giao diện chấm điểm app.py (hỗ trợ Streamlit và CLI) theo thực "
        f"hành MLOps cơ bản [3]. Nhờ xác suất hiệu chỉnh tốt ({P['CALF_TEST_MEANP']} vs thực tế {P['CALF_TEST_OBS']}), "
        f"điểm rủi ro ánh xạ sang ba tầng xác định trên kiểm định: Cao khi p ≥ {P['RISK_HIGH_MIN']}, Thấp khi "
        f"p < {P['RISK_LOW_MAX']} (phân vị thứ {P['LOW_QUANTILE_PCT']}), và Trung bình ở giữa (Bảng 15). Quy tắc hạn "
        f"mức minh họa đặt mức cơ sở min(1,5 × thu nhập tháng, 50) triệu VND nhân hệ số 1,0 (Thấp), 0,5 (Trung bình) "
        f"hoặc 0,0 (Cao)."
    )
    add_table(
        doc,
        "Bảng 15. Phân tầng rủi ro xác định trên kiểm định và tỷ lệ nợ xấu thực tế trên tập kiểm định và kiểm tra (seed 42).",
        T["TAB_BANDS"], font_pt=TABLE_PT,
    )

    # =========================================================================
    # 5. KẾT LUẬN (CONCLUSION)
    # =========================================================================
    add_h(doc, "5. Kết luận (Conclusion)", level=1)
    add_p(
        doc,
        f"Đồ án đã xây dựng, kiểm thử và đánh giá quy trình học máy dự đoán rủi ro nợ xấu BNPL 90 ngày trên tập dữ "
        f"liệu chính tự sinh có cấu trúc ({P['N_ROWS']} khách hàng, {P['N_FEATURES']} đặc trưng). Qua 5 lần chia "
        f"phân tầng với tập kiểm tra cố định ngoài cùng, {P['FINAL_MODEL']} ({P['FINAL_STRATEGY']}) đạt cân bằng tốt "
        f"nhất giữa xếp hạng, hiệu chỉnh xác suất và chi phí bất đối xứng: trên tập kiểm tra tại t* = {P['THRESHOLD']} "
        f"đạt ROC-AUC {P['TEST_ROC_AUC']} (TB 5 lần chia {P['MULTI_TEST_ROC_AUC']}), PR-AUC {P['TEST_PR_AUC']}, KS "
        f"{P['TEST_KS']}, Brier {P['TEST_BRIER']} và giảm {P['COST_REDUCTION']}% chi phí so với chính sách cơ sở tốt "
        f"nhất. Các thí nghiệm bổ sung xác nhận hành vi BNPL là nguồn tín hiệu chủ đạo, StandardScaler và "
        f"RobustScaler tương đương trên Logistic Regression (StandardScaler tốt hơn trên kNN), Gini và Entropy tương "
        f"đương trên Decision Tree, và hậu hiệu chỉnh Sigmoid/Isotonic không giúp chiến lược tái lấy mẫu vượt mô hình "
        f"gốc. Kiểm chứng ngoại lai tách rời trên bộ dữ liệu thẻ tín dụng công khai UCI [21, 22] cho kết luận phương "
        f"pháp tương tự về ưu thế của nhóm tổ hợp cây và chiến lược Không xử lý (mô hình chọn trên UCI là "
        f"{u_sum['selected_model']}, Test ROC-AUC {u_auc}, Brier {u_brier}, giảm {u_cost_red}% chi phí)."
    )
    add_p(
        doc,
        "Thứ nhất, dữ liệu BNPL chính trong đồ án là dữ liệu mô phỏng cắt ngang, chưa phản ánh biến động vĩ mô, khác "
        "biệt ngành hàng, gian lận có tổ chức hay trôi dạt khái niệm theo thời gian [4]. Thứ hai, bộ dữ liệu UCI dùng "
        "để kiểm chứng ngoại lai là dữ liệu thẻ tín dụng tại Đài Loan — khác miền sản phẩm và khác thời kỳ so với "
        "BNPL hiện đại — nên chỉ có giá trị tham khảo về phương pháp luận chứ không thay thế cho dữ liệu BNPL thực "
        "tế. Thứ ba, quy tắc nhân hạn mức tín dụng chỉ mang tính minh họa thay vì tối ưu lợi nhuận kỳ vọng. Hướng "
        "phát triển tiếp theo trên dữ liệu tổ chức thực tế cần áp dụng kiểm định ngoài thời gian (out-of-time), định "
        "giá tổn thất kỳ vọng và kiểm toán công bằng nhân khẩu học.",
        bold_prefix="Hạn chế và hướng phát triển: ",
    )

    # =========================================================================
    # TÀI LIỆU THAM KHẢO (REFERENCES) — ĐÚNG CỠ CHỮ 13PT TIMES NEW ROMAN
    # =========================================================================
    add_h(doc, "Tài liệu tham khảo (References)", level=1)
    refs = [
        "[1] G. Bonaccorso, Machine Learning Algorithms, 2nd ed. Birmingham, UK: Packt Publishing, 2018.",
        "[2] M. Srinivas, G. Sucharitha, and A. Matta, Eds., Machine Learning Algorithms and Applications. Hoboken, NJ: Wiley-Scrivener, 2021.",
        "[3] S. Pote, Machine Learning in Production: Master the Art of Delivering Robust Machine Learning Solutions with MLOps. New Delhi, India: BPB Publications, 2023.",
        "[4] C. Kästner, Machine Learning in Production: From Models to Products. Cambridge, MA: MIT Press, 2025.",
        "[5] T. Hastie, R. Tibshirani, and J. Friedman, The Elements of Statistical Learning: Data Mining, Inference, and Prediction, 2nd ed. New York, NY: Springer, 2009.",
        "[6] D. W. Hosmer, S. Lemeshow, and R. X. Sturdivant, Applied Logistic Regression, 3rd ed. Hoboken, NJ: John Wiley & Sons, 2013.",
        "[7] R. Tibshirani, \"Regression shrinkage and selection via the lasso,\" Journal of the Royal Statistical Society: Series B (Methodological), vol. 58, no. 1, pp. 267-288, 1996.",
        "[8] L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, Classification and Regression Trees. Belmont, CA: Wadsworth, 1984.",
        "[9] L. Breiman, \"Random forests,\" Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.",
        "[10] Y. Freund and R. E. Schapire, \"A decision-theoretic generalization of on-line learning and an application to boosting,\" Journal of Computer and System Sciences, vol. 55, no. 1, pp. 119-139, 1997.",
        "[11] J. H. Friedman, \"Greedy function approximation: A gradient boosting machine,\" The Annals of Statistics, vol. 29, no. 5, pp. 1189-1232, 2001.",
        "[12] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, \"SMOTE: Synthetic Minority Over-sampling Technique,\" Journal of Artificial Intelligence Research, vol. 16, pp. 321-357, 2002.",
        "[13] F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.",
        "[14] G. Lemaître, F. Nogueira, and C. K. Aridas, \"Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning,\" Journal of Machine Learning Research, vol. 18, no. 17, pp. 1-5, 2017.",
        "[15] Consumer Financial Protection Bureau (CFPB), Buy Now, Pay Later: Market Trends and Consumer Impacts, Washington, DC, Sep. 2022. Available: https://files.consumerfinance.gov/f/documents/cfpb_buy-now-pay-later-market-trends-consumer-impacts_report_2022-09.pdf",
        "[16] Consumer Financial Protection Bureau (CFPB), Consumer Use of Buy Now, Pay Later: Insights from the CFPB Making Ends Meet Survey, Washington, DC, Mar. 2023. Available: https://files.consumerfinance.gov/f/documents/cfpb_consumer-use-of-buy-now-pay-later_2023-03.pdf",
        "[17] Consumer Financial Protection Bureau (CFPB), Consumer Use of Buy Now, Pay Later and Other Unsecured Debt, Washington, DC, Jan. 2025. Available: https://files.consumerfinance.gov/f/documents/cfpb_BNPL_Report_2025_01.pdf",
        "[18] Board of Governors of the Federal Reserve System, Economic Well-Being of U.S. Households in 2023, Washington, DC, May 2024. Available: https://www.federalreserve.gov/publications/files/2023-report-economic-well-being-us-households-202405.pdf",
        "[19] Klarna Bank AB, Annual Report 2023, Stockholm, Sweden, 2024. Available: https://s205.q4cdn.com/644747736/files/doc_financials/2023/q4/Klarna_Bank_Annual_Report_2023.pdf",
        "[20] Affirm Holdings, Inc., Form 10-K Annual Report for the Fiscal Year Ended June 30, 2024, U.S. Securities and Exchange Commission, Aug. 2024. Available: https://www.sec.gov/Archives/edgar/data/1820953/000182095324000035/afrm-20240630.htm",
        "[21] I.-C. Yeh and C.-h. Lien, \"The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients,\" Expert Systems with Applications, vol. 36, no. 2, pp. 2473-2480, 2009.",
        "[22] I.-C. Yeh, \"Default of Credit Card Clients,\" UCI Machine Learning Repository, 2016. Available: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.75)
        p.paragraph_format.line_spacing = 1.03
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(1.5)
        r = p.add_run(ref)
        _set_run_font(r, BODY_PT)

    doc.save(OUT_DOCX)
    print(f"Đã xuất {OUT_DOCX.name} ({OUT_DOCX.stat().st_size:,} bytes).")
    if export_pdf:
        export_to_pdf(OUT_DOCX, OUT_PDF)
        print(f"Đã xuất {OUT_PDF.name} ({OUT_PDF.stat().st_size:,} bytes).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true", help="Chỉ xuất tệp Word, không xuất PDF")
    args = ap.parse_args()
    build(export_pdf=not args.no_pdf)
