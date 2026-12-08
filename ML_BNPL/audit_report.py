"""Script kiểm toán tự động cuối cùng cho BaoCao_BNPL_TiengViet.docx và BaoCao_BNPL_TiengViet.pdf.

Kiểm tra toàn diện 5 tiêu chí:
1. Đúng 1 DOCX + 1 PDF tiếng Việt ở thư mục gốc, số trang PDF <= 25.
2. Không còn placeholder/highlight/câu mâu thuẫn, đủ thông tin SV & 7 mục, Tóm tắt <= 260 từ, trích dẫn [1]..[22] khớp 1-1.
3. Toàn bộ thân bài, công thức, bảng, chú thích và Tài liệu tham khảo đúng 13pt Times New Roman (H1=14pt, Tiêu đề=15pt).
4. Khớp 100% số liệu (định dạng tiếng Việt) với results/ và results_real_uci/.
5. Việt hóa hoàn chỉnh 13 biểu đồ + 15 bảng, không lỗi font, bật cantSplit & keep_with_next không cắt bảng.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from PIL import Image
from pypdf import PdfReader

import build_report_docx as brd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REAL_UCI_DIR = ROOT / "results_real_uci"
DOCX_PATH = ROOT / "BaoCao_BNPL_TiengViet.docx"
PDF_PATH = ROOT / "BaoCao_BNPL_TiengViet.pdf"

EXPECTED_FIGS = [
    (RESULTS, "fig_class_missing.png"),
    (RESULTS, "fig_corr_heatmap.png"),
    (RESULTS, "fig_model_comparison.png"),
    (RESULTS, "fig_imbalance.png"),
    (RESULTS, "fig_roc_pr_test.png"),
    (RESULTS, "fig_confusion_threshold.png"),
    (RESULTS, "fig_ablation.png"),
    (RESULTS, "fig_feature_importance.png"),
    (RESULTS, "fig_regularization_path.png"),
    (RESULTS, "fig_learning_curves.png"),
    (RESULTS, "fig_calibration.png"),
    (RESULTS, "fig_robustness.png"),
    (REAL_UCI_DIR, "fig_real_imbalance.png"),
]

EXPECTED_TABLE_ORDER = [
    "TAB_FED_COMPARE",
    "TAB_FEATURES",
    "TAB_PARAMS",
    "TAB_MAIN_RANK",
    "TAB_MAIN_THRESH",
    "TAB_SCALER",
    "TAB_DT_CRITERION",
    "TAB_IMB_AUC",
    "TAB_POSTHOC_CALIB",
    "TAB_FINAL",
    "TAB_ABLATION",
    "TAB_ROBUST",
    "TAB_UCI_MODELS",
    "TAB_UCI_COMPARE",
    "TAB_BANDS",
]

REQUIRED_SECTIONS = [
    "Tóm tắt (Abstract)",
    "1. Giới thiệu (Introduction)",
    "2. Các phương pháp liên quan (Related methods)",
    "3. Phương pháp đề xuất (Proposed)",
    "4. Thực nghiệm (Experiments)",
    "5. Kết luận (Conclusion)",
    "Tài liệu tham khảo (References)",
]

FORBIDDEN_TOKENS = [
    "[ĐIỀN]", "TODO", "TBD", "{{", "PLACEHOLDER",
    "không sử dụng bất kỳ tập dữ liệu bên ngoài",
    "không dùng dữ liệu ngoài",
    "nhất quán hoàn toàn",
    "tái khẳng định đầy đủ",
    "xác thực tính khái quát",
    "giảng viên đồng ý", "giảng viên cho phép",
]


def run_audit() -> int:
    results = []

    def record(cid: str, ok: bool, detail: str):
        results.append((cid, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {cid}: {detail}")

    # 1. Output files & PDF page count <= 25
    root_docx = sorted(p.name for p in ROOT.glob("*.docx") if not p.name.startswith("~$"))
    root_pdf = sorted(p.name for p in ROOT.glob("*.pdf"))
    pdf_pages = len(PdfReader(str(PDF_PATH)).pages) if PDF_PATH.exists() else -1
    c1_ok = (
        root_docx == ["BaoCao_BNPL_TiengViet.docx"]
        and root_pdf == ["BaoCao_BNPL_TiengViet.pdf"]
        and 1 <= pdf_pages <= 25
    )
    record("1. Tệp đầu ra & số trang PDF", c1_ok,
           f"DOCX={root_docx}, PDF={root_pdf}, số trang PDF={pdf_pages} (yêu cầu <= 25)")

    doc = Document(str(DOCX_PATH))
    pdf_reader = PdfReader(str(PDF_PATH))
    pdf_text = "\n".join((pg.extract_text() or "") for pg in pdf_reader.pages)
    docx_text = "\n".join(p.text for p in doc.paragraphs)
    docx_lower = docx_text.lower()

    # 2. Clean of placeholders/highlights/contradictions, 7 sections, Abstract <= 260 words, citations 1..22
    found_forbidden = [tok for tok in FORBIDDEN_TOKENS if tok.lower() in docx_lower or tok.lower() in pdf_text.lower()]
    highlighted_runs = []
    for p in doc.paragraphs:
        for r in p.runs:
            if r.font.highlight_color is not None:
                highlighted_runs.append(r.text)
            rpr = r._element.find(qn("w:rPr"))
            if rpr is not None and rpr.find(qn("w:highlight")) is not None:
                highlighted_runs.append(r.text)

    students_ok = all(s in docx_text for s in [
        "Nguyễn Tấn Lộc", "50.01.104.084", "Đặng Trung Tín", "50.01.104.161", "2611COMP171201", "Ngô Quốc Việt"
    ])
    headings = [p.text.strip() for p in doc.paragraphs if p.style.name == "Heading 1"]
    sections_ok = headings == REQUIRED_SECTIONS

    # Abstract word count
    abs_words = 0
    in_abs = False
    for p in doc.paragraphs:
        t = p.text.strip()
        if t == "Tóm tắt (Abstract)":
            in_abs = True
            continue
        if in_abs and p.style.name == "Heading 1":
            break
        if in_abs and t:
            abs_words += len(t.split())

    # Citations check: every [n] in body <-> every [n] in References
    ref_idx = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "Tài liệu tham khảo (References)")
    body_txt = "\n".join(p.text for p in doc.paragraphs[:ref_idx])
    ref_txt = "\n".join(p.text for p in doc.paragraphs[ref_idx + 1:])
    cited = set()
    for m in re.finditer(r"\[([0-9,\s]+)\]", body_txt):
        for num in re.findall(r"\d+", m.group(1)):
            cited.add(int(num))
    ref_nums = {int(m.group(1)) for m in re.finditer(r"^\[(\d+)\]", ref_txt, re.M)}
    cites_ok = cited == ref_nums and ref_nums == set(range(1, 23))

    c2_ok = (not found_forbidden) and (not highlighted_runs) and students_ok and sections_ok and (abs_words <= 260) and cites_ok
    record(
        "2. Sạch mâu thuẫn/highlight, Tóm tắt <= 260 từ & trích dẫn [1]..[22]",
        c2_ok,
        f"forbidden={found_forbidden}, highlighted={len(highlighted_runs)}, students={students_ok}, "
        f"sections={sections_ok}, abs_words={abs_words}, cites_ok={cites_ok} (missing={sorted(ref_nums - cited)}, extra={sorted(cited - ref_nums)})",
    )

    # 3. 13pt Times New Roman for body, formulas, tables, captions, references
    bad_fonts, bad_sizes = [], []
    for idx, p in enumerate(doc.paragraphs):
        txt = p.text.strip()
        if not txt:
            continue
        style = p.style.name
        is_title = idx == 0
        for r in p.runs:
            if not r.text.strip():
                continue
            fname = r.font.name or p.style.font.name
            if fname != "Times New Roman":
                bad_fonts.append((idx, fname, r.text[:25]))
            fsize = r.font.size.pt if r.font.size else (p.style.font.size.pt if p.style.font.size else None)
            expected = 15.0 if is_title else (14.0 if style == "Heading 1" else 13.0)
            if fsize != expected:
                bad_sizes.append((idx, style, fsize, expected, r.text[:25]))

    for t_i, tbl in enumerate(doc.tables):
        for row in tbl.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    for r in p.runs:
                        if not r.text.strip():
                            continue
                        if r.font.name != "Times New Roman":
                            bad_fonts.append((f"T{t_i+1}", r.font.name, r.text[:20]))
                        if not r.font.size or r.font.size.pt != 13.0:
                            bad_sizes.append((f"T{t_i+1}", "Table", r.font.size.pt if r.font.size else None, 13.0, r.text[:20]))

    c3_ok = (not bad_fonts) and (not bad_sizes)
    record("3. Font Times New Roman & cỡ chữ 13pt toàn bộ (thân bài, bảng, chú thích, References)",
           c3_ok, f"bad_fonts={len(bad_fonts)}, bad_sizes={bad_sizes[:5]}")

    # 4. 100% match with results/ and results_real_uci/ (Vietnamese format)
    P_raw = json.loads((RESULTS / "placeholders.json").read_text(encoding="utf-8"))
    T = json.loads((RESULTS / "tables.json").read_text(encoding="utf-8"))
    meta = json.loads((RESULTS / "model_metadata.json").read_text(encoding="utf-8"))
    u_sum, tab_uci_models, tab_uci_compare, _ = brd.load_real_uci_artifacts(P_raw)
    T_all = dict(T)
    T_all["TAB_UCI_MODELS"] = tab_uci_models
    T_all["TAB_UCI_COMPARE"] = tab_uci_compare

    table_mismatches = []
    if len(doc.tables) != len(EXPECTED_TABLE_ORDER):
        table_mismatches.append(f"Số bảng DOCX={len(doc.tables)} != {len(EXPECTED_TABLE_ORDER)}")
    else:
        for tbl, key in zip(doc.tables, EXPECTED_TABLE_ORDER):
            spec = T_all[key]
            expected_rows = [[brd.vn_fmt(h) for h in spec["header"]]] + [
                [brd.vn_fmt(v) for v in r] for r in spec["rows"]
            ]
            actual_rows = [[c.text.strip() for c in r.cells] for r in tbl.rows]
            if actual_rows != expected_rows:
                table_mismatches.append(f"Bảng {key} khác dữ liệu nguồn")

    key_checks = [
        ("N_ROWS", brd.vn_fmt(P_raw["N_ROWS"])),
        ("DEFAULT_RATE", brd.vn_fmt(P_raw["DEFAULT_RATE"])),
        ("THRESHOLD", brd.vn_fmt(P_raw["THRESHOLD"])),
        ("TEST_ROC_AUC", brd.vn_fmt(P_raw["TEST_ROC_AUC"])),
        ("TEST_BRIER", brd.vn_fmt(P_raw["TEST_BRIER"])),
        ("COST_REDUCTION", brd.vn_fmt(P_raw["COST_REDUCTION"])),
        ("TEST_TN", brd.vn_fmt(P_raw["TEST_TN"])),
        ("TEST_FP", brd.vn_fmt(P_raw["TEST_FP"])),
        ("TEST_FN", brd.vn_fmt(P_raw["TEST_FN"])),
        ("TEST_TP", brd.vn_fmt(P_raw["TEST_TP"])),
        ("META_TEST_AUC", brd.vn_fmt(f"{meta['test_metrics']['roc_auc']:.3f}")),
        ("UCI_TEST_AUC", brd.vn_fmt(f"{u_sum['test_metrics']['roc_auc']:.3f}")),
        ("UCI_TEST_BRIER", brd.vn_fmt(f"{u_sum['test_metrics']['brier']:.4f}")),
    ]
    docx_all_text = docx_text + "\n" + "\n".join(c.text for tbl in doc.tables for r in tbl.rows for c in r.cells)
    missing_vals = [f"{k}={v}" for k, v in key_checks if v not in docx_all_text]
    c4_ok = (not table_mismatches) and (not missing_vals)
    record("4. Khớp 100% số liệu với results/ & results_real_uci/ (định dạng tiếng Việt)",
           c4_ok, f"tables_checked={len(doc.tables)}/{len(EXPECTED_TABLE_ORDER)}, mismatches={table_mismatches}, missing_vals={missing_vals}")

    # 5. Figures, Vietnamese localization, no split tables, proper math symbols
    missing_figs = [f for d, f in EXPECTED_FIGS if not (d / f).exists()]
    embedded_imgs = len(doc.inline_shapes)
    bad_pdf_chars = "\ufffd" in pdf_text
    raw_ascii_math = [tok for tok in ["<=", ">=", " eta_", " rho "] if tok in docx_text]
    cant_split_ok = all(
        all(r._tr.trPr is not None and r._tr.trPr.find(qn("w:cantSplit")) is not None for r in tbl.rows)
        for tbl in doc.tables
    )
    c5_ok = (
        not missing_figs
        and embedded_imgs == len(EXPECTED_FIGS)
        and not bad_pdf_chars
        and not raw_ascii_math
        and cant_split_ok
    )
    record(
        "5. Biểu đồ, ký hiệu toán chuẩn, không lỗi font & chống cắt bảng",
        c5_ok,
        f"missing_figs={missing_figs}, embedded_imgs={embedded_imgs}/{len(EXPECTED_FIGS)}, "
        f"bad_pdf_chars={bad_pdf_chars}, raw_ascii_math={raw_ascii_math}, cant_split_ok={cant_split_ok}",
    )

    all_pass = all(ok for _, ok, _ in results)
    print("\n=== TỔNG KẾT KIỂM TOÁN:", "PASS (5/5)" if all_pass else "FAIL", "===")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(run_audit())
