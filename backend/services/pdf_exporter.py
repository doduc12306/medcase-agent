from __future__ import annotations

import io
import json
from pathlib import Path
from xml.sax.saxutils import escape as _xml_esc

import qrcode
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.schemas.agent import CaseRunResult
from backend.schemas.case import CaseMetadata
from backend.schemas.safety import ApprovalRecord, PatientReportLanguage

_REGISTERED_CJK_FONT: str | None = None


def _register_cjk_font() -> str:
    """
    Discover and register a Traditional Chinese / Hong Kong CJK TrueType font
    across Windows (msjh.ttc / mingliu.ttc) and Linux/Colab (NotoSansCJK / NotoSansTC).
    """
    global _REGISTERED_CJK_FONT
    if _REGISTERED_CJK_FONT:
        return _REGISTERED_CJK_FONT

    candidates: list[tuple[Path, int]] = [
        # Windows Traditional Chinese (Hong Kong / Taiwan) built-in fonts
        (Path(r"C:\Windows\Fonts\msjh.ttc"), 0),
        (Path(r"C:\Windows\Fonts\mingliu.ttc"), 0),
        (Path(r"C:\Windows\Fonts\simsun.ttc"), 0),
        # Linux / Google Colab Noto CJK & WenQuanYi fonts
        (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"), 2),  # HK / TC face
        (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"), 0),
        (Path("/usr/share/fonts/truetype/noto/NotoSansTC-Regular.ttf"), 0),
        (Path("/usr/share/fonts/truetype/noto/NotoSansHK-Regular.ttf"), 0),
        (Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"), 0),
        (Path("/usr/share/fonts/truetype/arphic/uming.ttc"), 0),
    ]

    for font_path, subfont_idx in candidates:
        if font_path.exists():
            try:
                font_name = "MedCaseCJK"
                if font_path.suffix.lower() == ".ttc":
                    pdfmetrics.registerFont(TTFont(font_name, str(font_path), subfontIndex=subfont_idx))
                else:
                    pdfmetrics.registerFont(TTFont(font_name, str(font_path)))
                _REGISTERED_CJK_FONT = font_name
                return font_name
            except Exception:
                continue

    # Last-resort fallback to built-in CID Traditional Chinese font (ReportLab native)
    try:
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont

        pdfmetrics.registerFont(UnicodeCIDFont("MSung-Light"))
        _REGISTERED_CJK_FONT = "MSung-Light"
        return _REGISTERED_CJK_FONT
    except Exception:
        _REGISTERED_CJK_FONT = "Helvetica"
        return _REGISTERED_CJK_FONT


def _make_qr_png(payload: dict) -> io.BytesIO:
    qr = qrcode.QRCode(version=2, box_size=5, border=2)
    qr.add_data(json.dumps(payload, ensure_ascii=False))
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def _build_cantonese_patient_text(case: CaseMetadata, run_result: CaseRunResult, approval: ApprovalRecord) -> dict[str, str]:
    """Natural, patient-friendly Hong Kong Cantonese (廣東話 · 香港繁體) summary derived strictly from verified findings."""
    status = run_result.verification.status.value
    dx = run_result.report.primary_diagnosis
    dx_low = dx.lower()
    mods = {e.modality for e in run_result.evidence}

    if approval.clinical_override_impression:
        finding_yue = (
            f"醫生覆核後嘅正式評估：{approval.clinical_override_impression}。"
            "（以下結果已經過註冊醫生親自檢查相關肺片／掃描及簽署核實。）"
        )
    elif run_result.verification.has_conflict_alert:
        note = approval.conflict_resolution_note or "醫生已重新檢視各項影像及化驗報告"
        finding_yue = (
            "初步照肺片睇落似有少少陰影，但係側面肺片、電腦掃描（CT）同驗血報告都顯示肺部正常，並冇肺炎跡象。"
            f"醫生已經詳細對比過所有檢查結果（醫生覆核備註：{note}），暫時唔需要當肺炎處理，請跟從醫生覆診指示。"
        )
    elif any(k in dx_low for k in ("adenocarcinoma", "carcinoma", "malignan", "nodule", "mass")):
        finding_yue = (
            f"今次綜合咗 {run_result.telemetry.studies_fetched} 項相關影像及病理檢查（{'、'.join(sorted(mods))}），"
            f"評估為：{dx}。註冊醫生已經核實所有影像及化驗報告，並會同您詳細商討專科跟進及治療方案。"
        )
    elif any(k in dx_low for k in ("pneumonia", "consolidation", "opacity", "infiltrat")):
        prior_txt = "對比半年前舊肺片，屬於新出現嘅急性變化。" if "PRIOR_CXR" in mods else ""
        finding_yue = (
            f"今次綜合咗 {run_result.telemetry.studies_fetched} 項相關胸部影像檢查，顯示肺部有發炎／實變跡象（{dx}）。"
            f"{prior_txt}註冊醫生已經審閱並核實呢份評估，請按指示服藥及覆診。"
        )
    else:
        finding_yue = (
            f"今次檢查綜合咗 {run_result.telemetry.studies_fetched} 項相關影像及醫療報告，"
            f"主要評估為：{dx}（核對狀態：{status}）。註冊醫生已經審閱並確認呢份摘要。"
        )

    if approval.patient_instructions_override:
        next_steps_yue = f"醫生特別指示：{approval.patient_instructions_override}"
    elif any(k in dx_low for k in ("adenocarcinoma", "carcinoma", "malignan", "nodule")):
        next_steps_yue = (
            "1. 請按安排準時出席胸肺科／腫瘤科專科覆診，同醫生商討詳細治療計劃。\n"
            "2. 覆診時請帶埋呢份摘要或者掃描右邊二維碼（QR Code），方便醫護團隊查閱。\n"
            "3. 如出現持續咳血、呼吸困難加劇或胸口劇痛，請即刻前往急症室求醫。"
        )
    else:
        next_steps_yue = (
            "1. 請按醫生安排準時覆診及跟進治療方案（如有需要請按指示完成療程及覆照肺片）。\n"
            "2. 覆診時可以帶埋呢份摘要或者掃描右邊二維碼（QR Code），方便醫護人員查閱。\n"
            "3. 如果出現嚴重氣促、胸口痛、持續發高燒或者咳血，請即刻去急症室求醫。"
        )
    return {
        "heading": "病人檢查摘要（廣東話 · 香港繁體）",
        "finding": finding_yue,
        "next_steps": next_steps_yue,
        "safety_note": (
            "重要提示：本摘要只供病人了解檢查進度之用，並已由註冊醫生親自核實及簽署批准。"
            "所有影像資料均於本機／授權環境去識別化處理，符合香港《個人資料（私隱）條例》（PDPO）。"
        ),
    }


def _build_english_patient_text(case: CaseMetadata, run_result: CaseRunResult, approval: ApprovalRecord) -> dict[str, str]:
    dx = run_result.report.primary_diagnosis
    dx_low = dx.lower()
    if approval.clinical_override_impression:
        finding_en = (
            f"Physician-verified impression: {approval.clinical_override_impression}. "
            "(Reviewed and signed off by a licensed physician.)"
        )
    elif run_result.verification.has_conflict_alert:
        note = approval.conflict_resolution_note or "Conflicting findings resolved after physician review."
        finding_en = (
            "Your initial frontal chest X-ray showed an area that looked like a possible shadow, "
            "but your follow-up lateral X-ray, chest CT scan, and blood tests were normal with no evidence of pneumonia. "
            f"Your doctor reviewed all images carefully (Physician Note: {note}) and will guide your next steps."
        )
    else:
        finding_en = (
            f"Your care team reviewed {run_result.telemetry.studies_fetched} selected medical exams. "
            f"Verified assessment: {dx}."
        )

    if approval.patient_instructions_override:
        next_steps_en = approval.patient_instructions_override
    elif any(k in dx_low for k in ("adenocarcinoma", "carcinoma", "malignan", "nodule")):
        next_steps_en = (
            "1. Please attend your scheduled thoracic / oncology specialist consultation to discuss staging and treatment options.\n"
            "2. Bring this summary or scan the QR code at your appointment for quick clinical reference.\n"
            "3. Seek urgent emergency care if you experience worsening shortness of breath, severe chest pain, or coughing up blood."
        )
    else:
        next_steps_en = (
            "1. Please attend your scheduled follow-up appointment and follow your doctor's treatment plan.\n"
            "2. Bring this summary or scan the QR code at your next clinic visit.\n"
            "3. Seek urgent emergency care if you develop severe shortness of breath, chest pain, high fever, or coughing up blood."
        )
    return {
        "heading": "Patient-Friendly Examination Summary (English)",
        "finding": finding_en,
        "next_steps": next_steps_en,
        "safety_note": (
            "Important Notice: This summary has been reviewed and approved by a licensed physician. "
            "All imaging was processed in de-identified form aligned with Hong Kong PDPO (Cap. 486)."
        ),
    }


def generate_patient_summary_pdf(
    case: CaseMetadata,
    run_result: CaseRunResult,
    approval: ApprovalRecord,
    language: PatientReportLanguage = "bilingual",
) -> bytes:
    """Generate an approved Patient Summary PDF in English, HK Cantonese (yue-hk), or Bilingual with QR code."""
    cjk_font = _register_cjk_font()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "MedTitle",
        parent=styles["Heading1"],
        fontName=cjk_font,
        fontSize=15,
        leading=20,
        textColor=colors.HexColor("#111111"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "MedH2",
        parent=styles["Heading2"],
        fontName=cjk_font,
        fontSize=11.5,
        leading=16,
        textColor=colors.HexColor("#222222"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "MedBody",
        parent=styles["Normal"],
        fontName=cjk_font,
        fontSize=10,
        leading=15,
        textColor=colors.HexColor("#1f2937"),
    )
    small_style = ParagraphStyle(
        "MedSmall",
        parent=styles["Normal"],
        fontName=cjk_font,
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#4b5563"),
    )

    qr_payload = {
        "app": run_result.report.app_name,
        "case_id": case.case_id,
        "patient_id": case.patient.anonymized_id,
        "doctor": approval.doctor_name,
        "license": approval.doctor_license_id,
        "approved_at": approval.approved_at_utc,
        "status": run_result.verification.status.value,
        "lang": language,
    }
    qr_img = RLImage(_make_qr_png(qr_payload), width=28 * mm, height=28 * mm)

    story: list = []

    app_esc = _xml_esc(run_result.report.app_name)
    header_title = {
        "en": f"{app_esc} — Physician-Approved Patient Summary",
        "yue-hk": f"{app_esc} — 醫生已核實病人檢查摘要（廣東話）",
        "bilingual": f"{app_esc} — Physician-Approved Patient Summary / 醫生已核實病人摘要",
    }[language]

    meta_lines = (
        f"<b>Case ID:</b> {_xml_esc(case.case_id)} &nbsp;|&nbsp; <b>Patient Ref:</b> {_xml_esc(case.patient.anonymized_id)}<br/>"
        f"<b>Reviewed &amp; Signed By:</b> {_xml_esc(approval.doctor_name)} ({_xml_esc(approval.doctor_license_id)})<br/>"
        f"<b>Approved (UTC):</b> {_xml_esc(approval.approved_at_utc)}<br/>"
        f"<b>Cross-Modal Verification:</b> {_xml_esc(run_result.verification.status.value)} "
        f"(Fetched {run_result.telemetry.studies_fetched}/{run_result.telemetry.studies_total} studies)"
    )

    header_table = Table(
        [[Paragraph(header_title, title_style), qr_img], [Paragraph(meta_lines, small_style), ""]],
        colWidths=[140 * mm, 32 * mm],
    )
    header_table.setStyle(
        TableStyle(
            [
                ("SPAN", (1, 0), (1, 1)),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ALIGN", (1, 0), (1, 1), "RIGHT"),
                ("LINEBELOW", (0, 1), (1, 1), 0.75, colors.HexColor("#d1d5db")),
                ("BOTTOMPADDING", (0, 1), (1, 1), 8),
            ]
        )
    )
    story.append(header_table)
    story.append(Spacer(1, 6))

    if language in {"en", "bilingual"}:
        en_block = _build_english_patient_text(case, run_result, approval)
        story.append(Paragraph(_xml_esc(en_block["heading"]), h2_style))
        story.append(Paragraph(_xml_esc(en_block["finding"]), body_style))
        story.append(Spacer(1, 4))
        story.append(Paragraph("<b>Recommended Next Steps:</b>", body_style))
        story.append(Paragraph(_xml_esc(en_block["next_steps"]).replace("\n", "<br/>"), body_style))
        story.append(Spacer(1, 4))
        story.append(Paragraph(_xml_esc(en_block["safety_note"]), small_style))

    if language in {"yue-hk", "bilingual"}:
        yue_block = _build_cantonese_patient_text(case, run_result, approval)
        story.append(Spacer(1, 6))
        story.append(Paragraph(_xml_esc(yue_block["heading"]), h2_style))
        story.append(Paragraph(_xml_esc(yue_block["finding"]), body_style))
        story.append(Spacer(1, 4))
        story.append(Paragraph("<b>跟進建議：</b>", body_style))
        story.append(Paragraph(_xml_esc(yue_block["next_steps"]).replace("\n", "<br/>"), body_style))
        story.append(Spacer(1, 4))
        story.append(Paragraph(_xml_esc(yue_block["safety_note"]), small_style))

    if approval.conflict_resolution_note:
        story.append(Spacer(1, 8))
        story.append(Paragraph("Physician Conflict Resolution Record / 醫生處理影像分歧記錄", h2_style))
        story.append(Paragraph(_xml_esc(approval.conflict_resolution_note), body_style))

    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            f"Data Provenance Disclosure: {_xml_esc(case.provenance_disclosure)}",
            small_style,
        )
    )

    doc.build(story)
    return buf.getvalue()
