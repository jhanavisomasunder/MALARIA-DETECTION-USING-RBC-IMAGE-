import io
from datetime import datetime
from fpdf import FPDF


def _safe_latin1(text: str) -> str:
    if not text:
        return ""
    cleaned = text.replace("?", ".")
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def _pil_to_bytesio(pil_img) -> io.BytesIO:
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="PNG")
    buf.seek(0)
    return buf


def generate_doctor_pdf(
    patient_id: str,
    age_gender: str,
    phc_worker_lang: str,
    metrics: dict,
    cell_evidence_list: list,
) -> bytes:
    """
    Generates a 1-page physician diagnostic summary PDF and returns raw PDF bytes.
    Uses in-memory BytesIO buffers to avoid Windows temporary file PermissionError.
    """
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(left=12, top=12, right=12)
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()

    usable_w = 210 - 24  # 186 mm on A4 with 12 mm left/right margins

    # Header bar
    pdf.set_fill_color(24, 58, 90)
    pdf.rect(0, 0, 210, 24, style="F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_xy(12, 7)
    pdf.cell(usable_w, 10, "MALARIA BLOOD SMEAR XAI - DIAGNOSTIC TRIAGE REPORT", ln=True)

    pdf.set_text_color(30, 30, 30)
    pdf.set_xy(12, 30)

    # Patient & screening metadata
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(usable_w, 6, "Patient and Screening Metadata", ln=True)
    pdf.set_font("Helvetica", "", 10)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    pdf.set_x(12)
    pdf.cell(93, 6, _safe_latin1(f"Patient ID: {patient_id}"), border=0)
    pdf.cell(93, 6, _safe_latin1(f"Generated: {timestamp}"), ln=True)
    pdf.set_x(12)
    pdf.cell(93, 6, _safe_latin1(f"Age / Gender: {age_gender}"), border=0)
    pdf.cell(93, 6, _safe_latin1(f"PHC Interface Lang: {phc_worker_lang}"), ln=True)
    pdf.ln(3)

    # Quantitative parasitemia & risk summary
    total_rbc = metrics.get("total_rbc", 0)
    infected_rbc = metrics.get("infected_rbc", 0)
    parasitemia = metrics.get("parasitemia", 0.0)
    risk_pct = metrics.get("risk_pct", 0.0)
    presence_statement = metrics.get("presence_statement", "Malaria is not present.")
    stage_label = metrics.get("stage_label", "Not Detected")
    guidance = metrics.get("status", "No malaria detected in analyzed blood cells.")
    locations = metrics.get("locations", [])

    pdf.set_x(12)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(usable_w, 6, "Screening Metrics and Risk Assessment", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(12)
    pdf.cell(46, 7, f"Total RBCs: {total_rbc}", border=1)
    pdf.cell(46, 7, f"Flagged Cells: {infected_rbc}", border=1)
    pdf.cell(47, 7, f"Parasitemia: {parasitemia:.2f}%", border=1)
    pdf.cell(47, 7, f"Malaria Risk: {risk_pct:.1f}%", border=1, ln=True)
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 10)
    pdf.set_x(12)
    pdf.multi_cell(usable_w, 6, _safe_latin1(f"Finding: {presence_statement} Stage: {stage_label}."))
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_x(12)
    pdf.multi_cell(usable_w, 5.5, _safe_latin1(f"Guidance: {guidance}"))
    pdf.ln(2)

    # Malaria location coordinates section
    pdf.set_x(12)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(usable_w, 6, "Malaria Location Coordinates in Smear", ln=True)
    pdf.set_font("Helvetica", "", 9)
    if locations:
        for loc in locations[:5]:
            pdf.set_x(12)
            pdf.multi_cell(usable_w, 5, _safe_latin1(f"- {loc}"))
    else:
        pdf.set_x(12)
        pdf.multi_cell(usable_w, 5, "No malaria-affected cell locations identified. Malaria is not present.")
    pdf.ln(2)

    # Visual cell evidence
    pdf.set_x(12)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(usable_w, 6, "Candidate Cell Evidence (Original vs. Grad-CAM)", ln=True)
    pdf.ln(2)

    for idx, cell in enumerate((cell_evidence_list or [])[:2]):
        conf_pct = cell.get("conf", 0.0) * 100.0
        orig_img = cell.get("orig_pil")
        cam_img = cell.get("gradcam_pil")
        loc_text = cell.get("location_label", "Smear Region")

        if pdf.get_y() > 235:
            break

        pdf.set_x(12)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(usable_w, 5, _safe_latin1(f"Cell #{idx + 1} - Score: {conf_pct:.1f}% - Location: {loc_text}"), ln=True)
        img_y = pdf.get_y()

        if orig_img is not None:
            pdf.image(_pil_to_bytesio(orig_img), x=15, y=img_y, w=25, h=25, type="PNG")
        if cam_img is not None:
            pdf.image(_pil_to_bytesio(cam_img), x=45, y=img_y, w=25, h=25, type="PNG")

        pdf.set_xy(76, img_y + 4)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.multi_cell(120, 4.5, "Left: Cropped cell.\nRight: Grad-CAM heatmap highlighting internal region of interest.")
        pdf.set_xy(12, img_y + 29)

    pdf.ln(3)
    pdf.set_x(12)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(90, 90, 90)
    pdf.multi_cell(
        usable_w,
        4.5,
        "Clinical Disclaimer: Decision-support screening prototype only. Final malaria diagnosis requires confirmation by a qualified clinician, rapid diagnostic test (RDT), or microscopy.",
    )

    out = pdf.output()
    if isinstance(out, (bytes, bytearray)):
        return bytes(out)
    buf = io.BytesIO()
    buf.write(out.encode("latin-1"))
    return buf.getvalue()
