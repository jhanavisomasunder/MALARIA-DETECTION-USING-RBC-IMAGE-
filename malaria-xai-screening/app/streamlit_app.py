import os
import sys
import cv2
import numpy as np
import streamlit as st
from PIL import Image

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app.translations import TRANSLATIONS
from app.report_gen import generate_doctor_pdf

TORCH_AVAILABLE = False
YOLO_CLASS = None
load_cell_explainer = None
extract_and_explain_smear = None

try:
    from ultralytics import YOLO as _YOLO
    from src.explain import load_cell_explainer as _load_exp, extract_and_explain_smear as _ext_exp
    YOLO_CLASS = _YOLO
    load_cell_explainer = _load_exp
    extract_and_explain_smear = _ext_exp
    TORCH_AVAILABLE = True
except Exception:
    pass


def apply_lemon_pastel_theme():
    st.markdown(
        """
        <style>
            .stApp {
                background: linear-gradient(180deg, #F8FDEC 0%, #EFF8DC 100%);
                color: #142A18;
            }
            [data-testid="stSidebar"] {
                background-color: #E3F3BF;
                border-right: 1px solid #C2DF8E;
            }
            [data-testid="stSidebar"] label,
            [data-testid="stSidebar"] p,
            [data-testid="stSidebar"] span,
            [data-testid="stWidgetLabel"] p,
            [data-testid="stWidgetLabel"] label,
            [data-testid="stMarkdownContainer"] p,
            [data-testid="stMarkdownContainer"] li,
            [data-testid="stCaptionContainer"],
            .stApp label {
                color: #142A18 !important;
            }
            .hero-card {
                background-color: #FFFFFF;
                border: 1px solid #C2DF8E;
                border-left: 6px solid #689F38;
                border-radius: 14px;
                padding: 18px 22px;
                margin-bottom: 16px;
                box-shadow: 0 2px 8px rgba(76, 115, 38, 0.07);
            }
            .hero-title {
                font-size: 1.85rem;
                font-weight: 700;
                color: #142A18 !important;
                margin: 0 0 4px 0;
            }
            .hero-sub {
                font-size: 0.98rem;
                color: #35543A !important;
                margin: 0;
            }
            [data-testid="stMetric"] {
                background-color: #FFFFFF;
                border: 1px solid #C5E194;
                border-radius: 12px;
                padding: 14px 16px;
                box-shadow: 0 2px 6px rgba(76, 115, 38, 0.06);
            }
            [data-testid="stMetric"] [data-testid="stMetricLabel"],
            [data-testid="stMetric"] [data-testid="stMetricLabel"] *,
            [data-testid="stMetric"] [data-testid="stMetricValue"],
            [data-testid="stMetric"] [data-testid="stMetricValue"] * {
                color: #142A18 !important;
            }
            .evidence-card {
                background-color: #FFFFFF;
                border: 1px solid #CBE69C;
                border-radius: 12px;
                padding: 12px;
                margin-bottom: 10px;
            }
            .evidence-card p, .evidence-card span, .evidence-card strong, .evidence-card div {
                color: #142A18 !important;
            }
            [data-testid="stAlert"],
            [data-testid="stNotification"] {
                background-color: #1B3320 !important;
                color: #F4FCE3 !important;
                border: 1px solid #558B2F !important;
                border-radius: 10px !important;
            }
            [data-testid="stAlert"] p,
            [data-testid="stAlert"] span,
            [data-testid="stAlert"] div,
            [data-testid="stAlert"] a,
            [data-testid="stNotification"] p,
            [data-testid="stNotification"] span,
            [data-testid="stNotification"] div {
                color: #F4FCE3 !important;
            }
            input, textarea {
                color: #F4FCE3 !important;
            }
            [data-testid="stFileUploader"] section {
                background-color: #1E3622 !important;
                border: 1px dashed #8BC34A !important;
                border-radius: 10px !important;
            }
            [data-testid="stFileUploader"] section *,
            [data-testid="stFileUploader"] small {
                color: #F1F8E9 !important;
            }
            .stButton > button, .stDownloadButton > button {
                background-color: #558B2F !important;
                color: #FFFFFF !important;
                border: none;
                border-radius: 8px;
                font-weight: 600;
            }
            .stButton > button *, .stDownloadButton > button * {
                color: #FFFFFF !important;
            }
            .stButton > button:hover, .stDownloadButton > button:hover {
                background-color: #3E6B20 !important;
                color: #FFFFFF !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def describe_box_location(box, w_img: int, h_img: int) -> str:
    x1, y1, x2, y2 = [int(v) for v in box]
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    v_pos = "Top" if cy < h_img * 0.36 else ("Bottom" if cy > h_img * 0.64 else "Middle")
    h_pos = "Left" if cx < w_img * 0.36 else ("Right" if cx > w_img * 0.64 else "Center")
    region = "Center" if (v_pos == "Middle" and h_pos == "Center") else f"{v_pos}-{h_pos}"
    return f"{region} at ({x1}, {y1}) to ({x2}, {y2})"


def validate_blood_smear_image(pil_img: Image.Image):
    """
    Strictly validates blood smear cell images and rejects blurry/out-of-focus photos,
    documents/tables, flat graphics, and dark non-smear scans.
    Returns (is_valid: bool, reason: str, is_blur: bool).
    """
    rgb = np.array(pil_img.convert("RGB"))
    h, w, _ = rgb.shape

    if min(h, w) < 64:
        return False, "Image resolution is too small for blood smear screening (minimum 64x64 px). Please give a clearer image or re-take the image.", False

    # Reject blurry / out-of-focus images using Laplacian sharpness and Sobel gradient energy
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_energy = float(np.mean(np.sqrt(gx * gx + gy * gy)))

    if lap_var < 120.0 or grad_energy < 8.5:
        return (
            False,
            f"Image is blurry or out of focus (sharpness score {lap_var:.1f}). Please give a clearer image or re-take the image.",
            True,
        )

    bright_white_ratio = float(np.mean((rgb[:, :, 0] > 235) & (rgb[:, :, 1] > 235) & (rgb[:, :, 2] > 235)))
    if bright_white_ratio > 0.45:
        return False, "Image has too much white background typical of a document, marksheet, or report rather than a blood smear.", False

    edges = cv2.Canny(gray, 60, 160)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
    h_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horiz_kernel)
    v_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vert_kernel)
    line_ratio = float(np.mean((h_lines > 0) | (v_lines > 0)))
    if line_ratio > 0.015:
        return False, "Straight horizontal/vertical table or document lines detected. Please upload a microscope blood cell image.", False

    small = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
    unique_colors = len(np.unique(small.reshape(-1, 3), axis=0))
    if unique_colors < 220:
        return False, f"Image resembles a flat graphic or icon ({unique_colors} colors), not a blood smear.", False

    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    stain_mask = (r > g * 0.90) & (np.mean(rgb, axis=2) > 30) & (np.mean(rgb, axis=2) < 235)
    stain_ratio = float(np.mean(stain_mask))
    if stain_ratio < 0.25:
        return False, "Color profile does not match a Giemsa or Wright stained blood cell smear.", False

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    if float(np.mean(hsv[:, :, 2] < 25)) > 0.55:
        return False, "Dark masked background detected. Only bright-field blood smear images are accepted.", False

    cell_boxes = fallback_cell_boxes(pil_img, max_boxes=250)
    if len(cell_boxes) < 2:
        return False, "No round or oval red blood cell candidates detected in the image. Please give a clearer image or re-take the image.", False

    return True, "Verified blood smear cell image.", False


def fallback_cell_boxes(pil_img: Image.Image, max_boxes: int = 250):
    rgb = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 150 <= area <= 20000:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / max(h, 1)
            perimeter = cv2.arcLength(cnt, True)
            circularity = (4.0 * np.pi * area) / max(perimeter * perimeter, 1e-5)
            if 0.60 <= aspect <= 1.60 and circularity >= 0.38:
                boxes.append([x, y, x + w, y + h])

    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return boxes[:max_boxes]


def fallback_cell_evidence(smear_pil: Image.Image, boxes: list):
    rgb = np.array(smear_pil.convert("RGB"))
    h_img, w_img, _ = rgb.shape
    scored_cells = []

    for box in boxes:
        x1, y1, x2, y2 = [max(0, int(v)) for v in box]
        x2 = min(w_img, max(x1 + 1, x2))
        y2 = min(h_img, max(y1 + 1, y2))
        crop = rgb[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        crop_resized = cv2.resize(crop, (128, 128))
        gray = cv2.cvtColor(crop_resized, cv2.COLOR_RGB2GRAY).astype(np.float32)

        cell_med = float(np.median(gray))
        strong_inclusion_mask = gray < (cell_med - 34.0)
        inclusion_ratio = float(np.mean(strong_inclusion_mask))

        r = crop_resized[:, :, 0].astype(np.float32)
        g = crop_resized[:, :, 1].astype(np.float32)
        b = crop_resized[:, :, 2].astype(np.float32)
        chromatin_mask = strong_inclusion_mask & (b > g * 1.03) & (gray < 165)
        chromatin_ratio = float(np.mean(chromatin_mask))

        raw_score = 0.60 * np.clip(inclusion_ratio * 8.0, 0.0, 1.0) + 0.40 * np.clip(chromatin_ratio * 10.0, 0.0, 1.0)
        score = float(np.clip(raw_score, 0.02, 0.99))

        anomaly_map = np.clip((cell_med - gray) / 65.0, 0.0, 1.0)
        heatmap_u8 = (anomaly_map * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(crop_resized, 0.55, heatmap_rgb, 0.45, 0)

        scored_cells.append({
            "box": [x1, y1, x2, y2],
            "location_label": describe_box_location([x1, y1, x2, y2], w_img, h_img),
            "conf": score,
            "orig_pil": Image.fromarray(crop_resized),
            "gradcam_pil": Image.fromarray(overlay),
        })

    scored_cells.sort(key=lambda c: c["conf"], reverse=True)
    return scored_cells


def evaluate_malaria_findings(infected_rbc: int, parasitemia: float, top_conf: float, low_coverage: bool):
    top_pct = float(np.clip(top_conf * 100.0, 0.0, 100.0))

    if infected_rbc > 0:
        burden_boost = min(parasitemia * 2.5, 45.0)
        risk_pct = float(np.clip(max(top_pct * 0.85, top_pct * 0.55 + burden_boost, 35.0), 35.0, 99.0))
        if parasitemia < 5.0 or infected_rbc <= 2:
            stage_label = "Early Stage (Low Parasitemia)"
            guidance = "Malaria is present in an early stage with sparse flagged cells. Confirm promptly with RDT and microscopy."
        else:
            stage_label = "Elevated Burden"
            guidance = "Malaria is present with multiple flagged cells. Refer immediately for RDT or microscopy confirmation and treatment."
        return True, "Malaria is present.", stage_label, risk_pct, guidance

    if low_coverage:
        risk_pct = float(np.clip(max(top_pct * 0.4, 15.0), 15.0, 35.0))
        return (
            False,
            "Malaria is not present in the detected cells, but cell coverage is low.",
            "Low Cell Coverage",
            risk_pct,
            "Fewer than 25 red blood cells were segmented. Capture more smear fields or confirm with RDT or microscopy.",
        )

    risk_pct = float(np.clip(top_pct * 0.35, 1.0, 18.0))
    return (
        False,
        "Malaria is not present.",
        "Negative (No Flagged Cells)",
        risk_pct,
        "Malaria is not present in the analyzed blood cells. Follow up clinically if symptoms persist.",
    )


@st.cache_resource
def get_explainer():
    if not TORCH_AVAILABLE or load_cell_explainer is None:
        return None
    weights = os.path.join(ROOT_DIR, "models", "cell_explainer.pth")
    return load_cell_explainer(weights_path=weights if os.path.exists(weights) else None, device="cpu")


@st.cache_resource
def get_yolo_detector():
    if not TORCH_AVAILABLE or YOLO_CLASS is None:
        return None
    best_pt = os.path.join(ROOT_DIR, "models", "best.pt")
    if os.path.exists(best_pt):
        return YOLO_CLASS(best_pt)
    return None


def analyze_single_field(smear_pil: Image.Image, explainer, detector, conf_threshold: float):
    w_img, h_img = smear_pil.size
    if detector is not None:
        results = detector(smear_pil, verbose=False)[0]
        boxes = results.boxes.xyxy.cpu().numpy().tolist() if results.boxes is not None else []
    else:
        boxes = fallback_cell_boxes(smear_pil, max_boxes=250)

    if TORCH_AVAILABLE and explainer is not None and extract_and_explain_smear is not None:
        scored_cells = extract_and_explain_smear(smear_pil, boxes, explainer, device="cpu")
        for c in scored_cells:
            c["location_label"] = describe_box_location(c["box"], w_img, h_img)
        scored_cells = sorted(scored_cells, key=lambda c: c.get("conf", 0.0), reverse=True)
    else:
        scored_cells = fallback_cell_evidence(smear_pil, boxes)

    total_cells = len(boxes)
    suspicious_cells = [c for c in scored_cells if c["conf"] >= conf_threshold]
    flagged_count = len(suspicious_cells)
    parasitemia = (flagged_count / max(total_cells, 1)) * 100.0 if total_cells > 0 else 0.0
    low_coverage = total_cells < 25

    return {
        "total_cells": total_cells,
        "suspicious_cells": suspicious_cells,
        "scored_cells": scored_cells,
        "flagged_count": flagged_count,
        "parasitemia": parasitemia,
        "low_coverage": low_coverage,
    }


def main():
    st.set_page_config(page_title="Malaria XAI Screening", layout="wide")
    apply_lemon_pastel_theme()

    lang = st.sidebar.selectbox("🌐 Language / ಭಾಷೆ / भाषा", list(TRANSLATIONS.keys()))
    conf_threshold = st.sidebar.slider("Suspicion Threshold (%)", min_value=25, max_value=90, value=55, step=5) / 100.0
    show_boxes_overlay = st.sidebar.checkbox("Show Detected Cell Boxes", value=True)

    t = TRANSLATIONS[lang]

    st.markdown(
        f"""
        <div class="hero-card">
            <p class="hero-title">{t["title"]}</p>
            <p class="hero-sub">{t["subtitle"]}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not TORCH_AVAILABLE:
        st.info("Running in OpenCV cell candidate and heatmap preview mode. All detected cells are scored and localized.")

    col1, col2, col3 = st.columns([1.2, 1.2, 1.6])
    with col1:
        patient_id = st.text_input(t["patient_id"], value="PHC-001")
    with col2:
        age_gender = st.text_input(t["age_gender"], value="28 / F")
    with col3:
        phc_center = st.text_input("PHC / Village Camp", value="Rural PHC Unit")

    uploaded_files = st.file_uploader(
        f"{t['upload_label']} (Upload 1 or more clear fields of view)",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        explainer = get_explainer()
        detector = get_yolo_detector()

        valid_fields = []
        for f in uploaded_files:
            pil_img = Image.open(f).convert("RGB")
            is_valid, reason, is_blur = validate_blood_smear_image(pil_img)
            if not is_valid:
                if is_blur:
                    st.error(f"Rejected '{f.name}': Please give a clearer image or re-take the image. ({reason})")
                else:
                    st.error(f"Rejected '{f.name}': {reason}")
            else:
                with st.spinner(f"Scoring and localizing cells in {f.name}..."):
                    res = analyze_single_field(pil_img, explainer, detector, conf_threshold)
                res["filename"] = f.name
                res["pil_img"] = pil_img
                valid_fields.append(res)

        if not valid_fields:
            st.warning("No clear, valid blood smear cell images were accepted. Please give a clearer image or re-take the image.")
            return

        total_rbc_all = sum(fld["total_cells"] for fld in valid_fields)
        all_suspicious = []
        all_scored = []
        for fld in valid_fields:
            for c in fld["suspicious_cells"]:
                c_copy = dict(c)
                c_copy["field"] = fld["filename"]
                all_suspicious.append(c_copy)
            for c in fld["scored_cells"]:
                c_copy = dict(c)
                c_copy["field"] = fld["filename"]
                all_scored.append(c_copy)

        all_suspicious.sort(key=lambda x: x["conf"], reverse=True)
        all_scored.sort(key=lambda x: x["conf"], reverse=True)

        infected_rbc_all = len(all_suspicious)
        overall_parasitemia = (infected_rbc_all / max(total_rbc_all, 1)) * 100.0
        any_low_coverage = any(fld["low_coverage"] for fld in valid_fields)
        top_conf = all_scored[0]["conf"] if all_scored else 0.0

        malaria_present, presence_statement, stage_label, risk_pct, guidance = evaluate_malaria_findings(
            infected_rbc=infected_rbc_all,
            parasitemia=overall_parasitemia,
            top_conf=top_conf,
            low_coverage=any_low_coverage,
        )

        location_lines = [
            f"{c.get('field', 'smear')} - {c.get('location_label', 'Region')} ({c['conf'] * 100:.1f}%)"
            for c in all_suspicious
        ]

        if any_low_coverage:
            st.warning(
                f"Low Cell Coverage Notice: Fewer than 25 red blood cells were detected in at least one field ({total_rbc_all} total RBCs across {len(valid_fields)} field(s)). "
                "Please give a clearer image or re-take the image across more smear fields."
            )

        if malaria_present:
            st.warning(f"{presence_statement} Stage: **{stage_label}**. Risk: **{risk_pct:.1f}%**. {guidance}")
            st.markdown("**Detected Malaria Locations:**")
            for loc in location_lines[:8]:
                st.write(f"- {loc}")
        else:
            st.success(f"{presence_statement} Stage: **{stage_label}**. Risk: **{risk_pct:.1f}%**. {guidance}")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Malaria Presence", "PRESENT" if malaria_present else "NOT PRESENT")
        m2.metric("Malaria Risk (%)", f"{risk_pct:.1f}%")
        m3.metric(t["total_cells"], total_rbc_all)
        m4.metric(t["infected_cells"], infected_rbc_all)
        m5.metric(t["parasitemia"], f"{overall_parasitemia:.2f}%")

        for fld in valid_fields:
            display_np = np.array(fld["pil_img"].copy())
            suspicious_boxes = {tuple(c["box"]) for c in fld["suspicious_cells"]}
            if show_boxes_overlay:
                for cell in fld["scored_cells"]:
                    x1, y1, x2, y2 = cell["box"]
                    flagged = tuple(cell["box"]) in suspicious_boxes
                    color = (211, 47, 47) if flagged else (76, 175, 80)
                    cv2.rectangle(display_np, (x1, y1), (x2, y2), color, 2)

            cov_tag = " [Low Coverage under 25 cells]" if fld["low_coverage"] else ""
            st.image(
                display_np,
                caption=f"{fld['filename']} - RBCs: {fld['total_cells']} | Flagged: {fld['flagged_count']}{cov_tag}",
                use_container_width=True,
            )

        st.subheader(f"{t['visual_header']} (Flagged Locations First)")
        evidence_to_show = all_suspicious if all_suspicious else all_scored[:4]
        for idx, cell in enumerate(evidence_to_show[:4]):
            st.markdown('<div class="evidence-card">', unsafe_allow_html=True)
            c_orig, c_cam, c_info = st.columns([1, 1, 2.5])
            c_orig.image(cell["orig_pil"], caption=f"#{idx+1} Original", use_container_width=True)
            c_cam.image(cell["gradcam_pil"], caption=f"#{idx+1} Grad-CAM", use_container_width=True)
            short_field = cell.get("field", "smear")
            if len(short_field) > 22:
                short_field = short_field[:19] + "..."
            with c_info:
                st.write(f"**Rank #{idx + 1}** - Field: `{short_field}`")
                st.write(f"**Location:** {cell.get('location_label', 'Smear Region')}")
                st.write(f"**Suspicion Score:** {cell['conf'] * 100:.1f}%")
                st.write(
                    "Finding: **Malaria is present in this cell region.**"
                    if cell["conf"] >= conf_threshold
                    else "Finding: **Malaria is not flagged in this cell.**"
                )
            st.markdown("</div>", unsafe_allow_html=True)

        pdf_bytes = generate_doctor_pdf(
            patient_id=f"{patient_id} ({phc_center}) [{len(valid_fields)} field(s)]",
            age_gender=age_gender,
            phc_worker_lang=lang,
            metrics={
                "total_rbc": total_rbc_all,
                "infected_rbc": infected_rbc_all,
                "parasitemia": overall_parasitemia,
                "risk_pct": risk_pct,
                "presence_statement": presence_statement,
                "stage_label": stage_label,
                "status": guidance,
                "locations": location_lines,
            },
            cell_evidence_list=evidence_to_show[:2],
        )

        st.download_button(
            label=f"📄 {t['download_pdf']}",
            data=pdf_bytes,
            file_name=f"Malaria_XAI_Report_{patient_id}.pdf",
            mime="application/pdf",
        )

        st.caption(t["disclaimer"])


if __name__ == "__main__":
    main()
