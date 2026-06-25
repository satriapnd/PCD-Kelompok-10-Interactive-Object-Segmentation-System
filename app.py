"""
=================================================================
  Segmentasi Objek Interaktif Berbasis Ruang Warna HSV
  Kelompok 10 - Pengolahan Citra Digital
  Universitas Jenderal Soedirman 2026
=================================================================
Jalankan:
    streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
    HAS_IMAGE_COORDS = True
except ImportError:
    HAS_IMAGE_COORDS = False

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="HSV Segmentasi — Kelompok 10",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&family=JetBrains+Mono:wght@400;500&display=swap');

    /* ── Reset & Base ── */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .block-container {
        padding: 0 !important;
        max-width: 100% !important;
    }
    [data-testid="stAppViewContainer"] {
        background: #0f1117;
    }
    [data-testid="stHeader"] { display: none; }
    [data-testid="stSidebar"] { display: none; }
    section[data-testid="stMain"] > div { padding: 0 !important; }

    /* ── App Shell ── */
    .app-nav {
        background: #0f1117;
        border-bottom: 1px solid #1e2130;
        padding: 0 2.5rem;
        height: 60px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        position: sticky;
        top: 0;
        z-index: 100;
    }
    .nav-brand {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .nav-logo {
        width: 32px; height: 32px;
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        border-radius: 8px;
        display: flex; align-items: center; justify-content: center;
        font-size: 16px; font-weight: 700; color: white;
    }
    .nav-title {
        font-size: 0.9rem; font-weight: 600; color: #e2e8f0;
        letter-spacing: -0.01em;
    }
    .nav-sub {
        font-size: 0.72rem; color: #475569; font-weight: 400;
    }
    .nav-badge {
        background: #1e2130; border: 1px solid #2d3348;
        border-radius: 20px; padding: 4px 12px;
        font-size: 0.72rem; color: #94a3b8; font-weight: 500;
        letter-spacing: 0.02em;
    }

    /* ── Main Layout ── */
    .app-body {
        display: grid;
        grid-template-columns: 340px 1fr;
        min-height: calc(100vh - 60px);
    }

    /* ── Sidebar Panel ── */
    .sidebar-panel {
        background: #0f1117;
        border-right: 1px solid #1e2130;
        padding: 1.5rem;
        overflow-y: auto;
    }
    .panel-section {
        margin-bottom: 1.5rem;
    }
    .panel-section-title {
        font-size: 0.68rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        margin-bottom: 0.75rem;
        padding-bottom: 6px;
        border-bottom: 1px solid #1e2130;
    }

    /* ── Upload Zone ── */
    .upload-zone {
        border: 1.5px dashed #2d3348;
        border-radius: 12px;
        padding: 2rem 1rem;
        text-align: center;
        background: #131720;
        transition: border-color 0.2s;
        cursor: pointer;
    }
    .upload-zone:hover { border-color: #6366f1; }
    .upload-icon { font-size: 2rem; margin-bottom: 0.5rem; }
    .upload-title { font-size: 0.85rem; font-weight: 600; color: #e2e8f0; }
    .upload-sub { font-size: 0.72rem; color: #475569; margin-top: 4px; }

    /* ── Streamlit widget overrides ── */
    [data-testid="stFileUploader"] {
        border: none !important;
        background: transparent !important;
    }
    [data-testid="stFileUploader"] > div {
        background: #131720 !important;
        border: 1.5px dashed #2d3348 !important;
        border-radius: 12px !important;
        padding: 1.5rem !important;
    }
    [data-testid="stFileUploader"] > div:hover {
        border-color: #6366f1 !important;
    }
    [data-testid="stFileUploader"] label {
        color: #94a3b8 !important;
        font-size: 0.82rem !important;
    }

    /* Number inputs */
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input {
        background: #131720 !important;
        border: 1px solid #2d3348 !important;
        border-radius: 8px !important;
        color: #e2e8f0 !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.82rem !important;
    }
    [data-testid="stNumberInput"] input:focus,
    [data-testid="stTextInput"] input:focus {
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.15) !important;
    }

    /* Sliders */
    [data-testid="stSlider"] [data-testid="stMarkdownContainer"] p {
        color: #94a3b8 !important;
        font-size: 0.8rem !important;
    }
    [data-testid="stSlider"] > div > div > div {
        background: #6366f1 !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        padding: 0.55rem 1rem !important;
        width: 100% !important;
        transition: opacity 0.2s, transform 0.1s !important;
        letter-spacing: 0.01em;
    }
    .stButton > button:hover {
        opacity: 0.92 !important;
        transform: translateY(-1px) !important;
    }
    .stButton > button:active { transform: translateY(0) !important; }
    .stButton > button:disabled {
        background: #1e2130 !important;
        color: #475569 !important;
        cursor: not-allowed !important;
        transform: none !important;
    }
    button[kind="secondary"] {
        background: #1e2130 !important;
        color: #94a3b8 !important;
        border: 1px solid #2d3348 !important;
    }

    /* Radio */
    [data-testid="stRadio"] label {
        color: #94a3b8 !important;
        font-size: 0.82rem !important;
    }
    [data-testid="stRadio"] [data-testid="stMarkdownContainer"] p {
        color: #94a3b8 !important;
        font-size: 0.78rem !important;
    }

    /* Checkbox */
    [data-testid="stCheckbox"] label {
        color: #94a3b8 !important;
        font-size: 0.82rem !important;
    }

    /* Tabs */
    [data-testid="stTabs"] [data-testid="stMarkdownContainer"] {
        color: #94a3b8 !important;
    }
    button[data-baseweb="tab"] {
        background: transparent !important;
        color: #475569 !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        border: none !important;
        padding: 0.6rem 1.2rem !important;
        border-radius: 8px !important;
    }
    button[data-baseweb="tab"]:hover { color: #94a3b8 !important; }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #e2e8f0 !important;
        background: #1e2130 !important;
    }
    [data-testid="stTabPanel"] {
        padding: 1.5rem 0 !important;
    }

    /* Labels */
    [data-testid="stWidgetLabel"] p,
    label[data-testid="stWidgetLabel"] {
        color: #94a3b8 !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.05em !important;
    }

    /* Info/success/spinner */
    [data-testid="stInfo"] {
        background: #131720 !important;
        border: 1px solid #2d3348 !important;
        border-radius: 10px !important;
        color: #94a3b8 !important;
        font-size: 0.82rem !important;
    }
    [data-testid="stSuccess"] {
        background: rgba(16, 185, 129, 0.1) !important;
        border: 1px solid rgba(16, 185, 129, 0.3) !important;
        border-radius: 10px !important;
        color: #6ee7b7 !important;
        font-size: 0.82rem !important;
    }

    /* Images */
    div[data-testid="stImage"] img {
        border-radius: 10px !important;
        border: 1px solid #1e2130;
    }

    /* Download button */
    [data-testid="stDownloadButton"] > button {
        background: #1e2130 !important;
        color: #94a3b8 !important;
        border: 1px solid #2d3348 !important;
        border-radius: 10px !important;
    }
    [data-testid="stDownloadButton"] > button:hover {
        background: #252b3b !important;
        color: #e2e8f0 !important;
        transform: translateY(-1px) !important;
    }

    /* Caption */
    [data-testid="caption"] {
        color: #475569 !important;
        font-size: 0.72rem !important;
    }

    /* Divider */
    hr { border-color: #1e2130 !important; }

    /* Markdown text */
    .stMarkdown p {
        color: #94a3b8;
        font-size: 0.82rem;
    }
    .stMarkdown strong { color: #e2e8f0; }

    /* Selectbox */
    [data-testid="stSelectbox"] > div > div {
        background: #131720 !important;
        border: 1px solid #2d3348 !important;
        border-radius: 8px !important;
        color: #e2e8f0 !important;
    }

    /* Expand padding for main content area */
    [data-testid="stVerticalBlock"] > div:first-child {
        padding: 0;
    }

    /* ── Custom Components ── */
    .hsv-preview-row {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 8px 12px;
        background: #131720;
        border: 1px solid #1e2130;
        border-radius: 10px;
        margin: 6px 0;
    }
    .hsv-swatch {
        width: 28px; height: 28px;
        border-radius: 6px;
        flex-shrink: 0;
        border: 1px solid rgba(255,255,255,0.1);
    }
    .hsv-values {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #94a3b8;
        line-height: 1.5;
    }
    .hsv-label {
        font-size: 0.7rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-left: auto;
    }

    .info-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(99, 102, 241, 0.12);
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 8px;
        padding: 6px 10px;
        font-size: 0.75rem;
        color: #818cf8;
        margin: 6px 0;
        line-height: 1.4;
    }
    .info-pill.warning {
        background: rgba(245, 158, 11, 0.1);
        border-color: rgba(245, 158, 11, 0.25);
        color: #fbbf24;
    }

    .metric-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
        margin: 1rem 0;
    }
    .metric-card {
        background: #131720;
        border: 1px solid #1e2130;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    .metric-card-label {
        font-size: 0.68rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin-bottom: 6px;
    }
    .metric-card-value {
        font-size: 1.75rem;
        font-weight: 700;
        line-height: 1;
        margin-bottom: 4px;
    }
    .metric-card-desc {
        font-size: 0.68rem;
        color: #475569;
    }
    .metric-good  { color: #34d399; }
    .metric-ok    { color: #fbbf24; }
    .metric-bad   { color: #f87171; }

    .hero-empty {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        min-height: 65vh;
        text-align: center;
        gap: 1rem;
    }
    .hero-icon {
        font-size: 3.5rem;
        opacity: 0.3;
    }
    .hero-title {
        font-size: 1.25rem;
        font-weight: 600;
        color: #e2e8f0;
        opacity: 0.5;
    }
    .hero-sub {
        font-size: 0.85rem;
        color: #475569;
        max-width: 320px;
    }

    .results-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 16px;
    }
    .result-item-label {
        font-size: 0.68rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin-bottom: 8px;
    }

    .step-label {
        font-size: 0.75rem;
        font-weight: 600;
        color: #6366f1;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .step-dot {
        width: 6px; height: 6px;
        background: #6366f1;
        border-radius: 50%;
    }

    .param-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 5px 0;
        border-bottom: 1px solid #1a1f2e;
    }
    .param-key { font-size: 0.75rem; color: #475569; }
    .param-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem; color: #818cf8;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# FUNGSI INTI
# ─────────────────────────────────────────────

def pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def sample_hsv_from_pixel(bgr_img: np.ndarray, x: int, y: int, radius: int = 5):
    h, w = bgr_img.shape[:2]
    x1, x2 = max(0, x - radius), min(w, x + radius)
    y1, y2 = max(0, y - radius), min(h, y + radius)
    patch = bgr_img[y1:y2, x1:x2]
    hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    return hsv_patch.mean(axis=0)


def build_hsv_mask(hsv: np.ndarray, H, S, V,
                   h_tol: int, s_tol: int, v_tol: int) -> np.ndarray:
    h_lo = int(H) - h_tol
    h_hi = int(H) + h_tol
    s_lo = max(0, int(S) - s_tol)
    s_hi = min(255, int(S) + s_tol)
    v_lo = max(0, int(V) - v_tol)
    v_hi = min(255, int(V) + v_tol)

    if h_lo < 0:
        m1 = cv2.inRange(hsv, (h_lo + 180, s_lo, v_lo), (179, s_hi, v_hi))
        m2 = cv2.inRange(hsv, (0, s_lo, v_lo), (h_hi, s_hi, v_hi))
        return cv2.bitwise_or(m1, m2)
    elif h_hi > 179:
        m1 = cv2.inRange(hsv, (h_lo, s_lo, v_lo), (179, s_hi, v_hi))
        m2 = cv2.inRange(hsv, (0, s_lo, v_lo), (h_hi - 180, s_hi, v_hi))
        return cv2.bitwise_or(m1, m2)
    else:
        return cv2.inRange(hsv, (h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi))


def segment_hsv(bgr_img, sampled_hsv, h_tol, s_tol, v_tol,
                erode_iter, dilate_iter, kernel_size, mode="objek"):
    H, S, V = sampled_hsv
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    raw_mask = build_hsv_mask(hsv, H, S, V, h_tol, s_tol, v_tol)

    if mode == "background":
        mask = cv2.bitwise_not(raw_mask)
    else:
        mask = raw_mask

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    if erode_iter > 0:
        mask = cv2.erode(mask, kernel, iterations=erode_iter)
    if dilate_iter > 0:
        mask = cv2.dilate(mask, kernel, iterations=dilate_iter)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = int(areas.argmax()) + 1
        clean_mask = np.uint8(labels == largest) * 255
    else:
        clean_mask = mask

    result = bgr_img.copy()
    result[clean_mask == 0] = [0, 0, 0]
    return clean_mask, result


def compute_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict:
    pred = (pred_mask > 127).astype(bool)
    gt   = (gt_mask   > 127).astype(bool)
    total = pred.size
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    tn = np.logical_and(~pred, ~gt).sum()
    pa   = (tp + tn) / total
    iou  = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return {"PA": pa, "IoU": iou, "Dice": dice,
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


def make_hsv_histogram(bgr_img: np.ndarray, sampled_hsv=None) -> plt.Figure:
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    fig.patch.set_facecolor("#0f1117")

    channels = [0, 1, 2]
    names    = ["Hue", "Saturation", "Value"]
    fills    = ["#7c3aed", "#0ea5e9", "#10b981"]
    strokes  = ["#a78bfa", "#38bdf8", "#34d399"]
    x_max    = [180, 256, 256]

    for ax, ch, name, fill, stroke, xm in zip(axes, channels, names, fills, strokes, x_max):
        hist = cv2.calcHist([hsv], [ch], None, [xm], [0, xm])
        ax.fill_between(range(xm), hist[:, 0], color=fill, alpha=0.35)
        ax.plot(range(xm), hist[:, 0], color=stroke, lw=1.5)

        if sampled_hsv is not None:
            val = sampled_hsv[ch]
            ax.axvline(val, color="#f43f5e", lw=2, linestyle="--",
                       label=f"Sampel: {val:.0f}", alpha=0.9)
            ax.legend(fontsize=8, facecolor="#131720", edgecolor="#2d3348",
                      labelcolor="#f87171")

        ax.set_title(name, fontsize=10, fontweight="600", color="#e2e8f0", pad=8)
        ax.set_xlim(0, xm)
        ax.set_facecolor("#0d1117")
        ax.spines[["top", "right", "left", "bottom"]].set_color("#1e2130")
        ax.tick_params(colors="#475569", labelsize=8)
        ax.grid(axis="y", color="#1e2130", linewidth=0.5)

    fig.tight_layout(pad=1.5)
    return fig


def fig_to_pil(fig: plt.Figure) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


def hsv_to_hex(h, s, v):
    """Convert OpenCV HSV to hex color for CSS display."""
    bgr = cv2.cvtColor(np.array([[[int(h), int(s), int(v)]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0][0]
    return "#{:02x}{:02x}{:02x}".format(bgr[2], bgr[1], bgr[0])


# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
for key, default in [
    ("sampled_hsv",   None),
    ("sampled_hsv2",  None),
    ("click_x",  None), ("click_y",  None),
    ("click_x2", None), ("click_y2", None),
    ("last_result",   None),
    ("last_mask",     None),
    ("metrics",       None),
    ("has_gt",        False),
    ("gt_arr",        None),
    ("seg_mode_val",  "objek"),
    ("active_sample_target", "Sampel 1"),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ─────────────────────────────────────────────
# NAVBAR
# ─────────────────────────────────────────────
st.markdown("""
<div class="app-nav">
    <div class="nav-brand">
        <div class="nav-logo">H</div>
        <div>
            <div class="nav-title">HSV Segmentasi Interaktif</div>
            <div class="nav-sub">Pengolahan Citra Digital · Unsoed 2026</div>
        </div>
    </div>
    <div class="nav-badge">Kelompok 10</div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# TWO-COLUMN LAYOUT
# ─────────────────────────────────────────────
sidebar_col, main_col = st.columns([1.05, 2.7], gap="small")

# ════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════
with sidebar_col:
    st.markdown('<div style="padding: 1.25rem 0.25rem;">', unsafe_allow_html=True)

    # ── Upload ──
    st.markdown('<div class="panel-section-title">📁 Sumber Gambar</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Upload gambar (JPG / PNG)",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )
    if not uploaded:
        st.markdown("""
        <div style="text-align:center; padding: 0.5rem 0; color: #475569; font-size: 0.75rem;">
            JPG atau PNG · Maks. 700px sisi terpanjang
        </div>
        """, unsafe_allow_html=True)

    if uploaded:
        pil_img = Image.open(uploaded).convert("RGB")
        max_dim = 700
        w, h = pil_img.size
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            pil_img = pil_img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        bgr_img = pil_to_bgr(pil_img)
        img_h, img_w = bgr_img.shape[:2]

        st.markdown(f"""
        <div class="param-row" style="margin-top:8px;">
            <span class="param-key">Resolusi</span>
            <span class="param-val">{img_w} × {img_h}px</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:1.25rem'></div>", unsafe_allow_html=True)

        # ── Mode & Sampling ──
        st.markdown('<div class="panel-section-title">🎯 Mode & Sampling Warna</div>', unsafe_allow_html=True)

        seg_mode = st.radio(
            "Mode",
            ["Sampel Warna Objek", "Sampel Warna Background"],
            help="Pilih Background untuk background polos/putih",
            label_visibility="collapsed"
        )
        seg_mode_val = "background" if "Background" in seg_mode else "objek"
        st.session_state.seg_mode_val = seg_mode_val

        if seg_mode_val == "background":
            st.markdown("""
            <div class="info-pill warning">
                ⚠️ Klik area <strong>background</strong> — mask akan otomatis dibalik.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="info-pill">
                ℹ️ Klik piksel di atas objek yang ingin diisolasi.
            </div>
            """, unsafe_allow_html=True)

        if HAS_IMAGE_COORDS:
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            st.session_state.active_sample_target = st.radio(
                "Pilih Titik untuk:",
                ["Sampel 1", "Sampel 2"] if st.session_state.get('use_sample2_cb') else ["Sampel 1"],
                horizontal=True,
                help="Klik pada gambar di area kanan untuk mengambil sampel secara otomatis sesuai pilihan ini.",
                label_visibility="collapsed"
            )

        st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

        # Titik Sampel 1
        st.markdown('<div class="step-label"><div class="step-dot"></div>Titik Sampel 1</div>', unsafe_allow_html=True)
        c1a, c1b = st.columns(2)
        with c1a:
            default_x1 = st.session_state.click_x if st.session_state.click_x is not None else img_w//2
            cx = st.number_input("X1", 0, img_w-1, value=default_x1, step=1, label_visibility="visible")
        with c1b:
            default_y1 = st.session_state.click_y if st.session_state.click_y is not None else img_h//2
            cy = st.number_input("Y1", 0, img_h-1, value=default_y1, step=1, label_visibility="visible")

        if st.button("Ambil Sampel 1", key="btn_sample1"):
            st.session_state.sampled_hsv = sample_hsv_from_pixel(bgr_img, cx, cy)
            st.session_state.click_x = cx
            st.session_state.click_y = cy

        if st.session_state.sampled_hsv is not None:
            H, S, V = st.session_state.sampled_hsv
            hex_color = hsv_to_hex(H, S, V)
            st.markdown(f"""
            <div class="hsv-preview-row">
                <div class="hsv-swatch" style="background:{hex_color};"></div>
                <div class="hsv-values">
                    H: {H:.0f}° &nbsp;|&nbsp; S: {S:.0f} &nbsp;|&nbsp; V: {V:.0f}
                </div>
                <div class="hsv-label">S1</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

        # Titik Sampel 2
        use_sample2 = st.checkbox("Tambah Sampel Kedua", help="Untuk objek multi-warna", key="use_sample2_cb")
        if use_sample2:
            st.markdown('<div class="step-label"><div class="step-dot" style="background:#a855f7"></div>Titik Sampel 2</div>', unsafe_allow_html=True)
            c2a, c2b = st.columns(2)
            with c2a:
                default_x2 = st.session_state.click_x2 if st.session_state.click_x2 is not None else img_w//3
                cx2 = st.number_input("X2", 0, img_w-1, value=default_x2, step=1)
            with c2b:
                default_y2 = st.session_state.click_y2 if st.session_state.click_y2 is not None else img_h//3
                cy2 = st.number_input("Y2", 0, img_h-1, value=default_y2, step=1)

            if st.button("Ambil Sampel 2", key="btn_sample2"):
                st.session_state.sampled_hsv2 = sample_hsv_from_pixel(bgr_img, cx2, cy2)
                st.session_state.click_x2 = cx2
                st.session_state.click_y2 = cy2

            if st.session_state.sampled_hsv2 is not None:
                H2, S2, V2 = st.session_state.sampled_hsv2
                hex2 = hsv_to_hex(H2, S2, V2)
                st.markdown(f"""
                <div class="hsv-preview-row">
                    <div class="hsv-swatch" style="background:{hex2};"></div>
                    <div class="hsv-values">
                        H: {H2:.0f}° &nbsp;|&nbsp; S: {S2:.0f} &nbsp;|&nbsp; V: {V2:.0f}
                    </div>
                    <div class="hsv-label">S2</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.session_state.sampled_hsv2 = None

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

        # ── Thresholding ──
        st.markdown('<div class="panel-section-title">🎛️ Thresholding HSV</div>', unsafe_allow_html=True)
        h_tol = st.slider("Toleransi Hue ±H",        5, 90,  20)
        s_tol = st.slider("Toleransi Saturation ±S", 10, 120, 60)
        v_tol = st.slider("Toleransi Value ±V",      10, 120, 60)

        st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

        # ── Morfologi ──
        st.markdown('<div class="panel-section-title">🔧 Operasi Morfologi</div>', unsafe_allow_html=True)
        kernel_size = st.slider("Ukuran Kernel",  3, 21, 7, step=2)
        erode_iter  = st.slider("Iterasi Erosi",  0, 8,  2)
        dilate_iter = st.slider("Iterasi Dilasi", 0, 8,  4)

        st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

        # ── Ground Truth ──
        st.markdown('<div class="panel-section-title">📎 Evaluasi (Opsional)</div>', unsafe_allow_html=True)
        gt_uploaded = st.file_uploader(
            "Ground truth mask",
            type=["jpg", "jpeg", "png"],
            key="gt_file",
            label_visibility="collapsed"
        )

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

        # ── RUN BUTTON ──
        run_btn = st.button(
            "⚡ Jalankan Segmentasi",
            use_container_width=True,
            disabled=(st.session_state.sampled_hsv is None)
        )
        if st.session_state.sampled_hsv is None:
            st.markdown("""
            <div style="text-align:center; font-size:0.72rem; color:#475569; margin-top:6px;">
                Ambil sampel warna terlebih dahulu
            </div>
            """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ════════════════════════════════════════
#  MAIN CONTENT
# ════════════════════════════════════════
with main_col:
    st.markdown('<div style="padding: 1.5rem 1.5rem 1.5rem 0.5rem;">', unsafe_allow_html=True)

    if not uploaded:
        # Empty state
        st.markdown("""
        <div class="hero-empty">
            <div class="hero-icon">🎨</div>
            <div class="hero-title">Belum ada gambar</div>
            <div class="hero-sub">Upload gambar di panel kiri, pilih titik warna, lalu jalankan segmentasi HSV</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        tab_input, tab_result, tab_eval, tab_hist = st.tabs([
            "  Gambar Input  ",
            "  Hasil Segmentasi  ",
            "  Evaluasi Metrik  ",
            "  Histogram HSV  ",
        ])

        # ── Tab 1: Input ──
        with tab_input:
            display_img = bgr_to_rgb(bgr_img).copy()
            if st.session_state.click_x is not None:
                cxs = st.session_state.click_x
                cys = st.session_state.click_y
                cv2.circle(display_img, (cxs, cys), 10, (248, 113, 113), -1)
                cv2.circle(display_img, (cxs, cys), 14, (255, 255, 255), 2)
                cv2.circle(display_img, (cxs, cys), 14, (248, 113, 113), 1)
            if (st.session_state.get("use_sample2_cb", False) if 'use_sample2_cb' in st.session_state else False) and st.session_state.click_x2 is not None:
                cv2.circle(display_img, (st.session_state.click_x2, st.session_state.click_y2), 10, (168, 85, 247), -1)
                cv2.circle(display_img, (st.session_state.click_x2, st.session_state.click_y2), 14, (255, 255, 255), 2)

            if HAS_IMAGE_COORDS:
                st.markdown("<div style='text-align:center;font-size:0.8rem;color:#94a3b8;margin-bottom:8px'>👆 Klik langsung pada gambar di bawah untuk memilih titik sampel</div>", unsafe_allow_html=True)
                value = streamlit_image_coordinates(
                    display_img,
                    key="image_click"
                )
                if value is not None:
                    click_id = f"{value['x']}_{value['y']}"
                    if st.session_state.get("last_click_id") != click_id:
                        st.session_state.last_click_id = click_id
                        
                        # Clamp coordinates to ensure they are within image bounds
                        c_x = min(max(0, value['x']), img_w - 1)
                        c_y = min(max(0, value['y']), img_h - 1)
                        
                        if st.session_state.get("active_sample_target") == "Sampel 2":
                            st.session_state.click_x2 = c_x
                            st.session_state.click_y2 = c_y
                            st.session_state.sampled_hsv2 = sample_hsv_from_pixel(bgr_img, c_x, c_y)
                        else:
                            st.session_state.click_x = c_x
                            st.session_state.click_y = c_y
                            st.session_state.sampled_hsv = sample_hsv_from_pixel(bgr_img, c_x, c_y)
                        st.rerun()
            else:
                st.image(display_img, use_container_width=True)
                st.warning("Fitur klik gambar tersedia dengan package tambahan. Buka terminal lalu jalankan `pip install streamlit-image-coordinates` dan restart aplikasi.")

            st.markdown(f"""
            <div style="display:flex; gap:16px; margin-top:8px; font-size:0.72rem; color:#475569;">
                <span>📐 {img_w} × {img_h} px</span>
                {'<span style="color:#f87171">● Sampel 1 aktif</span>' if st.session_state.sampled_hsv is not None else ''}
                {'<span style="color:#a855f7">● Sampel 2 aktif</span>' if st.session_state.sampled_hsv2 is not None else ''}
            </div>
            """, unsafe_allow_html=True)

        # ── Tab 2: Hasil ──
        with tab_result:
            if st.session_state.last_result is not None:
                col_mask, col_result = st.columns(2)
                with col_mask:
                    st.markdown('<div class="result-item-label">Mask Biner</div>', unsafe_allow_html=True)
                    st.image(st.session_state.last_mask, use_container_width=True)
                with col_result:
                    st.markdown('<div class="result-item-label">Objek Tersegmentasi</div>', unsafe_allow_html=True)
                    st.image(bgr_to_rgb(st.session_state.last_result), use_container_width=True)

                st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

                # Parameter summary
                if st.session_state.sampled_hsv is not None:
                    H, S, V = st.session_state.sampled_hsv
                    hex_c = hsv_to_hex(H, S, V)
                    mode_lbl = "Background (inverted)" if st.session_state.seg_mode_val == "background" else "Objek langsung"
                    st.markdown(f"""
                    <div style="background:#131720; border:1px solid #1e2130; border-radius:12px; padding:1rem 1.25rem;">
                        <div style="font-size:0.68rem; font-weight:600; color:#475569; text-transform:uppercase; letter-spacing:0.07em; margin-bottom:10px;">
                            Parameter yang digunakan
                        </div>
                        <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px;">
                            <div class="param-row"><span class="param-key">Mode</span><span class="param-val">{mode_lbl}</span></div>
                            <div class="param-row"><span class="param-key">H ±Tol</span><span class="param-val">{H:.0f} ± {h_tol}</span></div>
                            <div class="param-row"><span class="param-key">S ±Tol</span><span class="param-val">{S:.0f} ± {s_tol}</span></div>
                            <div class="param-row"><span class="param-key">V ±Tol</span><span class="param-val">{V:.0f} ± {v_tol}</span></div>
                            <div class="param-row"><span class="param-key">Kernel</span><span class="param-val">{kernel_size}×{kernel_size}</span></div>
                            <div class="param-row"><span class="param-key">Erosi / Dilasi</span><span class="param-val">{erode_iter} / {dilate_iter}</span></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)
                result_pil = Image.fromarray(bgr_to_rgb(st.session_state.last_result))
                buf = io.BytesIO()
                result_pil.save(buf, format="PNG")
                st.download_button(
                    "⬇️  Download Hasil Segmentasi (.png)",
                    data=buf.getvalue(),
                    file_name="hasil_segmentasi.png",
                    mime="image/png",
                    use_container_width=True
                )
            else:
                st.markdown("""
                <div style="text-align:center; padding:3rem; color:#475569;">
                    <div style="font-size:2rem; opacity:0.4; margin-bottom:1rem;">✂️</div>
                    <div style="font-size:0.9rem; font-weight:500; color:#64748b;">Belum ada hasil</div>
                    <div style="font-size:0.78rem; margin-top:4px;">Jalankan segmentasi dari panel kiri</div>
                </div>
                """, unsafe_allow_html=True)

        # ── Tab 3: Evaluasi ──
        with tab_eval:
            if st.session_state.last_mask is not None:
                if st.session_state.has_gt and st.session_state.metrics is not None:
                    m = st.session_state.metrics

                    def metric_class(v):
                        return "metric-good" if v > 0.75 else ("metric-ok" if v > 0.5 else "metric-bad")

                    cards_html = ""
                    for label, key, formula in [
                        ("Pixel Accuracy", "PA",   "(TP + TN) / Total"),
                        ("Intersection over Union", "IoU",  "TP / (TP + FP + FN)"),
                        ("Dice Coefficient",    "Dice", "2×TP / (2×TP + FP + FN)"),
                    ]:
                        v = m[key]
                        cls = metric_class(v)
                        cards_html += f"""
                        <div class="metric-card">
                            <div class="metric-card-label">{label}</div>
                            <div class="metric-card-value {cls}">{v*100:.2f}<span style="font-size:1rem;font-weight:400">%</span></div>
                            <div class="metric-card-desc">Rumus: {formula}</div>
                        </div>"""

                    st.markdown(f'<div class="metric-grid">{cards_html}</div>', unsafe_allow_html=True)

                    # Show detailed calculation
                    st.markdown(f"""
                    <div style="background:#131720; border:1px solid #1e2130; border-radius:12px; padding:1rem; margin-top:1rem; margin-bottom:1rem;">
                        <div style="font-size:0.75rem; font-weight:600; color:#6366f1; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:10px;">
                            Detail Perhitungan
                        </div>
                        <div style="font-family:'JetBrains Mono', monospace; font-size:0.75rem; color:#94a3b8; line-height: 1.6;">
                            True Positive (TP) = {m['TP']:,} px<br>
                            True Negative (TN) = {m['TN']:,} px<br>
                            False Positive (FP) = {m['FP']:,} px<br>
                            False Negative (FN) = {m['FN']:,} px<br>
                            Total Seluruh Piksel = {m['TP']+m['TN']+m['FP']+m['FN']:,} px
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Confusion matrix
                    st.markdown("""<div style="font-size:0.75rem; font-weight:600; color:#475569;
                                text-transform:uppercase; letter-spacing:0.06em; margin-bottom:10px;">
                                Visualisasi Confusion Matrix</div>""", unsafe_allow_html=True)
                    cm_col, _ = st.columns([1, 1.5])
                    with cm_col:
                        cm = np.array([
                            [m["TP"], m["FN"]],
                            [m["FP"], m["TN"]]
                        ])
                        fig_cm, ax = plt.subplots(figsize=(3.5, 2.8))
                        fig_cm.patch.set_facecolor("#131720")
                        ax.set_facecolor("#0d1117")
                        colors = [["#312e81", "#1e1b4b"], ["#1e1b4b", "#312e81"]]
                        highlights = [["#6366f1", "#374151"], ["#374151", "#6366f1"]]
                        for i in range(2):
                            for j in range(2):
                                ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1,
                                             facecolor=highlights[i][j], alpha=0.6))
                                ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center",
                                        fontsize=12, fontweight="bold", color="#e2e8f0")
                        ax.set_xticks([0, 1])
                        ax.set_yticks([0, 1])
                        ax.set_xticklabels(["Pred FG", "Pred BG"], color="#94a3b8", fontsize=9)
                        ax.set_yticklabels(["GT FG", "GT BG"], color="#94a3b8", fontsize=9)
                        ax.set_xlim(-0.5, 1.5)
                        ax.set_ylim(-0.5, 1.5)
                        for sp in ax.spines.values():
                            sp.set_color("#1e2130")
                        ax.tick_params(colors="#475569")
                        fig_cm.tight_layout(pad=1.2)
                        st.pyplot(fig_cm)
                        plt.close(fig_cm)
                else:
                    st.markdown("""
                    <div class="info-pill warning" style="margin-top:0.5rem; width:100%;">
                        ⚠️ <strong>Ground Truth Diperlukan:</strong> Untuk menghitung PA, IoU, dan Dice Coefficient sesuai rumus di atas, sistem memerlukan referensi (Ground Truth). Silakan upload gambar Ground Truth di panel sebelah kiri, lalu jalankan ulang segmentasi.
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style="text-align:center; padding:3rem; color:#475569;">
                    <div style="font-size:2rem; opacity:0.4; margin-bottom:1rem;">📊</div>
                    <div style="font-size:0.9rem; font-weight:500; color:#64748b;">Belum ada hasil segmentasi</div>
                    <div style="font-size:0.78rem; margin-top:4px;">Jalankan segmentasi dengan Ground Truth untuk melihat metrik evaluasi</div>
                </div>
                """, unsafe_allow_html=True)

        # ── Tab 4: Histogram ──
        with tab_hist:
            fig_h = make_hsv_histogram(bgr_img, st.session_state.sampled_hsv)
            hist_pil = fig_to_pil(fig_h)
            st.image(hist_pil, use_container_width=True)
            st.markdown("""
            <div style="font-size:0.72rem; color:#475569; margin-top:6px;">
                Distribusi nilai Hue, Saturation, dan Value pada gambar input.
                Garis merah = nilai sampel yang dipilih.
            </div>
            """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
# PROSES SEGMENTASI
# ─────────────────────────────────────────────
if (uploaded and 'run_btn' in dir() and run_btn
        and st.session_state.sampled_hsv is not None):
    with st.spinner("Memproses segmentasi..."):
        mode_val = st.session_state.get("seg_mode_val", "objek")

        mask1, _ = segment_hsv(
            bgr_img, st.session_state.sampled_hsv,
            h_tol, s_tol, v_tol,
            erode_iter, dilate_iter, kernel_size,
            mode=mode_val
        )

        if st.session_state.sampled_hsv2 is not None:
            H2, S2, V2 = st.session_state.sampled_hsv2
            hsv_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
            raw_mask2 = build_hsv_mask(hsv_img, H2, S2, V2, h_tol, s_tol, v_tol)
            if mode_val == "background":
                raw_mask2 = cv2.bitwise_not(raw_mask2)
            kernel_m = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            if erode_iter > 0:
                raw_mask2 = cv2.erode(raw_mask2, kernel_m, iterations=erode_iter)
            if dilate_iter > 0:
                raw_mask2 = cv2.dilate(raw_mask2, kernel_m, iterations=dilate_iter)
            combined = cv2.bitwise_or(mask1, raw_mask2)
        else:
            combined = mask1

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
        if num_labels > 1:
            largest = int(stats[1:, cv2.CC_STAT_AREA].argmax()) + 1
            mask = np.uint8(labels == largest) * 255
        else:
            mask = combined

        result = bgr_img.copy()
        result[mask == 0] = [0, 0, 0]

        st.session_state.last_mask   = mask
        st.session_state.last_result = result

        if gt_uploaded:
            gt_pil_arr = Image.open(gt_uploaded).convert("L").resize(
                (bgr_img.shape[1], bgr_img.shape[0]), Image.NEAREST)
            gt_arr = np.array(gt_pil_arr)
            st.session_state.gt_arr = gt_arr
            st.session_state.has_gt = True
            st.session_state.metrics = compute_metrics(mask, gt_arr)
        else:
            st.session_state.has_gt = False
            st.session_state.metrics = None

    st.success("✅ Segmentasi selesai — lihat tab **Hasil Segmentasi**")
    st.rerun()