"""
Aplikasi Streamlit untuk Deteksi Postur Duduk Real-Time.
Dengan tampilan sudut detail (gauge meter + cards).

Skripsi: Nurazizah Zahra | Universitas Nusa Putra
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
from pathlib import Path
from PIL import Image
import plotly.graph_objects as go
import pandas as pd
from ultralytics import YOLO
from posture_analyzer import classify_posture, ANGLE_RANGES


# ==================== KONFIGURASI HALAMAN ====================
st.set_page_config(
    page_title="Deteksi Postur Duduk",
    page_icon="🪑",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================== STYLING ====================
st.markdown("""
<style>
    .stApp { background: #f8fafc; }
    .main-title { text-align: center; color: #1e293b; padding: 1rem 0; }
    .subtitle { text-align: center; color: #64748b; margin-bottom: 2rem; }

    .status-box {
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.4rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .status-good { background: #d1fae5; color: #065f46; border: 3px solid #10b981; }
    .status-bad { background: #fee2e2; color: #991b1b; border: 3px solid #ef4444; }
    .status-warning { background: #fef3c7; color: #92400e; border: 3px solid #f59e0b; }
    .status-neutral { background: #f1f5f9; color: #64748b; border: 3px solid #cbd5e1; }

    .angle-detail-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border-left: 4px solid #e5e7eb;
    }
    .angle-detail-good { border-left-color: #10b981; }
    .angle-detail-warning { border-left-color: #f59e0b; }
    .angle-detail-bad { border-left-color: #ef4444; }

    .angle-title { font-size: 1.1rem; font-weight: 600; color: #1e293b; margin-bottom: 0.5rem; }
    .angle-value-big { font-size: 2.5rem; font-weight: bold; line-height: 1; }
    .angle-range { font-size: 0.85rem; color: #64748b; margin-top: 0.5rem; }
    .angle-message { font-size: 0.9rem; margin-top: 0.3rem; font-style: italic; }
</style>
""", unsafe_allow_html=True)


# ==================== HEADER ====================
st.markdown("<h1 class='main-title'>🪑 Sistem Deteksi Postur Duduk Ergonomi</h1>",
            unsafe_allow_html=True)
st.markdown("<p class='subtitle'>YOLOv8n-Pose Estimation • Analisis Sudut Tubuh Real-Time</p>",
            unsafe_allow_html=True)


# ==================== LOAD MODEL ====================
@st.cache_resource
def load_model():
    model_path = Path("models/best_model.pt")
    if not model_path.exists():
        st.error(f"❌ Model tidak ditemukan di {model_path}")
        st.stop()
    return YOLO(str(model_path))


with st.spinner("⏳ Memuat model YOLOv8n-Pose..."):
    model = load_model()
st.success("✅ Model siap digunakan!")


# ==================== SIDEBAR ====================
st.sidebar.title("⚙️ Pengaturan")

mode = st.sidebar.radio(
    "Pilih Mode Deteksi:",
    ["📸 Upload Gambar", "🎬 Upload Video", "📹 Webcam Real-Time"]
)

st.sidebar.markdown("---")
conf_threshold = st.sidebar.slider(
    "Confidence Threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05
)

st.sidebar.markdown("---")
show_table = st.sidebar.checkbox("📊 Tampilkan Tabel Range", value=True)
show_gauge = st.sidebar.checkbox("📐 Tampilkan Gauge Meter", value=True)

st.sidebar.markdown("---")
st.sidebar.markdown("""
### 📊 Tentang Aplikasi

Mendeteksi postur duduk dan mengklasifikasikan:
- 🟢 **Good** — postur baik
- 🟡 **Warning** — perlu perhatian
- 🔴 **Bad** — postur buruk

Menggunakan **4 keypoint** & **3 sudut tubuh** (leher, punggung, pinggul).
""")


# ==================== GAUGE METER ====================
def create_gauge(angle_data, title):
    value = angle_data['value']
    status = angle_data['status']
    config = angle_data['config']

    if title == 'Pinggul':
        max_val = 180
        steps = [
            {'range': [0, config['good_min'] - config['warning_offset']], 'color': '#fee2e2'},
            {'range': [config['good_min'] - config['warning_offset'], config['good_min']], 'color': '#fef3c7'},
            {'range': [config['good_min'], config['good_max']], 'color': '#d1fae5'},
            {'range': [config['good_max'], config['good_max'] + config['warning_offset']], 'color': '#fef3c7'},
            {'range': [config['good_max'] + config['warning_offset'], max_val], 'color': '#fee2e2'}
        ]
    else:
        max_val = 90
        steps = [
            {'range': [0, config['good_max']], 'color': '#d1fae5'},
            {'range': [config['good_max'], config['warning_max']], 'color': '#fef3c7'},
            {'range': [config['warning_max'], max_val], 'color': '#fee2e2'}
        ]

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={
            'text': f"<b>{title}</b><br><span style='font-size:0.7em;color:#64748b'>{config['description']}</span>",
            'font': {'size': 14}
        },
        number={'suffix': "°", 'font': {'size': 32, 'color': status['color']}},
        gauge={
            'axis': {'range': [0, max_val], 'tickwidth': 1, 'tickcolor': "#cbd5e1"},
            'bar': {'color': status['color'], 'thickness': 0.25},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "#e5e7eb",
            'steps': steps,
            'threshold': {
                'line': {'color': "black", 'width': 3},
                'thickness': 0.75,
                'value': value
            }
        }
    ))

    fig.update_layout(
        height=250,
        margin=dict(l=20, r=20, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={'family': "Segoe UI"}
    )
    return fig


# ==================== TABEL RANGE ====================
def show_angle_reference_table():
    data = []
    for key, config in ANGLE_RANGES.items():
        if key == 'hip':
            ergonomis = f"{config['good_min']}° – {config['good_max']}°"
            peringatan = (
                f"{config['good_min'] - config['warning_offset']}° – {config['good_min']}° atau "
                f"{config['good_max']}° – {config['good_max'] + config['warning_offset']}°"
            )
            buruk = f"< {config['good_min'] - config['warning_offset']}° atau > {config['good_max'] + config['warning_offset']}°"
        else:
            ergonomis = f"0° – {config['good_max']}°"
            peringatan = f"{config['good_max']}° – {config['warning_max']}°"
            buruk = f"> {config['warning_max']}°"

        data.append({
            'Sudut Tubuh': config['name'],
            'Cara Ukur': config['description'],
            '🟢 Ergonomis': ergonomis,
            '🟡 Peringatan': peringatan,
            '🔴 Buruk': buruk
        })

    df = pd.DataFrame(data)
    st.markdown("### 📋 Tabel Range Sudut Ergonomis")
    st.dataframe(df, use_container_width=True, hide_index=True)


# ==================== PROCESS FRAME ====================
def process_frame(frame, conf=0.5):
    results = model(frame, conf=conf, verbose=False)
    result = results[0]

    posture_info = {
        'class': 'no_person', 'angles': {},
        'feedback': 'Tidak ada orang terdeteksi',
        'overall_status': 'neutral'
    }

    if result.keypoints is not None and len(result.keypoints.data) > 0:
        kpts = result.keypoints.data[0].cpu().numpy()
        predicted_class = None
        if result.boxes is not None and len(result.boxes) > 0:
            predicted_class = int(result.boxes.cls[0].cpu().numpy())
        posture_info = classify_posture(kpts, model_predicted_class=predicted_class)

    annotated = result.plot()

    overall = posture_info['overall_status']
    if overall == 'good':
        color = (16, 185, 129)
    elif overall == 'warning':
        color = (245, 158, 11)
    elif overall == 'bad':
        color = (239, 68, 68)
    else:
        color = (128, 128, 128)

    cv2.rectangle(annotated, (10, 10), (320, 65), color, -1)
    cv2.putText(annotated, f"Postur: {posture_info['class']}", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    return annotated, posture_info


# ==================== DISPLAY HELPERS ====================
def display_status_box(posture_info):
    cls = posture_info['class']
    overall = posture_info['overall_status']
    feedback = posture_info.get('feedback', '-')

    if overall == 'good':
        st.markdown("<div class='status-box status-good'>✅ POSTUR BAIK</div>", unsafe_allow_html=True)
    elif overall == 'warning':
        st.markdown("<div class='status-box status-warning'>⚠️ PERLU PERHATIAN</div>", unsafe_allow_html=True)
    elif overall == 'bad':
        st.markdown("<div class='status-box status-bad'>❌ POSTUR BURUK</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='status-box status-neutral'>❓ {cls.upper()}</div>", unsafe_allow_html=True)

    st.info(f"💬 {feedback}")


def display_angle_details(angles):
    if not angles:
        return
    st.markdown("### 📐 Detail Sudut Tubuh")
    for key, data in angles.items():
        value = data['value']
        status = data['status']
        config = data['config']
        st.markdown(f"""
        <div class='angle-detail-card angle-detail-{status['status']}'>
            <div class='angle-title'>{status['emoji']} {config['name']}</div>
            <div class='angle-value-big' style='color: {status['color']};'>{value}°</div>
            <div class='angle-range'><strong>Range ergonomis:</strong> {config['optimal_range']}</div>
            <div class='angle-message' style='color: {status['color']};'>{status['message']}</div>
        </div>
        """, unsafe_allow_html=True)


def display_gauges(angles):
    if not angles:
        return
    st.markdown("### 🎯 Visualisasi Sudut (Gauge Meter)")
    col1, col2, col3 = st.columns(3)
    with col1:
        if 'neck' in angles:
            st.plotly_chart(create_gauge(angles['neck'], 'Leher'),
                            use_container_width=True, key='gauge_neck')
    with col2:
        if 'back' in angles:
            st.plotly_chart(create_gauge(angles['back'], 'Punggung'),
                            use_container_width=True, key='gauge_back')
    with col3:
        if 'hip' in angles:
            st.plotly_chart(create_gauge(angles['hip'], 'Pinggul'),
                            use_container_width=True, key='gauge_hip')


def display_results(posture_info):
    display_status_box(posture_info)
    angles = posture_info.get('angles', {})
    if angles:
        if show_gauge:
            display_gauges(angles)
        display_angle_details(angles)


# ==================== MODE 1: UPLOAD GAMBAR ====================
if mode == "📸 Upload Gambar":
    st.subheader("📸 Deteksi dari Gambar")

    uploaded_file = st.file_uploader("Upload gambar postur duduk", type=['jpg', 'jpeg', 'png'])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img_array = np.array(image)
        if len(img_array.shape) == 3 and img_array.shape[2] == 3:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = img_array

        with st.spinner("🔍 Menganalisis postur..."):
            annotated, posture_info = process_frame(img_bgr, conf=conf_threshold)

        st.markdown("### 🖼️ Hasil Deteksi Visual")
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                 caption="Deteksi keypoint & bounding box", use_column_width=True)

        st.markdown("---")
        display_results(posture_info)

        if show_table:
            st.markdown("---")
            show_angle_reference_table()


# ==================== MODE 2: UPLOAD VIDEO ====================
elif mode == "🎬 Upload Video":
    st.subheader("🎬 Deteksi dari Video")

    uploaded_video = st.file_uploader("Upload video", type=['mp4', 'avi', 'mov'])

    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_video.read())

        cap = cv2.VideoCapture(tfile.name)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        st.info(f"📊 Video: {total_frames} frames, {fps} FPS")

        col1, col2 = st.columns([2, 1])
        video_placeholder = col1.empty()
        info_placeholder = col2.empty()
        progress_bar = st.progress(0)

        frame_idx = 0
        skip_frames = 3

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % skip_frames == 0:
                annotated, posture_info = process_frame(frame, conf=conf_threshold)
                video_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                        use_column_width=True)
                with info_placeholder.container():
                    display_status_box(posture_info)
                    if posture_info.get('angles'):
                        display_angle_details(posture_info['angles'])

            frame_idx += 1
            progress_bar.progress(min(frame_idx / total_frames, 1.0))

        cap.release()
        st.success("✅ Selesai memproses video")

        if show_table:
            st.markdown("---")
            show_angle_reference_table()


# ==================== MODE 3: WEBCAM REAL-TIME ====================
else:
    st.subheader("📹 Deteksi Real-Time via Webcam")

    # Deteksi apakah berjalan di Streamlit Cloud atau localhost
    try:
        _host = st.context.headers.get("host", "localhost")
        _is_cloud = not (_host.startswith("localhost") or _host.startswith("127.0.0.1"))
    except Exception:
        _is_cloud = False

    if _is_cloud:
        # ── Streamlit Cloud: pakai WebRTC ──────────────────────────────
        st.info("💡 Klik **START** → izinkan kamera → posisikan tubuh tampak samping")
        try:
            from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
            import av
            import time

            class PostureProcessor(VideoProcessorBase):
                def __init__(self):
                    self.conf = conf_threshold
                    self.last_posture = {
                        'class': 'no_person', 'angles': {},
                        'feedback': '-', 'overall_status': 'neutral'
                    }

                def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
                    img = frame.to_ndarray(format="bgr24")
                    annotated, posture_info = process_frame(img, conf=self.conf)
                    self.last_posture = posture_info
                    return av.VideoFrame.from_ndarray(annotated, format="bgr24")

            col1, col2 = st.columns([3, 2])
            with col1:
                ctx = webrtc_streamer(
                    key="posture-detection",
                    mode=WebRtcMode.SENDRECV,
                    video_processor_factory=PostureProcessor,
                    rtc_configuration={
                        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
                    },
                    media_stream_constraints={"video": True, "audio": False},
                    async_processing=True,
                )
            with col2:
                placeholder = st.empty()
                if ctx.video_processor:
                    ctx.video_processor.conf = conf_threshold
                if ctx.state.playing and ctx.video_processor:
                    while ctx.state.playing:
                        posture = ctx.video_processor.last_posture
                        with placeholder.container():
                            display_status_box(posture)
                            if posture.get('angles'):
                                display_angle_details(posture['angles'])
                        time.sleep(0.5)
                else:
                    placeholder.info("👆 Klik **START** untuk memulai")
        except ImportError:
            st.error("❌ Library `streamlit-webrtc` belum terinstall.")

    else:
        # ── Localhost: pakai cv2 langsung (tidak butuh WebRTC) ─────────
        st.info("💡 Klik **START** untuk memulai • **STOP** untuk berhenti")

        if 'cam_running' not in st.session_state:
            st.session_state.cam_running = False
        if 'cap' not in st.session_state:
            st.session_state.cap = None

        @st.fragment(run_every=0.1)
        def webcam_view():
            col_btn1, col_btn2, _ = st.columns([1, 1, 4])

            if col_btn1.button("▶ START", type="primary",
                               disabled=st.session_state.cam_running):
                st.session_state.cam_running = True
                st.session_state.cap = cv2.VideoCapture(0)

            if col_btn2.button("⏹ STOP",
                               disabled=not st.session_state.cam_running):
                st.session_state.cam_running = False
                if st.session_state.cap is not None:
                    st.session_state.cap.release()
                    st.session_state.cap = None

            if st.session_state.cam_running and st.session_state.cap is not None:
                ret, frame = st.session_state.cap.read()
                if ret:
                    annotated, posture_info = process_frame(frame, conf=conf_threshold)
                    col_video, col_info = st.columns([3, 2])
                    with col_video:
                        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                 use_column_width=True)
                    with col_info:
                        display_status_box(posture_info)
                        if posture_info.get('angles'):
                            display_angle_details(posture_info['angles'])
                else:
                    st.error("❌ Gagal membaca frame. Pastikan kamera tidak dipakai aplikasi lain.")
                    st.session_state.cam_running = False
                    if st.session_state.cap is not None:
                        st.session_state.cap.release()
                        st.session_state.cap = None
            else:
                st.info("👆 Klik **START** untuk memulai deteksi real-time")

        webcam_view()

    if show_table:
        st.markdown("---")
        show_angle_reference_table()


# ==================== FOOTER ====================
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #64748b; padding: 1rem;'>
    🎓 Skripsi 2026 — Sistem Deteksi Postur Duduk Ergonomi<br>
    Nurazizah Zahra • Universitas Nusa Putra
</div>
""", unsafe_allow_html=True)
