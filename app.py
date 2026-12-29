import tempfile
from pathlib import Path
import joblib
import streamlit as st

from src.features import extract_video_features

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "deepreveal_model.joblib"

st.set_page_config(
    page_title="DeepReveal — Video Deepfake Detector",
    page_icon="🎥",
    layout="centered"
)

st.title("🎥 DeepReveal")
st.subheader("Video-Based Deepfake Classification")

st.markdown(
    "Analyze and classify videos as **REAL** or **FAKE** using frame feature extraction "
    "and a trained Random Forest baseline model."
)

if not MODEL_PATH.exists():
    st.warning("⚠️ Model not found! Train the model first by running: `python src/train.py`")
else:
    model = joblib.load(MODEL_PATH)

    mode = st.radio(
        "Choose Input Source:",
        ["Upload a Video", "Use a Sample Video"],
        horizontal=True
    )

    video_bytes = None
    video_source_path = None
    filename = None

    if mode == "Upload a Video":
        uploaded = st.file_uploader(
            "Upload a video file",
            type=["mp4", "avi", "mov", "mkv", "webm"],
            help="Supported formats: MP4, AVI, MOV, MKV, WEBM"
        )
        if uploaded:
            video_bytes = uploaded.getvalue()
            filename = uploaded.name
            suffix = Path(uploaded.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                f.write(video_bytes)
                video_source_path = f.name
    else:
        sample_dir_real = ROOT / "data" / "real"
        sample_dir_fake = ROOT / "data" / "fake"
        sample_files = list(sample_dir_real.glob("*.mp4")) + list(sample_dir_fake.glob("*.mp4"))

        if not sample_files:
            st.info("No sample videos found in `data/real` or `data/fake`.")
        else:
            sample_options = {f"{p.parent.name.upper()}: {p.name}": p for p in sample_files}
            chosen_label = st.selectbox("Select a sample video:", list(sample_options.keys()))
            selected_path = sample_options[chosen_label]
            video_source_path = str(selected_path)
            filename = selected_path.name
            with open(selected_path, "rb") as f:
                video_bytes = f.read()

    if video_source_path and video_bytes:
        st.divider()
        st.subheader("🎬 Video Preview")
        st.video(video_bytes)

        if st.button("🚀 Analyze Video", type="primary"):
            with st.spinner("Extracting frame features and classifying..."):
                try:
                    features = extract_video_features(video_source_path).reshape(1, -1)
                    label = int(model.predict(features)[0])
                    probabilities = model.predict_proba(features)[0]

                    st.markdown("---")
                    st.subheader("📊 Classification Result")

                    col1, col2 = st.columns(2)
                    col1.metric(label="REAL Probability", value=f"{probabilities[0]:.1%}")
                    col2.metric(label="FAKE Probability", value=f"{probabilities[1]:.1%}")

                    st.progress(float(probabilities[1]), text=f"Fake Risk Score: {probabilities[1]:.1%}")

                    if label == 1:
                        st.error(f"🚨 **Verdict: FAKE** (Confidence: {probabilities[1]:.1%})")
                    else:
                        st.success(f"✅ **Verdict: REAL** (Confidence: {probabilities[0]:.1%})")

                    st.info(
                        "ℹ️ *Note: This project is an educational baseline classifier using "
                        "visual statistics (blur, edges, color distribution) and should not be used "
                        "as forensic-grade evidence.*"
                    )
                except Exception as e:
                    st.error(f"Error analyzing video: {e}")
                finally:
                    # Clean up temp file if it was an uploaded file
                    if mode == "Upload a Video" and video_source_path:
                        Path(video_source_path).unlink(missing_ok=True)

