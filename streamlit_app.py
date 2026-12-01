"""Streamlit GUI for the particle segmentation model: upload microscope images, see the outlined particles and measurements.

Run locally: .venv/bin/streamlit run streamlit_app.py   (opens http://localhost:8501)
The model file is MODEL_PATH below; results views are shared with the Gradio app through particle_report.py.
"""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from particle_report import (
    ABOUT,
    CSS,
    LEGEND,
    TABLE_COLUMNS,
    category_counts,
    class_summary,
    image_summary,
    particle_frame,
    pie_chart,
    size_chart,
    stats_html,
)
from sem_live_analyzer import analyze_image
from ultralytics import YOLO

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "particles_v1.pt"
SAMPLES = sorted((ROOT / "sem_images").glob("*.tif"))
IMAGE_TYPES = ["tif", "tiff", "png", "jpg", "jpeg", "bmp"]


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


@st.cache_data(max_entries=64, show_spinner=False)
def run_analysis(data, name, conf, um_per_px, show_labels):
    """Analyze one image (given as bytes); cached, so changing tabs or re-rendering does not re-run the model."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name  # keep the original file name; the analyzer records it in every particle row
        path.write_bytes(data)
        annotated, particles = analyze_image(
            str(path), load_model(), conf, um_per_px, show_labels=show_labels, hud=False
        )
    if annotated is None:
        return None, None
    return np.ascontiguousarray(annotated[..., ::-1]), particle_frame(particles)  # analyzer returns BGR


def svg_view(html, height):
    """Render HTML containing SVG charts; st.html strips <svg>, so these go in a component frame with the shared styles."""
    text = "#fafafa" if st.context.theme.type == "dark" else "#31333f"  # Streamlit's default text colors
    style = f"body {{margin: 0; font-family: 'Source Sans Pro', sans-serif; color: {text}}}"
    components.html(f"<style>{CSS}{style}</style>{html}", height=height, scrolling=False)


def png_bytes(rgb):
    return cv2.imencode(".png", rgb[..., ::-1])[1].tobytes()


st.set_page_config(page_title="Microplastic Particle Analyzer", page_icon="🔬", layout="wide")
st.html(f"<style>{CSS}</style>")

with st.sidebar:
    st.header("Analysis settings")
    conf = st.slider(
        "Confidence threshold", 0.05, 0.95, 0.30, 0.05, help="Lower finds more particles but also more false ones"
    )
    um_per_px = st.number_input(
        "Microns per pixel",
        min_value=0.001,
        value=1.0,
        step=0.1,
        format="%.3f",
        help="Photograph a stage micrometer with the same objective and phone setup: known length (µm) ÷ its length in pixels",
    )
    show_labels = st.checkbox("Label each particle", value=True, help="Shows #id and class on the image")
    st.caption("Model: YOLO11n-seg, 6 classes. Detection results only, not a drinking-water safety rating.")

st.title("🔬 Microplastic Particle Analyzer")
st.caption(
    "Outline, classify and measure particles in microscope images of filtered water: microplastic fragments, "
    "fibers, films and pellets, mineral silt, and diatoms."
)
single, batch, about = st.tabs(["Single image", "Batch", "About the model"])

with single:
    left, right = st.columns([2, 5])
    with left:
        upload = st.file_uploader("Microscope image", type=IMAGE_TYPES)
        sample = st.selectbox(
            "…or try a sample image", ["None", *(p.name for p in SAMPLES)], disabled=upload is not None
        )
    if upload is not None:
        data, name = upload.getvalue(), upload.name
    elif sample != "None":
        data, name = (ROOT / "sem_images" / sample).read_bytes(), sample
    else:
        data = None
        right.info("Upload a microscope image or pick a sample to start.")

    if data is not None:
        with st.spinner("Detecting particles…"):
            annotated, df = run_analysis(data, name, conf, um_per_px, show_labels)
        if annotated is None:
            st.error("Could not read that image. Try a TIFF, PNG or JPG file.")
        else:
            with left:
                original = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                st.image(original[..., ::-1], caption="Original", width="stretch")
            with right:
                st.image(annotated, caption=f"Detected particles: {name}", width="stretch")
                st.html(LEGEND)
                st.download_button(
                    "Download annotated image (PNG)",
                    png_bytes(annotated),
                    f"{Path(name).stem}_annotated.png",
                    "image/png",
                )
                st.html(stats_html(df))
                svg_view(pie_chart(category_counts(df), "Composition by particle count"), height=150)
            by_class, sizes = st.columns(2)
            with by_class:
                st.markdown("**By class**")
                st.dataframe(class_summary(df), hide_index=True, width="stretch")
            with sizes:
                st.markdown("**Size distribution** · particle length (µm), number of particles")
                svg_view(LEGEND + size_chart(df), height=260)
            with st.expander(f"All particles ({len(df)})"):
                st.dataframe(df[TABLE_COLUMNS] if len(df) else pd.DataFrame(columns=TABLE_COLUMNS), hide_index=True)
                st.download_button(
                    "Download all measurements (CSV)",
                    df.to_csv(index=False),
                    f"{Path(name).stem}_particles.csv",
                    "text/csv",
                )

with batch:
    st.markdown(
        "Analyze many images at once with the sidebar settings. Every particle from every image goes into one CSV."
    )
    files = st.file_uploader("Microscope images", type=IMAGE_TYPES, accept_multiple_files=True, key="batch_files")
    if files:
        rows, pies, frames, results = [], [], [], []
        progress = st.progress(0.0, text="Analyzing…")
        for i, file in enumerate(files, 1):
            annotated, df = run_analysis(file.getvalue(), file.name, conf, um_per_px, show_labels)
            progress.progress(i / len(files), text=f"Analyzed {i} of {len(files)}")
            if annotated is None:
                rows.append({"Image": file.name, "Result": "Could not read image"})
                continue
            rows.append(image_summary(file.name, df))
            pies.append(pie_chart(category_counts(df), file.name))
            frames.append(df.assign(image=file.name))
            results.append((file.name, annotated, category_counts(df)["Microplastic"]))
        progress.empty()
        st.markdown("**Per-image results**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown("**Composition of each image** · share of particles by count")
        svg_view(
            f'<div class="pie-grid">{"".join(pies)}</div>', height=150 * ((len(pies) + 1) // 2)
        )  # cards wrap 2 per row
        st.download_button(
            "Download all measurements (CSV)",
            (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()).to_csv(index=False),
            "batch_particles.csv",
            "text/csv",
            type="primary",
        )
        st.markdown("**Annotated images**")
        for start in range(0, len(results), 3):
            for column, (name, annotated, mp) in zip(st.columns(3), results[start : start + 3]):
                column.image(annotated, caption=f"{name}: {mp} microplastics", width="stretch")
    else:
        st.info("Add one or more images to analyze them together.")

with about:
    st.markdown(ABOUT)
