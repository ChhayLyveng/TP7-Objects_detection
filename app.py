import io
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import cv2
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

MODELS = {
    "v2 — Fine-tuned (best.pt)": {
        "path": BASE_DIR / "Training_v2" / "finetune" / "weights" / "best.pt",
        "csv": BASE_DIR / "Evaluation_results_v2.csv",
        "metric_name": "YOLO11n (fine-tuning)",
    },
    "v2 — Frozen backbone (best.pt)": {
        "path": BASE_DIR / "Training_v2" / "frozen" / "weights" / "best.pt",
        "csv": BASE_DIR / "Evaluation_results_v2.csv",
        "metric_name": "YOLO11n (frozen backbone)",
    },
    "v1 — Fine-tuned (best.pt)": {
        "path": BASE_DIR / "Training_v1" / "finetune" / "weights" / "best.pt",
        "csv": BASE_DIR / "Evaluation_results_v1.csv",
        "metric_name": "YOLO11n (fine-tuning)",
    },
    "v1 — Frozen backbone (best.pt)": {
        "path": BASE_DIR / "Training_v1" / "frozen" / "weights" / "best.pt",
        "csv": BASE_DIR / "Evaluation_results_v1.csv",
        "metric_name": "YOLO11n (frozen backbone)",
    },
}

IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "webm", "m4v"]
ALL_TYPES = IMAGE_TYPES + VIDEO_TYPES
IMG_SIZE = 640
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.45
DEFAULT_FRAME_STRIDE = 1


@st.cache_resource(show_spinner="Loading model...")
def load_model(weight_path: str) -> YOLO:
    return YOLO(weight_path)


@st.cache_data
def load_metrics() -> pd.DataFrame:
    rows = []
    for label, info in MODELS.items():
        csv_path = info["csv"]
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        match = df[df["model"] == info["metric_name"]]
        if not match.empty:
            row = match.iloc[0].to_dict()
            row["label"] = label
            rows.append(row)
    return pd.DataFrame(rows)


def extract_detections(result, frame_idx: int | None = None) -> list[dict]:
    detections = []
    names = result.names
    if result.boxes is not None and len(result.boxes) > 0:
        cls_ids = result.boxes.cls.cpu().tolist()
        confs = result.boxes.conf.cpu().tolist()
        coords = result.boxes.xyxy.cpu().tolist()
        for cls_id, score, (x1, y1, x2, y2) in zip(cls_ids, confs, coords):
            row = {}
            if frame_idx is not None:
                row["Frame"] = frame_idx
            row.update(
                {
                    "Class": names[int(cls_id)],
                    "Confidence": round(score, 4),
                    "x1": round(x1, 1),
                    "y1": round(y1, 1),
                    "x2": round(x2, 1),
                    "y2": round(y2, 1),
                }
            )
            detections.append(row)
    return detections


def run_image_prediction(model_label: str, image: Image.Image, conf: float, iou: float):
    weight_path = MODELS[model_label]["path"]
    if not weight_path.exists():
        raise FileNotFoundError(f"Model file not found: {weight_path}")

    model = load_model(str(weight_path))
    start = time.perf_counter()
    result = model.predict(
        source=image,
        conf=conf,
        iou=iou,
        imgsz=IMG_SIZE,
        verbose=False,
    )[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    # Ultralytics plot() returns a BGR numpy array; convert to RGB for Streamlit.
    annotated_rgb = result.plot()[..., ::-1].copy()
    return annotated_rgb, pd.DataFrame(extract_detections(result)), elapsed_ms


def image_to_png_bytes(rgb_array) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_array).save(buf, format="PNG")
    return buf.getvalue()


def transcode_to_h264(src_path: Path, dst_path: Path) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    for codec in ("libx264", "libopenh264"):
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(src_path),
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            codec,
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dst_path),
        ]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 0:
            return True
    return False


def run_video_prediction(
    model_label: str,
    video_bytes: bytes,
    suffix: str,
    conf: float,
    iou: float,
    frame_stride: int,
    progress_callback=None,
) -> dict:
    weight_path = MODELS[model_label]["path"]
    if not weight_path.exists():
        raise FileNotFoundError(f"Model file not found: {weight_path}")

    model = load_model(str(weight_path))
    start = time.perf_counter()
    all_detections = []
    frames_processed = 0
    preview_rgb = None

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        in_path = tmp / f"input{suffix}"
        raw_out_path = tmp / "output_raw.mp4"
        h264_out_path = tmp / "output_h264.mp4"
        in_path.write_bytes(video_bytes)

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise RuntimeError("Could not open the uploaded video file.")

        writer = None
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0:
                fps = 25.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            out_fps = max(1.0, fps / frame_stride)

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(raw_out_path), fourcc, out_fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError("Could not initialize video writer for output.")

            frame_idx = 0
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                if frame_idx % frame_stride == 0:
                    result = model.predict(
                        source=frame_bgr,
                        conf=conf,
                        iou=iou,
                        imgsz=IMG_SIZE,
                        verbose=False,
                    )[0]
                    annotated_bgr = result.plot()
                    writer.write(annotated_bgr)
                    all_detections.extend(extract_detections(result, frame_idx=frame_idx))
                    if preview_rgb is None:
                        preview_rgb = annotated_bgr[..., ::-1].copy()
                    frames_processed += 1

                frame_idx += 1
                if progress_callback and total_frames > 0:
                    progress_callback(min(frame_idx / total_frames, 1.0))
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        playable = transcode_to_h264(raw_out_path, h264_out_path)
        final_path = h264_out_path if playable else raw_out_path
        out_bytes = final_path.read_bytes()

    elapsed_s = time.perf_counter() - start
    return {
        "video_bytes": out_bytes,
        "playable": playable,
        "detections": pd.DataFrame(all_detections),
        "frames_processed": frames_processed,
        "elapsed_s": elapsed_s,
        "preview_rgb": preview_rgb,
    }


def file_ext(filename: str) -> str:
    return Path(filename).suffix.lower().lstrip(".")


def model_slug(model_label: str) -> str:
    return (
        model_label.lower()
        .replace("—", "")
        .replace("(", "")
        .replace(")", "")
        .replace(".", "_")
        .replace(" ", "_")
        .replace("__", "_")
        .strip("_")
    )


def render_image_section(uploaded_file, idx: int, selected_models: list[str], mode: str, conf: float, iou: float):
    st.subheader(f"Image: {uploaded_file.name}")
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(uploaded_file.getvalue()))).convert("RGB")
    stem = Path(uploaded_file.name).stem

    if mode == "Single model":
        model_label = selected_models[0]
        col1, col2 = st.columns(2)
        with col1:
            st.caption("Original image")
            st.image(image, width="stretch")

        with col2:
            st.caption(f"Prediction — {model_label}")
            with st.spinner("Running prediction..."):
                annotated, det_df, elapsed_ms = run_image_prediction(model_label, image, conf, iou)
            st.image(annotated, width="stretch")
            st.caption(
                f"Detected **{len(det_df)}** object(s) in **{elapsed_ms:.1f} ms** "
                f"| Confidence threshold: **{conf}** | IoU threshold: **{iou}**"
            )
            st.download_button(
                "Download annotated image",
                data=image_to_png_bytes(annotated),
                file_name=f"{stem}_{model_slug(model_label)}_detected.png",
                mime="image/png",
                key=f"dl_img_{idx}_{model_slug(model_label)}",
            )

        if det_df.empty:
            st.write("No objects detected above the confidence threshold.")
        else:
            with st.expander(f"Detections ({len(det_df)})", expanded=True):
                st.dataframe(det_df, hide_index=True, width="stretch")
    else:
        with st.expander("Original image", expanded=False):
            st.image(image, width=480)

        cols = st.columns(2)
        for m_idx, model_label in enumerate(selected_models):
            with cols[m_idx % 2]:
                st.markdown(f"**{model_label}**")
                with st.spinner(f"Running {model_label}..."):
                    annotated, det_df, elapsed_ms = run_image_prediction(model_label, image, conf, iou)
                st.image(annotated, width="stretch")
                st.caption(
                    f"Detected **{len(det_df)}** object(s) in **{elapsed_ms:.1f} ms** "
                    f"| Confidence threshold: **{conf}** | IoU threshold: **{iou}**"
                )
                if not det_df.empty:
                    summary = det_df["Class"].value_counts().to_dict()
                    st.write(", ".join(f"{name}: {count}" for name, count in summary.items()))
                    with st.expander("Details"):
                        st.dataframe(det_df, hide_index=True, width="stretch")
                else:
                    st.write("No objects detected above the confidence threshold.")
                st.download_button(
                    "Download image",
                    data=image_to_png_bytes(annotated),
                    file_name=f"{stem}_{model_slug(model_label)}_detected.png",
                    mime="image/png",
                    key=f"dl_img_{idx}_{model_slug(model_label)}",
                )


def render_video_result(output: dict, stem: str, model_label: str, key_prefix: str, conf: float, iou: float):
    if output["playable"]:
        st.video(output["video_bytes"])
    else:
        st.warning(
            "Inline playback needs `ffmpeg` (H.264 encoding). "
            "You can still download the annotated MP4 below."
        )
        if output["preview_rgb"] is not None:
            st.image(output["preview_rgb"], caption="First processed frame", width="stretch")

    det_df = output["detections"]
    st.caption(
        f"Processed **{output['frames_processed']}** frame(s) in **{output['elapsed_s']:.1f} s** "
        f"— **{len(det_df)}** total detection(s) "
        f"| Confidence threshold: **{conf}** | IoU threshold: **{iou}**"
    )

    if not det_df.empty:
        summary = det_df["Class"].value_counts().to_dict()
        st.write(
            "Class detections across frames: "
            + ", ".join(f"{name}: {count}" for name, count in summary.items())
        )
        with st.expander(f"Detections table ({len(det_df)})"):
            st.dataframe(det_df, hide_index=True, width="stretch")
    else:
        st.write("No objects detected above the confidence threshold.")

    st.download_button(
        "Download annotated video",
        data=output["video_bytes"],
        file_name=f"{stem}_{model_slug(model_label)}_detected.mp4",
        mime="video/mp4",
        key=f"dl_vid_{key_prefix}",
    )


def render_video_section(
    uploaded_file,
    idx: int,
    selected_models: list[str],
    mode: str,
    conf: float,
    iou: float,
    frame_stride: int,
):
    st.subheader(f"Video: {uploaded_file.name}")
    video_bytes = uploaded_file.getvalue()
    suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
    stem = Path(uploaded_file.name).stem

    if "video_results" not in st.session_state:
        st.session_state["video_results"] = {}

    run_clicked = st.button(
        f"Run detection on {uploaded_file.name}",
        key=f"run_vid_{idx}_{uploaded_file.name}",
    )

    cache_keys = {
        model_label: (uploaded_file.name, len(video_bytes), model_label, conf, iou, frame_stride)
        for model_label in selected_models
    }

    if run_clicked:
        for model_label in selected_models:
            key = cache_keys[model_label]
            progress = st.progress(0.0, text=f"Processing {uploaded_file.name} with {model_label}...")
            try:
                result = run_video_prediction(
                    model_label=model_label,
                    video_bytes=video_bytes,
                    suffix=suffix,
                    conf=conf,
                    iou=iou,
                    frame_stride=frame_stride,
                    progress_callback=lambda p, bar=progress, lbl=model_label: bar.progress(
                        p, text=f"Processing {uploaded_file.name} with {lbl}... {int(p * 100)}%"
                    ),
                )
                st.session_state["video_results"][key] = result
            finally:
                progress.empty()

    has_any_result = any(key in st.session_state["video_results"] for key in cache_keys.values())
    if not has_any_result:
        st.video(video_bytes)
        st.info("Click the button above to run detection on this video.")
        return

    if mode == "Single model":
        model_label = selected_models[0]
        output = st.session_state["video_results"].get(cache_keys[model_label])
        if output is not None:
            col1, col2 = st.columns(2)
            with col1:
                st.caption("Original video")
                st.video(video_bytes)
            with col2:
                st.caption(f"Prediction — {model_label}")
                render_video_result(output, stem, model_label, f"{idx}_{model_slug(model_label)}", conf, iou)
    else:
        with st.expander("Original video", expanded=False):
            st.video(video_bytes)
        cols = st.columns(2)
        for m_idx, model_label in enumerate(selected_models):
            output = st.session_state["video_results"].get(cache_keys[model_label])
            if output is None:
                continue
            with cols[m_idx % 2]:
                st.markdown(f"**{model_label}**")
                render_video_result(output, stem, model_label, f"{idx}_{model_slug(model_label)}", conf, iou)


def main():
    st.set_page_config(page_title="Animal Object Detection", layout="wide")
    st.title("Animal Object Detection")
    st.caption(
        "Upload one or more images or videos to run inference with the trained YOLO11n models "
        "(Human, bear, bird, cow, deer, dog, elephant, horse, sheep, zebra)."
    )

    available_models = [label for label, info in MODELS.items() if info["path"].exists()]
    if not available_models:
        st.error("No trained model weights (*.pt) were found in Training_v1/ or Training_v2/.")
        st.stop()

    with st.sidebar:
        st.header("Settings")
        mode = st.radio("Mode", ["Single model", "Compare all models"])

        if mode == "Single model":
            selected_models = [st.selectbox("Select model", available_models)]
        else:
            selected_models = available_models

        conf = st.slider("Confidence threshold", 0.05, 0.95, DEFAULT_CONF, 0.05)
        iou = st.slider("IoU threshold", 0.10, 0.95, DEFAULT_IOU, 0.05)
        frame_stride = DEFAULT_FRAME_STRIDE

        metrics_df = load_metrics()
        if not metrics_df.empty:
            with st.expander("Model evaluation metrics"):
                cols = ["label", "precision_%", "recall_%", "f1_score_%", "mAP50_%", "mAP50-95_%"]
                st.dataframe(
                    metrics_df[[c for c in cols if c in metrics_df.columns]].rename(
                        columns={
                            "label": "Model",
                            "precision_%": "P (%)",
                            "recall_%": "R (%)",
                            "f1_score_%": "F1 (%)",
                            "mAP50_%": "mAP50 (%)",
                            "mAP50-95_%": "mAP50-95 (%)",
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                )

    uploaded_files = st.file_uploader(
        "Upload images or videos",
        type=ALL_TYPES,
        accept_multiple_files=True,
    )
    if not uploaded_files:
        st.info(
            "Upload one or more images (JPG, PNG, WEBP, BMP) or videos "
            "(MP4, MOV, AVI, MKV, WEBM, M4V) to start detection."
        )
        return

    images = [f for f in uploaded_files if file_ext(f.name) in IMAGE_TYPES]
    videos = [f for f in uploaded_files if file_ext(f.name) in VIDEO_TYPES]
    st.caption(f"Loaded **{len(images)}** image(s) and **{len(videos)}** video(s).")

    for idx, img_file in enumerate(images):
        st.divider()
        render_image_section(img_file, idx, selected_models, mode, conf, iou)

    for idx, vid_file in enumerate(videos):
        st.divider()
        render_video_section(vid_file, idx, selected_models, mode, conf, iou, frame_stride)


if __name__ == "__main__":
    main()
