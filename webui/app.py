"""Streamlit interface for running ModFlows color transfer end-to-end."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import streamlit as st
import torch
from huggingface_hub import hf_hub_download

from src.encoder import Encoder
from src.inference import run_inference

DEFAULT_CHECKPOINT = "2024.04.28 14-08-55_merged_8195_encoder_epoch_700000.pt"
HUGGINGFACE_REPO = "MariaLarchenko/modflows_color_encoder"
CHECKPOINT_DIR = Path("checkpoints")
SESSION_KEY = "modflows_results"


@st.cache_resource(show_spinner=False)
def load_encoder(checkpoint_path: Path, device: torch.device) -> Encoder:
    """Load the encoder weights once and cache the instance across reruns.

    Args:
        checkpoint_path: Location of the encoder checkpoint file.
        device: Torch device used to host the model.

    Returns:
        Encoder: Fully initialized encoder moved onto ``device``.
    """

    encoder = Encoder(k_dim=8195, input_dim=4, hidden=1024, output_dim=3, device=device)
    weights = torch.load(checkpoint_path, map_location=device)
    encoder.load_state_dict(weights)
    encoder.to(device)
    encoder.eval()
    return encoder


def download_default_checkpoint() -> Path:
    """Fetch the published encoder checkpoint from Hugging Face Hub.

    The file is stored under ``checkpoints/`` to align with the command-line
    scripts. Existing downloads are reused to avoid redundant transfers.

    Returns:
        Path: Local path of the downloaded checkpoint file.
    """

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_path = hf_hub_download(
        repo_id=HUGGINGFACE_REPO,
        filename=DEFAULT_CHECKPOINT,
        local_dir=str(CHECKPOINT_DIR),
        local_dir_use_symlinks=False,
    )
    return Path(downloaded_path)


def _save_upload(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile) -> Path:
    """Persist an uploaded Streamlit file to a temporary location.

    Args:
        uploaded_file: File provided via ``st.file_uploader``.

    Returns:
        Path: Location of the temporary copy.
    """

    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(uploaded_file.getbuffer())
        return Path(handle.name)


def _prepare_inputs(
    content_upload: Optional[st.runtime.uploaded_file_manager.UploadedFile],
    style_upload: Optional[st.runtime.uploaded_file_manager.UploadedFile],
    content_path: Optional[Path],
    style_path: Optional[Path],
) -> Tuple[Optional[Path], Optional[Path]]:
    """Resolve image inputs provided via uploaders or existing paths.

    Args:
        content_upload: Uploaded content image, if present.
        style_upload: Uploaded style image, if present.
        content_path: Absolute or relative path to a content image on disk.
        style_path: Absolute or relative path to a style image on disk.

    Returns:
        Tuple[Optional[Path], Optional[Path]]: Concrete paths to feed into the
        inference pipeline. ``None`` is returned for any missing entry.
    """

    resolved_content = None
    resolved_style = None

    if content_upload is not None:
        resolved_content = _save_upload(content_upload)
    elif content_path:
        resolved_content = Path(content_path).expanduser().resolve()

    if style_upload is not None:
        resolved_style = _save_upload(style_upload)
    elif style_path:
        resolved_style = Path(style_path).expanduser().resolve()

    return resolved_content, resolved_style


def _validate_inputs(content_im: Optional[Path], style_im: Optional[Path]) -> bool:
    """Check that both content and style images exist before inference.

    Args:
        content_im: Path to the content image on disk.
        style_im: Path to the style reference image on disk.

    Returns:
        bool: ``True`` when both files exist and are readable.
    """

    if content_im is None or style_im is None:
        st.error("Please provide both content and style images before running.")
        return False
    if not content_im.exists():
        st.error(f"Content image not found: {content_im}")
        return False
    if not style_im.exists():
        st.error(f"Style image not found: {style_im}")
        return False
    return True


def main() -> None:
    """Render and operate the Streamlit dashboard."""

    st.set_page_config(page_title="ModFlows Color Transfer", layout="wide")
    st.title("ModFlows Web Control Panel")
    st.write(
        "Upload a content image and a style reference, pick your settings, and run "
        "the pretrained ModFlows encoder directly from your browser."
    )

    if SESSION_KEY not in st.session_state:
        st.session_state[SESSION_KEY] = None

    st.sidebar.header("1. Runtime and checkpoints")
    default_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_choice = st.sidebar.selectbox(
        "Compute device",
        options=["auto", "cpu", "cuda"],
        format_func=lambda x: f"{x} (detected)" if x == "auto" else x,
        index=0,
    )
    if device_choice == "auto":
        device = default_device
    elif device_choice == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    st.sidebar.caption(f"Active device: {device}")

    if device_choice == "cuda" and not torch.cuda.is_available():
        st.sidebar.warning("CUDA was requested but is not available. Falling back to CPU.")

    checkpoint_area = st.sidebar.expander("Checkpoint", expanded=True)
    with checkpoint_area:
        st.markdown(
            "The app expects the published encoder weights. Use the button below to "
            "download them automatically or point the loader to an existing file."
        )
        checkpoint_path_input = st.text_input(
            "Checkpoint path",
            value=str(CHECKPOINT_DIR / DEFAULT_CHECKPOINT),
            help="Local file containing the encoder weights.",
            key="checkpoint_path",
        )
        if st.button("Download official checkpoint", use_container_width=True):
            with st.spinner("Fetching weights from Hugging Face Hub…"):
                try:
                    downloaded_path = download_default_checkpoint()
                    st.success(f"Downloaded to {downloaded_path}")
                    st.session_state.checkpoint_path = str(downloaded_path)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Download failed: {exc}")
        if not Path(checkpoint_path_input).expanduser().exists():
            st.info(
                "Checkpoint file not found yet. Use the download button above or "
                "update the path to an existing encoder file before running."
            )

    st.sidebar.header("2. Inference settings")
    steps = st.sidebar.slider("Flow steps", min_value=2, max_value=100, value=8)
    strength = st.sidebar.slider(
        "Effect strength", min_value=0.1, max_value=1.0, value=1.0, step=0.05
    )
    compress = st.sidebar.selectbox(
        "Resize content before processing",
        options=["No compression", "Half (2x)", "Quarter (4x)"]
    )
    crop = st.sidebar.checkbox("Center-crop to square", value=False)

    st.header("Select your images")
    st.write(
        "You can upload new images or point to files already stored on disk. "
        "When choosing on-disk files, provide matching content and style images of the same dimensions for best results."
    )
    col_upload, col_paths = st.columns(2)
    with col_upload:
        content_upload = st.file_uploader(
            "Content image", type=["png", "jpg", "jpeg"], key="content_uploader"
        )
        style_upload = st.file_uploader(
            "Style image", type=["png", "jpg", "jpeg"], key="style_uploader"
        )
    with col_paths:
        content_path_text = st.text_input(
            "Content image path (optional)", value=""
        )
        style_path_text = st.text_input(
            "Style image path (optional)", value=""
        )

    content_im, style_im = _prepare_inputs(
        content_upload,
        style_upload,
        Path(content_path_text) if content_path_text else None,
        Path(style_path_text) if style_path_text else None,
    )

    preview_cols = st.columns(2)
    with preview_cols[0]:
        st.caption("Content preview")
        if content_im and content_im.exists():
            st.image(str(content_im))
        else:
            st.info("Upload or select a content image to preview it here.")
    with preview_cols[1]:
        st.caption("Style preview")
        if style_im and style_im.exists():
            st.image(str(style_im))
        else:
            st.info("Upload or select a style image to preview it here.")

    if st.button("Run color transfer", type="primary", use_container_width=True):
        if not _validate_inputs(content_im, style_im):
            st.stop()
        checkpoint_path = Path(checkpoint_path_input).expanduser().resolve()
        if not checkpoint_path.exists():
            if checkpoint_path.name == DEFAULT_CHECKPOINT:
                with st.spinner("Checkpoint missing. Downloading the official weights…"):
                    try:
                        checkpoint_path = download_default_checkpoint()
                        st.session_state.checkpoint_path = str(checkpoint_path)
                        st.toast("Checkpoint downloaded. Proceeding with inference.")
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Automatic download failed: {exc}")
                        st.stop()
            else:
                st.error(f"Checkpoint not found: {checkpoint_path}")
                st.stop()

        with st.spinner("Loading encoder and running inference…"):
            encoder = load_encoder(checkpoint_path, device)
            compress_factor: Optional[float]
            if compress == "Half (2x)":
                compress_factor = 2.0
            elif compress == "Quarter (4x)":
                compress_factor = 4.0
            else:
                compress_factor = False

            try:
                resized, latent, styled, reference = run_inference(
                    encoder,
                    device,
                    str(content_im),
                    str(style_im),
                    enc_steps=steps,
                    strength=strength,
                    compress=compress_factor,
                    crop=crop,
                )
                st.session_state[SESSION_KEY] = {
                    "content": resized,
                    "latent": latent,
                    "styled": styled,
                    "style": reference,
                }
            except Exception as exc:  # noqa: BLE001
                st.error(
                    "Inference failed. Please double-check the checkpoint and image "
                    f"files. Details: {exc}"
                )
                st.stop()

        st.success("Done! Preview and download your results below.")

    if st.session_state[SESSION_KEY]:
        results = st.session_state[SESSION_KEY]
        st.subheader("Outputs")
        show_cols = st.columns(4)
        for col, label, im in zip(
            show_cols,
            ["Content", "Latent", "Stylized", "Style reference"],
            [results["content"], results["latent"], results["styled"], results["style"]],
        ):
            with col:
                st.caption(label)
                st.image(im)

        with st.expander("Download stylized image"):
            buffer = io.BytesIO()
            results["styled"].save(buffer, format="PNG")
            buffer.seek(0)
            st.download_button(
                "Download PNG",
                data=buffer,
                file_name="modflows_stylized.png",
                mime="image/png",
                use_container_width=True,
            )

    st.markdown("---")
    st.caption(
        "Tip: For faster experimentation on CPUs, enable compression or reduce the number of flow steps."
    )


if __name__ == "__main__":
    main()
