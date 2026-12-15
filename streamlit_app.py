"""Streamlit Cloud reviewer interface for Paragraph Provenance (DeBERTa-v3-base).

Deploy on Streamlit Community Cloud with main file `streamlit_app.py`.
For private repositories, configure `GITHUB_TOKEN` (fine-grained read-only Contents permission)
in Streamlit Cloud -> Settings -> Secrets so the app can download the `v1.0-deberta` release
archive once and cache it on disk.

Run locally with:
    uv run --extra deberta streamlit run streamlit_app.py
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import streamlit as st

from paragraph_provenance.app import APP_CSS, render_disclaimer_html
from paragraph_provenance.assessment import DISCLAIMER
from paragraph_provenance.cloud import (
    DEFAULT_ASSET_NAME,
    DEFAULT_GITHUB_REPO,
    DEFAULT_RELEASE_TAG,
    CloudModelConfig,
    assess_uploaded_or_pasted,
    load_cloud_deberta,
)

HOSTED_NOTICE = (
    "Hosted Streamlit Cloud demo — text submitted here is processed on Streamlit's server. "
    "For confidential student submissions that must never leave your computer, run the local-only "
    "reviewer app (`uv run --extra deberta python -m paragraph_provenance.app`)."
)


def _get_setting(name: str, default: str | None = None) -> str | None:
    try:
        if name in st.secrets:
            value = str(st.secrets[name]).strip()
            if value:
                return value
    except Exception:
        pass
    value = os.environ.get(name, "").strip()
    return value or default


def _build_cloud_config() -> CloudModelConfig:
    local_dir_raw = _get_setting("MODEL_DIR")
    cache_root_raw = _get_setting("MODEL_CACHE_DIR")
    kwargs: dict[str, Any] = {
        "local_dir": Path(local_dir_raw) if local_dir_raw else None,
        "github_repo": _get_setting("GITHUB_REPO", DEFAULT_GITHUB_REPO) or DEFAULT_GITHUB_REPO,
        "release_tag": _get_setting("GITHUB_RELEASE_TAG", DEFAULT_RELEASE_TAG) or DEFAULT_RELEASE_TAG,
        "asset_name": _get_setting("GITHUB_ASSET_NAME", DEFAULT_ASSET_NAME) or DEFAULT_ASSET_NAME,
        "archive_url": _get_setting("MODEL_ARCHIVE_URL"),
        "github_token": _get_setting("GITHUB_TOKEN"),
        "expected_sha256": _get_setting("MODEL_ARCHIVE_SHA256"),
    }
    if cache_root_raw:
        kwargs["cache_root"] = Path(cache_root_raw)
    return CloudModelConfig(**kwargs)


@st.cache_resource(show_spinner="Downloading and loading DeBERTa-v3-base reviewer model...")
def _load_cached_model():
    config = _build_cloud_config()
    device = _get_setting("DEBERTA_DEVICE")
    dtype = _get_setting("DEBERTA_DTYPE", "float32") or "float32"
    batch_size = int(_get_setting("DEBERTA_BATCH_SIZE", "4") or "4")
    return load_cloud_deberta(config, device=device, dtype=dtype, batch_size=batch_size)


def main() -> None:
    st.set_page_config(
        page_title="Paragraph Provenance — DeBERTa Reviewer",
        page_icon="📝",
        layout="wide",
    )
    st.markdown(f"<style>{APP_CSS}</style>", unsafe_allow_html=True)

    st.title("Paragraph Provenance")
    st.markdown(render_disclaimer_html(DISCLAIMER), unsafe_allow_html=True)
    st.caption(HOSTED_NOTICE)

    try:
        scorer, settings, model_dir, metadata = _load_cached_model()
    except Exception as exc:
        st.error(f"Model could not be loaded: {exc}")
        st.stop()

    with st.sidebar:
        st.header("Loaded Model")
        st.markdown(
            f"- **Scorer:** DeBERTa-v3-base (`{model_dir.name}`)\n"
            f"- **Device:** `{scorer.device}`\n"
            f"- **Temperature:** `{settings.temperature:.4f}`\n"
            f"- **Minimum words:** `{settings.minimum_words}`\n"
            f"- **Smoothing stay prob:** `{settings.smoothing.stay_probability:.4f}`"
            if settings.smoothing is not None
            else f"- **Scorer:** DeBERTa-v3-base (`{model_dir.name}`)\n"
            f"- **Device:** `{scorer.device}`\n"
            f"- **Temperature:** `{settings.temperature:.4f}`\n"
            f"- **Minimum words:** `{settings.minimum_words}`\n"
            "- **Smoothing:** disabled"
        )
        if settings.length_thresholds:
            bands = ", ".join(f"{w}+w: {t:.4f}" for w, t in settings.length_thresholds)
            st.caption(f"Length-band AI thresholds: {bands}")
        st.divider()
        st.subheader("Validation Summary")
        st.markdown(
            "- **ICNALE release criterion:** **PASS** (`0/336` independent writers falsely accused; "
            "95% upper bound `0.89% ≤ 1.00%`; `0/1,259` on the full held-out ICNALE report half, "
            "95% upper bound `0.24%`).\n"
            "- **Pilot gate disclosure (ADR-0005):** Pre-registered pilot gate failed rule (i) on the "
            "register/readability confound (`0.524` on full test vs `≤ 0.45` cap); DeBERTa reaches "
            "`0.941` macro-F1 on test (`+0.417` margin)."
        )
        dataset_hash = str(metadata.get("dataset_hash", ""))
        if dataset_hash:
            st.caption(f"Dataset hash: `{dataset_hash[:16]}…`")

    left, right = st.columns([2, 1])
    with left:
        pasted_text = st.text_area(
            "Paste student prose",
            height=260,
            placeholder="Paste paragraphs separated by blank lines, or upload a .txt or .docx Document on the right.",
        )
    with right:
        uploaded = st.file_uploader(
            "Upload .txt or .docx Document (PDF is refused)",
            type=["txt", "docx", "pdf"],
            accept_multiple_files=False,
        )
        assess_clicked = st.button("Assess Document", type="primary", use_container_width=True)

    if assess_clicked:
        with st.spinner("Assessing paragraphs with DeBERTa..."):
            uploaded_name = uploaded.name if uploaded is not None else None
            uploaded_bytes = uploaded.getvalue() if uploaded is not None else None
            result_html = assess_uploaded_or_pasted(
                pasted_text, uploaded_name, uploaded_bytes, scorer, settings,
            )
        st.session_state["last_assessment_html"] = result_html

    if "last_assessment_html" in st.session_state:
        st.divider()
        st.subheader("Assessment")
        st.markdown(st.session_state["last_assessment_html"], unsafe_allow_html=True)


if __name__ == "__main__":
    main()
