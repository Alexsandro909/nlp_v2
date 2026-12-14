"""Local-only Gradio reviewer app over `assess` (ticket 11).

Run locally with one command:
    uv run python -m paragraph_provenance.app
or with a specific saved model:
    uv run --extra deberta python -m paragraph_provenance.app --model-dir artifacts/full/deberta
"""
import argparse
import html
import importlib.util
import json
import os
import pickle
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Disable Gradio analytics/telemetry before importing Gradio so nothing leaves the machine.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

from .assessment import (
    DECISION_FILE,
    DISCLAIMER,
    BlockAssessment,
    DecisionSettings,
    DocumentAssessment,
    InconclusiveReason,
    assess,
)
from .documents import DocumentError
from .scoring import Scorer


LOCAL_HOST = "127.0.0.1"
DEFAULT_PORT = 7860

INCONCLUSIVE_EXPLANATIONS: dict[InconclusiveReason, str] = {
    "too-short": "Too short to judge (below minimum Paragraph length).",
    "low-confidence": "Low confidence (evidence is below the decision threshold).",
}

_VERDICT_CLASS = {
    "Human": "pp-verdict-human",
    "Claude": "pp-verdict-claude",
    "ChatGPT": "pp-verdict-chatgpt",
    "Inconclusive": "pp-verdict-inconclusive",
}

APP_CSS = """
.pp-assessment, .pp-error-wrap {
    display: flex;
    flex-direction: column;
    gap: 0.75rem;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
.pp-disclaimer {
    padding: 0.75rem 1rem;
    border-radius: 8px;
    border: 1px solid #94a3b8;
    background: #f8fafc;
    color: #1e293b;
    font-size: 0.92rem;
    line-height: 1.45;
}
.pp-local-note {
    font-size: 0.85rem;
    color: #475569;
    margin-top: 0.25rem;
}
.pp-ai-family {
    padding: 0.75rem 1rem;
    border-radius: 8px;
    font-size: 0.98rem;
    border-left: 5px solid #475569;
}
.pp-family-claude {
    background: #fff7ed;
    border-left-color: #c2410c;
    color: #7c2d12;
}
.pp-family-chatgpt {
    background: #eef2ff;
    border-left-color: #4338ca;
    color: #312e81;
}
.pp-blocks {
    display: flex;
    flex-direction: column;
    gap: 0.65rem;
}
.pp-block {
    padding: 0.85rem 1rem;
    border-radius: 8px;
    border: 1px solid #e2e8f0;
    border-left-width: 5px;
    color: #0f172a;
}
.pp-verdict-human {
    background: #f0fdf4;
    border-color: #bbf7d0;
    border-left-color: #15803d;
}
.pp-verdict-claude {
    background: #fff7ed;
    border-color: #fed7aa;
    border-left-color: #c2410c;
}
.pp-verdict-chatgpt {
    background: #eef2ff;
    border-color: #c7d2fe;
    border-left-color: #4338ca;
}
.pp-verdict-inconclusive {
    background: #fefce8;
    border: 1px dashed #ca8a04;
    border-left: 5px dashed #ca8a04;
}
.pp-not-assessed {
    background: #f1f5f9;
    border: 1px dotted #94a3b8;
    border-left: 5px dotted #64748b;
    color: #475569;
}
.pp-block-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
}
.pp-badge {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
}
.pp-badge-human { background: #15803d; color: #ffffff; }
.pp-badge-claude { background: #c2410c; color: #ffffff; }
.pp-badge-chatgpt { background: #4338ca; color: #ffffff; }
.pp-badge-inconclusive { background: #a16207; color: #ffffff; }
.pp-badge-not-assessed { background: #64748b; color: #ffffff; }
.pp-confidence, .pp-meta {
    font-size: 0.85rem;
    color: #334155;
    font-weight: 500;
}
.pp-reason {
    font-size: 0.86rem;
    color: #854d0e;
    margin-bottom: 0.4rem;
}
.pp-block-text {
    margin: 0;
    line-height: 1.55;
    white-space: pre-wrap;
}
.pp-not-assessed .pp-block-text {
    font-style: italic;
}
.pp-error {
    padding: 0.85rem 1rem;
    border-radius: 8px;
    border: 1px solid #fca5a5;
    border-left: 5px solid #b91c1c;
    background: #fef2f2;
    color: #7f1d1d;
    font-weight: 500;
}
"""


def _format_confidence(confidence: float) -> str:
    return f"{confidence:.2f} ({confidence * 100:.0f}%)"


def _render_block_html(item: BlockAssessment) -> str:
    body = html.escape(item.block.text)
    if item.block.not_assessed or item.verdict is None:
        kind = html.escape(item.block.kind)
        return (
            '<div class="pp-block pp-not-assessed">'
            '<div class="pp-block-header">'
            '<span class="pp-badge pp-badge-not-assessed">Not assessed</span>'
            f'<span class="pp-meta">{kind}</span>'
            "</div>"
            f'<p class="pp-block-text">{body}</p>'
            "</div>"
        )

    css_class = _VERDICT_CLASS[item.verdict]
    badge_class = f"pp-badge-{item.verdict.lower()}"
    verdict = html.escape(item.verdict)
    confidence_html = (
        f'<span class="pp-confidence">Confidence: {_format_confidence(item.confidence)}</span>'
        if item.confidence is not None
        else ""
    )
    reason_html = ""
    if item.verdict == "Inconclusive" and item.reason is not None:
        explanation = html.escape(INCONCLUSIVE_EXPLANATIONS[item.reason])
        reason_code = html.escape(item.reason)
        reason_html = f'<div class="pp-reason">Reason ({reason_code}): {explanation}</div>'

    return (
        f'<div class="pp-block {css_class}">'
        '<div class="pp-block-header">'
        f'<span class="pp-badge {badge_class}">{verdict}</span>'
        f"{confidence_html}"
        "</div>"
        f"{reason_html}"
        f'<p class="pp-block-text">{body}</p>'
        "</div>"
    )


def render_disclaimer_html(disclaimer: str = DISCLAIMER) -> str:
    return f'<div class="pp-disclaimer" role="note">{html.escape(disclaimer)}</div>'


def render_error_html(message: str, disclaimer: str = DISCLAIMER) -> str:
    """Render a clear reviewer-facing error message alongside the fixed disclaimer."""
    return (
        '<div class="pp-error-wrap">'
        f"{render_disclaimer_html(disclaimer)}"
        f'<div class="pp-error" role="alert">{html.escape(message)}</div>'
        "</div>"
    )


def render_assessment_html(assessment: DocumentAssessment) -> str:
    """Render a DocumentAssessment as self-contained HTML for the reviewer UI."""
    parts = [render_disclaimer_html(assessment.disclaimer)]
    if assessment.ai_family is not None:
        family = html.escape(assessment.ai_family)
        family_class = f"pp-family-{assessment.ai_family.lower()}"
        confidence = (
            f" &mdash; Confidence: {_format_confidence(assessment.ai_family_confidence)}"
            if assessment.ai_family_confidence is not None
            else ""
        )
        parts.append(
            f'<div class="pp-ai-family {family_class}">'
            f"<strong>Document AI family:</strong> {family}{confidence}"
            "</div>"
        )
    parts.append('<div class="pp-blocks">')
    parts.extend(_render_block_html(item) for item in assessment.blocks)
    parts.append("</div>")
    return '<div class="pp-assessment">' + "".join(parts) + "</div>"


def _uploaded_path(uploaded_file: str | os.PathLike[str] | Any | None) -> Path | None:
    if uploaded_file is None:
        return None
    if isinstance(uploaded_file, os.PathLike):
        return Path(uploaded_file)
    if isinstance(uploaded_file, str):
        return Path(uploaded_file) if uploaded_file.strip() else None
    name = getattr(uploaded_file, "name", None)
    return Path(name) if name else None


def review_document(
    pasted_text: str | None,
    uploaded_file: str | os.PathLike[str] | Any | None,
    scorer: Scorer,
    settings: DecisionSettings,
) -> str:
    """Assess pasted text or an uploaded file and return rendered HTML (or a clear error)."""
    file_path = _uploaded_path(uploaded_file)
    source: str | Path
    if file_path is not None:
        source = file_path
    elif pasted_text and pasted_text.strip():
        source = pasted_text
    else:
        return render_error_html("Paste student text or upload a .txt or .docx file to assess.")

    try:
        assessment = assess(source, scorer, settings)
    except (DocumentError, ValueError, OSError) as exc:
        return render_error_html(str(exc))
    return render_assessment_html(assessment)


def launch_kwargs(*, port: int = DEFAULT_PORT) -> dict[str, Any]:
    """Local-only Gradio launch options (127.0.0.1, share=False, no external features)."""
    return {
        "server_name": LOCAL_HOST,
        "server_port": port,
        "share": False,
        "enable_monitoring": False,
        "ssr_mode": False,
        "pwa": False,
        "css": APP_CSS,
    }


def build_app(scorer: Scorer, settings: DecisionSettings, *, model_label: str = ""):
    """Build the local Gradio Blocks interface over `assess`."""
    import gradio as gr

    model_note = f" Loaded Scorer: {html.escape(model_label)}." if model_label else ""
    header_html = (
        f"{render_disclaimer_html(DISCLAIMER)}"
        f'<div class="pp-local-note">Runs locally only on {LOCAL_HOST}; '
        f"student Documents never leave this machine.{model_note}</div>"
    )

    with gr.Blocks(analytics_enabled=False, title="Paragraph Provenance") as demo:
        gr.Markdown("# Paragraph Provenance — Local Reviewer")
        gr.HTML(header_html)

        with gr.Row():
            with gr.Column(scale=2):
                pasted = gr.Textbox(
                    label="Paste student text",
                    placeholder="Paste paragraphs here, or upload a .txt or .docx Document on the right.",
                    lines=12,
                )
            with gr.Column(scale=1):
                uploaded = gr.File(
                    label="Upload .txt or .docx Document (PDF is refused)",
                    file_count="single",
                    type="filepath",
                )
                assess_button = gr.Button("Assess Document", variant="primary")
                clear_button = gr.Button("Clear")

        output = gr.HTML(label="Assessment", value=render_disclaimer_html(DISCLAIMER))

        assess_button.click(
            fn=lambda text, file: review_document(text, file, scorer, settings),
            inputs=[pasted, uploaded],
            outputs=output,
        )
        clear_button.click(
            fn=lambda: ("", None, render_disclaimer_html(DISCLAIMER)),
            inputs=[],
            outputs=[pasted, uploaded, output],
        )
    return demo


def _has_deberta_runtime() -> bool:
    return all(importlib.util.find_spec(name) for name in ("torch", "transformers", "sentencepiece"))


def _load_tfidf_settings(base_dir: Path) -> DecisionSettings:
    if (base_dir / DECISION_FILE).is_file():
        return DecisionSettings.load(base_dir)
    comparison = base_dir / "scorer-comparison.json"
    if comparison.is_file():
        payload = json.loads(comparison.read_text(encoding="utf-8"))
        band = payload.get("results", {}).get("tfidf", {}).get("band_settings")
        if band:
            return DecisionSettings(**band)
    return DecisionSettings()


def _load_from_path(model_path: Path, *, device: str | None = None) -> tuple[Scorer, DecisionSettings, str]:
    if model_path.is_dir() and (model_path / "training.json").is_file():
        if not _has_deberta_runtime():
            raise RuntimeError(
                f"'{model_path}' is a DeBERTa model directory, which requires the deberta extra: "
                "uv run --extra deberta python -m paragraph_provenance.app"
            )
        from .deberta import DebertaScorer

        scorer = DebertaScorer.load(model_path, device=device)
        settings = (
            DecisionSettings.load(model_path)
            if (model_path / DECISION_FILE).is_file()
            else DecisionSettings()
        )
        return scorer, settings, f"DeBERTa ({model_path})"

    pickle_path = model_path / "models.pkl" if model_path.is_dir() else model_path
    if pickle_path.is_file() and pickle_path.suffix == ".pkl":
        with pickle_path.open("rb") as handle:
            payload = pickle.load(handle)
        scorer = payload["scorers"]["tfidf"] if isinstance(payload, dict) and "scorers" in payload else payload
        settings = _load_tfidf_settings(pickle_path.parent)
        return scorer, settings, f"TF-IDF ({pickle_path})"

    raise FileNotFoundError(
        f"No supported Scorer found at '{model_path}'. "
        "Pass a DeBERTa model directory (containing training.json) or a models.pkl file."
    )


def load_model(model_path: Path | None = None, *, device: str | None = None) -> tuple[Scorer, DecisionSettings, str]:
    """Load a local Scorer and its saved DecisionSettings."""
    if model_path is not None:
        return _load_from_path(model_path, device=device)

    candidates = [
        Path("artifacts/full/deberta"),
        Path("artifacts/full/models.pkl"),
        Path("artifacts/pilot/deberta"),
        Path("artifacts/pilot/models.pkl"),
    ]
    for candidate in candidates:
        if candidate.is_dir() and (candidate / "training.json").is_file() and not _has_deberta_runtime():
            continue
        if candidate.exists():
            return _load_from_path(candidate, device=device)

    raise FileNotFoundError(
        "No trained model found under artifacts/full or artifacts/pilot. "
        "Pass --model-dir PATH pointing to a saved DeBERTa directory or models.pkl file."
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the local Paragraph Provenance reviewer app.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Path to a saved DeBERTa model directory or models.pkl file (auto-discovers artifacts/full by default).",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Local port (default: {DEFAULT_PORT}).")
    parser.add_argument("--device", type=str, default=None, help="Device for DeBERTa (e.g. cpu or cuda).")
    args = parser.parse_args(argv)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    scorer, settings, label = load_model(args.model_dir, device=args.device)
    demo = build_app(scorer, settings, model_label=label)
    demo.launch(**launch_kwargs(port=args.port))


if __name__ == "__main__":
    main()
