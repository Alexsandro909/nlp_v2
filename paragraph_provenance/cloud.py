"""Cloud model download, safe caching, and submission helper for Streamlit Cloud deployment.

Resolves the fine-tuned DeBERTa model directory from:
1. A local directory (`MODEL_DIR` or `artifacts/full/deberta`) when already present on disk.
2. A cached extraction directory populated from a GitHub Release asset (`Alexsandro909/nlp_v2`
   tag `v1.0-deberta` by default) or an explicit `MODEL_ARCHIVE_URL`.

Private GitHub Releases are fetched through the GitHub REST API with `GITHUB_TOKEN` (fine-grained
token with `Contents: Read` permission), stripping the Authorization header automatically when
redirected to GitHub's signed CDN download host.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .app import render_assessment_html, render_error_html
from .assessment import DECISION_FILE, DecisionSettings, assess
from .documents import DocumentError
from .scoring import Scorer

DEFAULT_GITHUB_REPO = "Alexsandro909/nlp_v2"
DEFAULT_RELEASE_TAG = "v1.0-deberta"
DEFAULT_ASSET_NAME = "deberta-full-fp16.tar.gz"
DEFAULT_ARCHIVE_SHA256 = "b18161b8e178a8b45a0c23e2269402d57a7ff7b4f26360dbab60c88cd9c780ef"
DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "paragraph-provenance" / "models"
DEFAULT_LOCAL_CANDIDATES = (
    Path("artifacts/full/deberta"),
    Path("artifacts/pilot/deberta"),
)

REQUIRED_MODEL_FILES = (
    "config.json",
    DECISION_FILE,
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "training.json",
)


@dataclass(frozen=True)
class CloudModelConfig:
    """Configuration for locating or downloading the DeBERTa model archive."""

    local_dir: Path | None = None
    github_repo: str = DEFAULT_GITHUB_REPO
    release_tag: str = DEFAULT_RELEASE_TAG
    asset_name: str = DEFAULT_ASSET_NAME
    archive_url: str | None = None
    github_token: str | None = None
    expected_sha256: str | None = None
    cache_root: Path = DEFAULT_CACHE_ROOT
    api_base_url: str = "https://api.github.com"


class _CrossHostStripAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization when redirecting to a different host (e.g. GitHub API -> S3 CDN)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        old_host = urllib.parse.urlparse(req.full_url).hostname
        new_host = urllib.parse.urlparse(newurl).hostname
        if old_host != new_host:
            for key in list(redirected.headers):
                if key.lower() == "authorization":
                    del redirected.headers[key]
            for key in list(redirected.unredirected_hdrs):
                if key.lower() == "authorization":
                    del redirected.unredirected_hdrs[key]
        return redirected


def has_complete_model(model_dir: Path) -> bool:
    """Return True when every required DeBERTa artifact file exists in `model_dir`."""
    return model_dir.is_dir() and all((model_dir / name).is_file() for name in REQUIRED_MODEL_FILES)


def _github_headers(token: str | None, *, accept: str) -> dict[str, str]:
    headers = {
        "Accept": accept,
        "User-Agent": "paragraph-provenance-streamlit",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _resolve_github_release_asset_url(config: CloudModelConfig, opener: urllib.request.OpenerDirector) -> str:
    api_base = config.api_base_url.rstrip("/")
    release_url = f"{api_base}/repos/{config.github_repo}/releases/tags/{config.release_tag}"
    request = urllib.request.Request(
        release_url,
        headers=_github_headers(config.github_token, accept="application/vnd.github+json"),
    )
    try:
        with opener.open(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            raise RuntimeError(
                f"Could not access GitHub Release '{config.release_tag}' in '{config.github_repo}' "
                f"(HTTP {exc.code}). If the repository is private, add GITHUB_TOKEN (fine-grained "
                "token with Contents: Read permission) in Streamlit Cloud -> Settings -> Secrets."
            ) from exc
        raise RuntimeError(
            f"Failed to query GitHub Release '{config.release_tag}' (HTTP {exc.code})."
        ) from exc

    for asset in payload.get("assets", ()):
        if asset.get("name") == config.asset_name:
            return str(asset["url"])
    available = [str(asset.get("name", "")) for asset in payload.get("assets", ())]
    raise RuntimeError(
        f"Asset '{config.asset_name}' not found in release '{config.release_tag}' of "
        f"'{config.github_repo}'. Available assets: {', '.join(available) or 'none'}."
    )


def _download_file(
    url: str,
    dest: Path,
    opener: urllib.request.OpenerDirector,
    *,
    headers: dict[str, str],
) -> str:
    request = urllib.request.Request(url, headers=headers)
    digest = hashlib.sha256()
    with opener.open(request, timeout=300) as response, dest.open("wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            digest.update(chunk)
    return digest.hexdigest()


def _safe_extract_tar(archive_path: Path, target_dir: Path) -> None:
    target_resolved = target_dir.resolve()
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive.getmembers():
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"Refusing unsafe tar member: {member.name!r}")
            member_path = (target_dir / member.name).resolve()
            if not member_path.is_relative_to(target_resolved):
                raise ValueError(f"Refusing path-traversal tar member: {member.name!r}")
        archive.extractall(target_dir, filter="data")


def _locate_extracted_model_dir(root: Path) -> Path:
    if has_complete_model(root):
        return root
    for candidate in root.iterdir():
        if has_complete_model(candidate):
            return candidate
    missing = [name for name in REQUIRED_MODEL_FILES if not (root / name).is_file()]
    raise RuntimeError(
        f"Downloaded archive did not contain a complete DeBERTa directory (missing: {', '.join(missing)})."
    )


def ensure_model_dir(config: CloudModelConfig | None = None) -> Path:
    """Return a local directory containing the complete DeBERTa model, downloading once if needed."""
    cfg = config or CloudModelConfig()
    if cfg.local_dir is not None:
        if not has_complete_model(cfg.local_dir):
            raise FileNotFoundError(
                f"Configured MODEL_DIR '{cfg.local_dir}' is missing required DeBERTa files."
            )
        return cfg.local_dir

    for candidate in DEFAULT_LOCAL_CANDIDATES:
        if has_complete_model(candidate):
            return candidate

    safe_tag = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in cfg.release_tag)
    cache_dir = cfg.cache_root / safe_tag
    sha_marker = cache_dir / ".archive_sha256"
    expected_sha = cfg.expected_sha256
    if (
        expected_sha is None
        and cfg.archive_url is None
        and cfg.github_repo == DEFAULT_GITHUB_REPO
        and cfg.release_tag == DEFAULT_RELEASE_TAG
        and cfg.asset_name == DEFAULT_ASSET_NAME
    ):
        expected_sha = DEFAULT_ARCHIVE_SHA256
    if has_complete_model(cache_dir):
        if expected_sha is None or (
            sha_marker.is_file()
            and sha_marker.read_text(encoding="utf-8").strip().lower() == expected_sha.lower()
        ):
            return cache_dir
        shutil.rmtree(cache_dir, ignore_errors=True)

    cfg.cache_root.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(_CrossHostStripAuthRedirectHandler())

    with tempfile.TemporaryDirectory(dir=cfg.cache_root) as tmp:
        tmp_root = Path(tmp)
        archive_path = tmp_root / cfg.asset_name
        if cfg.archive_url:
            download_url = cfg.archive_url
            headers = _github_headers(cfg.github_token, accept="application/octet-stream")
        else:
            download_url = _resolve_github_release_asset_url(cfg, opener)
            headers = _github_headers(cfg.github_token, accept="application/octet-stream")

        actual_sha256 = _download_file(download_url, archive_path, opener, headers=headers)
        if expected_sha and actual_sha256.lower() != expected_sha.lower():
            raise RuntimeError(
                f"SHA-256 mismatch for '{cfg.asset_name}': expected {expected_sha}, "
                f"got {actual_sha256}."
            )

        extract_root = tmp_root / "extracted"
        extract_root.mkdir()
        _safe_extract_tar(archive_path, extract_root)
        extracted_model = _locate_extracted_model_dir(extract_root)
        (extracted_model / ".archive_sha256").write_text(actual_sha256 + "\n", encoding="utf-8")

        staging_dir = cfg.cache_root / f".staging-{safe_tag}-{os.getpid()}"
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        shutil.move(str(extracted_model), str(staging_dir))
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
        staging_dir.rename(cache_dir)

    return cache_dir


def load_cloud_deberta(
    config: CloudModelConfig | None = None,
    *,
    device: str | None = None,
    dtype: str = "float32",
    batch_size: int = 4,
) -> tuple[Scorer, DecisionSettings, Path, dict[str, Any]]:
    """Download (if needed) and load the fine-tuned DeBERTa Scorer and calibrated DecisionSettings."""
    from .deberta import TRAINING_FILE, DebertaScorer

    model_dir = ensure_model_dir(config)
    scorer = DebertaScorer.load(model_dir, device=device, dtype=dtype, batch_size=batch_size)
    settings = DecisionSettings.load(model_dir)
    metadata = json.loads((model_dir / TRAINING_FILE).read_text(encoding="utf-8"))
    return scorer, settings, model_dir, metadata


def assess_uploaded_or_pasted(
    pasted_text: str | None,
    uploaded_name: str | None,
    uploaded_bytes: bytes | None,
    scorer: Scorer,
    settings: DecisionSettings,
) -> str:
    """Assess pasted text or uploaded file bytes via `assess()` and return rendered HTML."""
    if uploaded_name and uploaded_bytes is not None:
        safe_name = Path(uploaded_name).name or "submission.txt"
        with tempfile.TemporaryDirectory() as tmp:
            temp_path = Path(tmp) / safe_name
            temp_path.write_bytes(uploaded_bytes)
            try:
                assessment = assess(temp_path, scorer, settings)
            except (DocumentError, ValueError, OSError) as exc:
                return render_error_html(str(exc))
        return render_assessment_html(assessment)

    if pasted_text and pasted_text.strip():
        try:
            assessment = assess(pasted_text, scorer, settings)
        except (DocumentError, ValueError, OSError) as exc:
            return render_error_html(str(exc))
        return render_assessment_html(assessment)

    return render_error_html("Paste student text or upload a .txt or .docx file to assess.")
