import hashlib
import http.server
import importlib.util
import io
import json
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from docx import Document

from paragraph_provenance.assessment import DISCLAIMER, DecisionSettings
from paragraph_provenance.cloud import (
    REQUIRED_MODEL_FILES,
    CloudModelConfig,
    assess_uploaded_or_pasted,
    ensure_model_dir,
)
from paragraph_provenance.scoring import ParagraphScore
from tests.support import StubScorer

HAS_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "sentencepiece"))


def _make_model_tarball(dest: Path, *, traversal: bool = False) -> str:
    with tarfile.open(dest, "w:gz") as tar:
        if traversal:
            info = tarfile.TarInfo("../escape.txt")
            data = b"nope"
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            return hashlib.sha256(dest.read_bytes()).hexdigest()
        for name in REQUIRED_MODEL_FILES:
            payload = (
                json.dumps({"ai_threshold": 0.9, "human_threshold": 0.5}).encode("utf-8")
                if name == "decision.json"
                else b"{}"
            )
            info = tarfile.TarInfo(f"deberta/{name}")
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return hashlib.sha256(dest.read_bytes()).hexdigest()


class CloudModelLoaderTests(unittest.TestCase):
    def test_ensure_model_dir_uses_explicit_local_dir_and_rejects_incomplete_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in REQUIRED_MODEL_FILES:
                (root / name).write_text("{}", encoding="utf-8")
            resolved = ensure_model_dir(CloudModelConfig(local_dir=root))
            self.assertEqual(resolved, root)

            incomplete = root / "incomplete"
            incomplete.mkdir()
            with self.assertRaises(FileNotFoundError):
                ensure_model_dir(CloudModelConfig(local_dir=incomplete))

    def test_ensure_model_dir_downloads_from_github_release_api_verifies_sha256_and_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tarball = root / "deberta-test.tar.gz"
            expected_sha = _make_model_tarball(tarball)
            tarball_bytes = tarball.read_bytes()
            cache_root = root / "cache"

            requests_seen: list[tuple[str, str | None, str | None]] = []

            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    pass

                def do_GET(self):
                    requests_seen.append((
                        self.path,
                        self.headers.get("Authorization"),
                        self.headers.get("Accept"),
                    ))
                    if self.path == "/repos/owner/repo/releases/tags/v1-test":
                        body = json.dumps({
                            "assets": [{
                                "name": "deberta-test.tar.gz",
                                "url": f"http://127.0.0.1:{self.server.server_port}/assets/42",
                            }],
                        }).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    elif self.path == "/assets/42":
                        # Redirect to localhost (distinct hostname from 127.0.0.1) to test auth stripping.
                        self.send_response(302)
                        self.send_header(
                            "Location",
                            f"http://localhost:{self.server.server_port}/cdn/deberta-test.tar.gz",
                        )
                        self.end_headers()
                    elif self.path == "/cdn/deberta-test.tar.gz":
                        self.send_response(200)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Length", str(len(tarball_bytes)))
                        self.end_headers()
                        self.wfile.write(tarball_bytes)
                    else:
                        self.send_response(404)
                        self.end_headers()

            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                config = CloudModelConfig(
                    github_repo="owner/repo",
                    release_tag="v1-test",
                    asset_name="deberta-test.tar.gz",
                    github_token="secret-token",
                    expected_sha256=expected_sha,
                    cache_root=cache_root,
                    api_base_url=f"http://127.0.0.1:{server.server_port}",
                )
                with patch("paragraph_provenance.cloud.DEFAULT_LOCAL_CANDIDATES", ()):
                    model_dir = ensure_model_dir(config)
                    self.assertTrue(all((model_dir / name).is_file() for name in REQUIRED_MODEL_FILES))
                    self.assertEqual(len(requests_seen), 3)
                    # Auth header sent to GitHub API endpoints, stripped on cross-host CDN redirect.
                    self.assertEqual(requests_seen[0][1], "Bearer secret-token")
                    self.assertEqual(requests_seen[1][1], "Bearer secret-token")
                    self.assertIsNone(requests_seen[2][1])

                    # Second call hits local cache with zero HTTP requests.
                    cached = ensure_model_dir(config)
                    self.assertEqual(cached, model_dir)
                    self.assertEqual(len(requests_seen), 3)

                    # SHA-256 mismatch is rejected.
                    bad_config = CloudModelConfig(
                        github_repo="owner/repo",
                        release_tag="v1-bad",
                        asset_name="deberta-test.tar.gz",
                        archive_url=f"http://127.0.0.1:{server.server_port}/cdn/deberta-test.tar.gz",
                        expected_sha256="0" * 64,
                        cache_root=cache_root,
                    )
                    with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                        ensure_model_dir(bad_config)
            finally:
                server.shutdown()
                server.server_close()

    def test_ensure_model_dir_rejects_tar_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_tar = root / "bad.tar.gz"
            _make_model_tarball(bad_tar, traversal=True)
            payload = bad_tar.read_bytes()

            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    pass

                def do_GET(self):
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                config = CloudModelConfig(
                    release_tag="v-traversal",
                    asset_name="bad.tar.gz",
                    archive_url=f"http://127.0.0.1:{server.server_port}/bad.tar.gz",
                    cache_root=root / "cache",
                )
                with patch("paragraph_provenance.cloud.DEFAULT_LOCAL_CANDIDATES", ()):
                    with self.assertRaisesRegex(ValueError, "path-traversal"):
                        ensure_model_dir(config)
            finally:
                server.shutdown()
                server.server_close()


class CloudSubmissionTests(unittest.TestCase):
    def test_assess_uploaded_or_pasted_handles_text_txt_docx_pdf_and_errors(self):
        para = "The workshop helped students improve their transitions between paragraphs."
        raw = f"# Reflection\n\n{para}"
        scorer = StubScorer({para: ParagraphScore(0.12, 0.5)})
        settings = DecisionSettings()

        from_paste = assess_uploaded_or_pasted(raw, None, None, scorer, settings)
        from_txt = assess_uploaded_or_pasted("", "essay.txt", raw.encode("utf-8"), scorer, settings)

        docx_buf = io.BytesIO()
        doc = Document()
        doc.add_paragraph("# Reflection")
        doc.add_paragraph(para)
        doc.save(docx_buf)
        from_docx = assess_uploaded_or_pasted("", "essay.docx", docx_buf.getvalue(), scorer, settings)

        self.assertEqual(from_txt, from_paste)
        self.assertEqual(from_docx, from_txt)
        self.assertIn("Human", from_docx)
        self.assertIn("Not assessed", from_docx)
        self.assertIn(DISCLAIMER, from_docx)

        pdf_html = assess_uploaded_or_pasted("", "paper.pdf", b"%PDF-1.4\n", scorer, settings)
        self.assertIn('role="alert"', pdf_html)
        self.assertRegex(pdf_html, r"(?i)pdf.*paragraph boundaries")
        self.assertIn(DISCLAIMER, pdf_html)

        empty_html = assess_uploaded_or_pasted("   ", None, None, scorer, settings)
        self.assertIn('role="alert"', empty_html)
        self.assertIn(DISCLAIMER, empty_html)


@unittest.skipUnless(HAS_TORCH, "needs the optional deberta extra: uv sync --extra deberta")
class DebertaDtypeOptionTests(unittest.TestCase):
    def test_resolve_dtype_validates_supported_options(self):
        import torch
        from paragraph_provenance.deberta import _resolve_dtype

        self.assertEqual(_resolve_dtype(None), torch.float32)
        self.assertEqual(_resolve_dtype("float32"), torch.float32)
        self.assertEqual(_resolve_dtype("bf16"), torch.bfloat16)
        with self.assertRaises(ValueError):
            _resolve_dtype("int4")


if __name__ == "__main__":
    unittest.main()
