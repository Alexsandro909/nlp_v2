import html as html_lib
from html.parser import HTMLParser
import os
import pickle
import tempfile
import unittest
from pathlib import Path

from docx import Document

from paragraph_provenance.app import (
    LOCAL_HOST,
    build_app,
    launch_kwargs,
    load_model,
    render_assessment_html,
    review_document,
)
from paragraph_provenance.assessment import DISCLAIMER, DecisionSettings, assess
from paragraph_provenance.scoring import ParagraphScore
from tests.support import StubScorer


class RenderAssessmentTests(unittest.TestCase):
    def test_renders_blocks_in_order_with_verdicts_confidences_reasons_not_assessed_family_and_disclaimer(self):
        human_para = "The students painted the community garden shed on Saturday morning."
        claude_para = "Furthermore, collaborative neighbourhood projects cultivate civic engagement across generations."
        chatgpt_para = "In conclusion, shared public spaces foster meaningful dialogue among diverse residents."
        low_conf_para = "Local parks require ongoing funding from municipal budgets each autumn."
        short_para = "Parks help."
        document = "\n\n".join([
            "# Community Spaces",
            human_para,
            "- Clean the benches",
            "> A park belongs to everyone.",
            claude_para,
            chatgpt_para,
            low_conf_para,
            short_para,
            "References:",
            "Smith, J. (2020). Urban parks. City Press.",
        ])
        scorer = StubScorer({
            human_para: ParagraphScore(0.08, 0.5),
            claude_para: ParagraphScore(0.96, 0.99),
            chatgpt_para: ParagraphScore(0.95, 0.005),  # Strong disagreement -> ChatGPT
            low_conf_para: ParagraphScore(0.70, 0.5),
            short_para: ParagraphScore(0.98, 0.9),
        })
        settings = DecisionSettings(
            ai_threshold=0.9,
            human_threshold=0.4,
            minimum_words=5,
            strong_disagreement=0.99,
        )

        assessment = assess(document, scorer, settings)
        html = render_assessment_html(assessment)

        # Every block appears in its original document order.
        positions = [html.index(html_lib.escape(block.block.text)) for block in assessment.blocks]
        self.assertEqual(positions, sorted(positions))

        # Verdicts, confidences, and Document AI-family line.
        for label in ("Human", "Claude", "ChatGPT", "Inconclusive", "Not assessed"):
            self.assertIn(label, html)
        self.assertIn("Document AI family", html)
        self.assertIn(f"{assessment.ai_family_confidence:.2f}", html)
        for item in assessment.blocks:
            if item.confidence is not None:
                self.assertIn(f"{item.confidence:.2f}", html)

        # Inconclusive reasons explained clearly.
        self.assertRegex(html, r"(?i)too[- ]short")
        self.assertRegex(html, r"(?i)low[- ]confidence")

        # Not-assessed block kinds and visibly distinct container styling vs Inconclusive.
        for kind in ("heading", "bullet item", "block quote", "reference entry"):
            self.assertIn(kind, html)

        class _BlockCollector(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.depth = 0
                self.current_class: str | None = None
                self.current_depth: int | None = None
                self.current_text: list[str] = []
                self.blocks: list[tuple[str, str]] = []

            def handle_starttag(self, tag, attrs):
                self.depth += 1
                attr_map = dict(attrs)
                if tag == "div" and self.current_depth is None and "block" in attr_map.get("class", ""):
                    if "header" not in attr_map.get("class", "") and "blocks" not in attr_map.get("class", ""):
                        self.current_class = attr_map.get("class", "")
                        self.current_depth = self.depth
                        self.current_text = []

            def handle_data(self, data):
                if self.current_depth is not None:
                    self.current_text.append(data)

            def handle_endtag(self, tag):
                if self.current_depth is not None and self.depth == self.current_depth:
                    self.blocks.append((self.current_class or "", " ".join(self.current_text)))
                    self.current_class = None
                    self.current_depth = None
                    self.current_text = []
                self.depth -= 1

        collector = _BlockCollector()
        collector.feed(html)
        not_assessed_classes = {cls for cls, text in collector.blocks if "Not assessed" in text}
        inconclusive_classes = {cls for cls, text in collector.blocks if "Inconclusive" in text}
        self.assertTrue(not_assessed_classes)
        self.assertTrue(inconclusive_classes)
        self.assertTrue(not_assessed_classes.isdisjoint(inconclusive_classes))

        # Fixed disclaimer from assess output is always shown.
        self.assertIn(assessment.disclaimer, html)

    def test_omits_ai_family_line_when_no_paragraph_is_ai_flagged(self):
        text = "The students painted the community garden shed on Saturday morning."
        assessment = assess(text, StubScorer({text: ParagraphScore(0.05, 0.9)}), DecisionSettings())

        html = render_assessment_html(assessment)

        self.assertNotIn("Document AI family", html)
        self.assertIn("Human", html)
        self.assertIn(assessment.disclaimer, html)

    def test_escapes_html_in_block_text(self):
        text = "For x < y and y > z, <script>alert(1)</script> stays literal."
        assessment = assess(
            text,
            StubScorer({"For x < y and y > z, <script>alert(1)</script> stays literal.": ParagraphScore(0.1, 0.5)}),
            DecisionSettings(),
        )

        html = render_assessment_html(assessment)

        self.assertNotIn("<script>alert(1)</script>", html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html)


class ReviewerHandlerTests(unittest.TestCase):
    def test_review_document_accepts_pasted_text_txt_and_docx_equivalently(self):
        lines = [
            "# Reflection",
            "The workshop helped students improve their transitions between paragraphs.",
        ]
        raw = "\n\n".join(lines)
        scorer = StubScorer({
            "The workshop helped students improve their transitions between paragraphs.": ParagraphScore(0.12, 0.5),
        })
        settings = DecisionSettings()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            txt_path = root / "essay.txt"
            txt_path.write_text(raw, encoding="utf-8")
            docx_path = root / "essay.docx"
            doc = Document()
            for line in lines:
                doc.add_paragraph(line)
            doc.save(docx_path)

            from_paste = review_document(raw, None, scorer, settings)
            from_txt = review_document("", str(txt_path), scorer, settings)
            from_docx = review_document("", str(docx_path), scorer, settings)

        self.assertEqual(from_txt, from_paste)
        self.assertEqual(from_docx, from_txt)
        self.assertIn("Human", from_docx)
        self.assertIn("Not assessed", from_docx)
        self.assertIn("heading", from_docx)
        self.assertIn(DISCLAIMER, from_docx)

    def test_review_document_shows_clear_errors_for_pdf_unreadable_prose_free_and_empty(self):
        scorer = StubScorer({})
        settings = DecisionSettings()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf_path = root / "paper.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\n")
            bad_docx = root / "broken.docx"
            bad_docx.write_bytes(b"corrupt bytes")
            headings_txt = root / "headings.txt"
            headings_txt.write_text("# Introduction\n- bullet item", encoding="utf-8")

            cases = [
                ("pdf upload", "", str(pdf_path), r"(?i)pdf.*paragraph boundaries"),
                ("corrupt docx", "", str(bad_docx), r"(?i)could not read"),
                ("prose-free txt", "", str(headings_txt), r"(?i)no prose"),
                ("prose-free paste", "# Title\n- item", None, r"(?i)no prose"),
                ("empty submission", "   ", None, r"(?i)paste.*upload"),
            ]
            for case_name, pasted, uploaded, pattern in cases:
                with self.subTest(case=case_name):
                    html = review_document(pasted, uploaded, scorer, settings)
                    self.assertIn('role="alert"', html)
                    self.assertRegex(html, pattern)
                    self.assertNotIn("Confidence:", html)
                    self.assertIn(DISCLAIMER, html)


class LocalAppConfigTests(unittest.TestCase):
    def test_app_is_strictly_local_only_with_analytics_disabled(self):
        self.assertEqual(LOCAL_HOST, "127.0.0.1")
        self.assertEqual(os.environ.get("GRADIO_ANALYTICS_ENABLED"), "False")
        kwargs = launch_kwargs(port=7861)
        self.assertEqual(kwargs["server_name"], "127.0.0.1")
        self.assertEqual(kwargs["server_port"], 7861)
        self.assertFalse(kwargs["share"])

    def test_build_app_creates_gradio_blocks_without_launching(self):
        import gradio as gr

        demo = build_app(StubScorer({}), DecisionSettings(), model_label="Test stub")
        self.assertIsInstance(demo, gr.Blocks)
        self.assertFalse(demo.analytics_enabled)

    def test_load_model_reads_saved_pickle_and_decision_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scorer = StubScorer({"A simple test sentence.": ParagraphScore(0.2, 0.5)})
            saved_settings = DecisionSettings(ai_threshold=0.95, human_threshold=0.5, minimum_words=10)
            saved_settings.save(root)
            with (root / "models.pkl").open("wb") as handle:
                pickle.dump({"scorers": {"tfidf": scorer}}, handle)

            loaded_scorer, loaded_settings, label = load_model(root)
            self.assertEqual(loaded_settings, saved_settings)
            self.assertIn("TF-IDF", label)
            self.assertEqual(
                loaded_scorer.score(["A simple test sentence."]),
                [ParagraphScore(0.2, 0.5)],
            )

            with self.assertRaises(FileNotFoundError):
                load_model(root / "missing-model")


if __name__ == "__main__":
    unittest.main()
