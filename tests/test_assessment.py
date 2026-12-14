import math
import tempfile
import unittest
from pathlib import Path

from docx import Document

from paragraph_provenance.assessment import DecisionSettings, assess
from paragraph_provenance.scoring import ParagraphScore
from tests.support import StubScorer


class AssessmentTests(unittest.TestCase):
    def test_assess_returns_one_verdict_per_paragraph_in_document_order(self):
        scorer = StubScorer({
            "The fence has a loose board.": ParagraphScore(0.1, 0.9),
            "The repair will take an hour.": ParagraphScore(0.9, 0.95),
            "The gate also needs oil.": ParagraphScore(0.8, 0.1),
        })
        document = (
            "The fence has a loose board.\n\n"
            "The repair will take an hour.\n"
            "The gate also needs oil."
        )

        # The third Paragraph's own ChatGPT evidence (0.9) passes a strong-disagreement
        # threshold of 0.85, so it keeps ChatGPT although the Document leans Claude.
        result = assess(document, scorer, DecisionSettings(strong_disagreement=0.85))

        self.assertEqual(
            [block.block.text for block in result.blocks], [line for line in document.splitlines() if line],
        )
        self.assertEqual([block.verdict for block in result.blocks], ["Human", "Claude", "ChatGPT"])
        family_confidence = 1 / (1 + math.exp(-(math.log(0.95 / 0.05) + math.log(0.1 / 0.9)) / 2))
        self.assertEqual(result.ai_family, "Claude")
        self.assertAlmostEqual(result.ai_family_confidence, family_confidence)
        self.assertAlmostEqual(result.blocks[1].confidence, 0.9 * family_confidence)
        self.assertAlmostEqual(result.blocks[2].confidence, 0.8 * 0.9)
        self.assertIn("evidence for review", result.disclaimer)


AI_TEXTS = ("The river rose fast.", "The bridge was closed early.", "People waited on the hill.")


class StageTwoTests(unittest.TestCase):
    def test_ai_flagged_paragraphs_leaning_claude_all_carry_the_document_family_claude(self):
        scorer = StubScorer({
            AI_TEXTS[0]: ParagraphScore(0.95, 0.9), AI_TEXTS[1]: ParagraphScore(0.97, 0.8),
            AI_TEXTS[2]: ParagraphScore(0.9, 0.3),  # Leans ChatGPT on its own, but weakly.
        })
        result = assess("\n\n".join(AI_TEXTS), scorer, DecisionSettings())
        self.assertEqual(result.ai_family, "Claude")
        self.assertEqual([block.verdict for block in result.blocks], ["Claude"] * 3)
        self.assertGreater(result.ai_family_confidence, 0.5)

    def test_a_paragraph_with_strong_contrary_evidence_keeps_its_own_family(self):
        scorer = StubScorer({
            AI_TEXTS[0]: ParagraphScore(0.95, 0.99), AI_TEXTS[1]: ParagraphScore(0.97, 0.98),
            AI_TEXTS[2]: ParagraphScore(0.9, 0.005),
        })
        result = assess("\n\n".join(AI_TEXTS), scorer, DecisionSettings(strong_disagreement=0.99))
        self.assertEqual(result.ai_family, "Claude")
        self.assertEqual([block.verdict for block in result.blocks], ["Claude", "Claude", "ChatGPT"])
        self.assertAlmostEqual(result.blocks[2].confidence, 0.9 * 0.995)

    def test_a_document_with_no_ai_flagged_paragraph_has_no_ai_family(self):
        scorer = StubScorer({text: ParagraphScore(0.2, 0.99) for text in AI_TEXTS})
        result = assess("\n\n".join(AI_TEXTS), scorer, DecisionSettings())
        self.assertEqual([block.verdict for block in result.blocks], ["Human"] * 3)
        self.assertIsNone(result.ai_family)
        self.assertIsNone(result.ai_family_confidence)

    def test_inconclusive_paragraphs_do_not_vote_on_the_family(self):
        scorer = StubScorer({
            AI_TEXTS[0]: ParagraphScore(0.95, 0.9), AI_TEXTS[1]: ParagraphScore(0.7, 0.001),
            AI_TEXTS[2]: ParagraphScore(0.1, 0.001),
        })
        settings = DecisionSettings(ai_threshold=0.9, human_threshold=0.5)
        result = assess("\n\n".join(AI_TEXTS), scorer, settings)
        self.assertEqual([block.verdict for block in result.blocks], ["Claude", "Inconclusive", "Human"])
        self.assertAlmostEqual(result.ai_family_confidence, 0.9)


class DocumentInputTests(unittest.TestCase):
    def test_same_content_as_txt_and_docx_yields_identical_blocks_and_verdicts(self):
        lines = [
            "# Introduction",
            "The fence has a loose board.",
            "- First supporting point.",
            "> Quoted line from an article.",
            "The repair will take an hour.",
            "References:",
            "Smith, J. (2020). Study of writing. Academic Press.",
        ]
        raw_text = "\n\n".join(lines)
        scorer = StubScorer({
            "The fence has a loose board.": ParagraphScore(0.1, 0.9),
            "The repair will take an hour.": ParagraphScore(0.95, 0.9),
        })
        settings = DecisionSettings()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            txt_path = root / "submission.txt"
            txt_path.write_text(raw_text, encoding="utf-8")

            docx_path = root / "submission.docx"
            doc = Document()
            for line in lines:
                doc.add_paragraph(line)
            doc.save(docx_path)

            from_text = assess(raw_text, scorer, settings)
            from_txt = assess(txt_path, scorer, settings)
            from_docx = assess(docx_path, scorer, settings)

        self.assertEqual(from_txt, from_text)
        self.assertEqual(from_docx, from_txt)
        self.assertEqual(
            [item.block.kind for item in from_docx.blocks],
            ["heading", "paragraph", "bullet item", "block quote", "paragraph", "heading", "reference entry"],
        )
        self.assertEqual(
            [item.verdict for item in from_docx.blocks],
            [None, "Human", None, None, "Claude", None, None],
        )

    def test_docx_word_styles_mark_non_prose_blocks_not_assessed(self):
        scorer = StubScorer({
            "Students revised their drafts after peer feedback.": ParagraphScore(0.15, 0.5),
        })
        with tempfile.TemporaryDirectory() as directory:
            docx_path = Path(directory) / "styled.docx"
            doc = Document()
            doc.add_heading("Discussion", level=1)
            doc.add_paragraph("Students revised their drafts after peer feedback.")
            doc.add_paragraph("First takeaway from the workshop.", style="List Bullet")
            doc.add_paragraph("A quoted sentence from an author.", style="Quote")
            doc.save(docx_path)

            result = assess(docx_path, scorer, DecisionSettings())

        self.assertEqual(
            [item.block.kind for item in result.blocks],
            ["heading", "paragraph", "bullet item", "block quote"],
        )
        self.assertEqual(
            [item.verdict for item in result.blocks],
            [None, "Human", None, None],
        )
        self.assertEqual(result.blocks[0].block.text, "Discussion")

    def test_pdf_is_refused_with_paragraph_boundary_explanation(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("submission.pdf", "ESSAY.PDF"):
                pdf_path = Path(directory) / name
                pdf_path.write_bytes(b"%PDF-1.4\n%fake\n")
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, r"(?i)pdf.*paragraph boundaries"):
                        assess(pdf_path, StubScorer({}), DecisionSettings())

    def test_unreadable_and_unsupported_files_raise_clear_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / "missing.txt"
            bad_utf8 = root / "bad.txt"
            bad_utf8.write_bytes(b"\x80\x81\x82")
            bad_docx = root / "corrupt.docx"
            bad_docx.write_bytes(b"not a valid zip archive")
            unsupported = root / "notes.rtf"
            unsupported.write_text(r"{\rtf1 hello}", encoding="utf-8")

            cases = [
                ("missing txt", missing, r"(?i)could not read"),
                ("bad utf8 txt", bad_utf8, r"(?i)could not read"),
                ("corrupt docx", bad_docx, r"(?i)could not read"),
                ("unsupported rtf", unsupported, r"(?i)unsupported file type"),
            ]
            for label, path, pattern in cases:
                with self.subTest(case=label):
                    with self.assertRaisesRegex(ValueError, pattern):
                        assess(path, StubScorer({}), DecisionSettings())

    def test_prose_free_inputs_raise_clear_errors(self):
        non_prose = "# Introduction\n\n- Bullet one\n> A quoted line"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            empty_txt = root / "empty.txt"
            empty_txt.write_text("   \n\n", encoding="utf-8")
            non_prose_txt = root / "headings_only.txt"
            non_prose_txt.write_text(non_prose, encoding="utf-8")
            empty_docx = root / "empty.docx"
            Document().save(empty_docx)
            non_prose_docx = root / "headings_only.docx"
            doc = Document()
            doc.add_heading("Introduction", level=1)
            doc.add_paragraph("Bullet item", style="List Bullet")
            doc.save(non_prose_docx)

            for label, document in (
                ("empty str", ""),
                ("whitespace str", "   \n\t "),
                ("non-prose str", non_prose),
                ("empty txt", empty_txt),
                ("non-prose txt", non_prose_txt),
                ("empty docx", empty_docx),
                ("non-prose docx", non_prose_docx),
            ):
                with self.subTest(case=label):
                    with self.assertRaisesRegex(ValueError, r"(?i)no prose"):
                        assess(document, StubScorer({}), DecisionSettings())

    def test_disclaimer_is_always_present_in_assess_output(self):
        text = "The students organized a book swap in the courtyard."
        for p_ai in (0.1, 0.95):
            result = assess(text, StubScorer({text: ParagraphScore(p_ai, 0.9)}), DecisionSettings())
            self.assertIn("evidence for review", result.disclaimer)
            self.assertIn("not proof of authorship", result.disclaimer)
            self.assertIn("other AI models", result.disclaimer)
            self.assertIn("AI-edited text", result.disclaimer)
