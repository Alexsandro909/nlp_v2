import math
import unittest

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
