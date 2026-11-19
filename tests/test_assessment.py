import unittest

from paragraph_provenance.assessment import DecisionSettings, assess
from paragraph_provenance.scoring import ParagraphScore


class StubScorer:
    def __init__(self, scores):
        self.scores = scores

    def score(self, paragraphs):
        return [self.scores[text] for text in paragraphs]


class AssessmentTests(unittest.TestCase):
    def test_assess_returns_one_verdict_per_paragraph_in_document_order(self):
        scorer = StubScorer({
            "The fence has a loose board.": ParagraphScore(0.1, 0.9),
            "The repair will take an hour.": ParagraphScore(0.9, 0.9),
            "The gate also needs oil.": ParagraphScore(0.8, 0.1),
        })
        document = (
            "The fence has a loose board.\n\n"
            "The repair will take an hour.\n"
            "The gate also needs oil."
        )

        result = assess(document, scorer, DecisionSettings())

        self.assertEqual(
            [block.block.text for block in result.blocks], [line for line in document.splitlines() if line],
        )
        self.assertEqual([block.verdict for block in result.blocks], ["Human", "Claude", "ChatGPT"])
        self.assertAlmostEqual(result.blocks[1].confidence, 0.81)
        self.assertIn("evidence for review", result.disclaimer)
