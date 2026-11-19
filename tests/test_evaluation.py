import unittest

from paragraph_provenance.assessment import DecisionSettings
from paragraph_provenance.dataset import FrozenDataset, ParagraphRow
from paragraph_provenance.evaluation import evaluate
from paragraph_provenance.scoring import ParagraphScore
from tests.support import StubScorer


def human_row(index: int, writer: str, *, native: bool = False) -> ParagraphRow:
    return {
        "paragraph_id": str(index), "text": f"Human Paragraph {index}.",
        "source": "Human", "not_assessed": False, "position": 0, "triplet_id": None,
        "metadata": {
            "corpus": "ICNALE", "writer_id": writer, "writer_id_is_assumed": False,
            "essay_id": str(index), "content_hash": str(index), "prompt_id": None,
            "prompt": None, "discipline": None, "genre": None,
            "l1": None, "country": "ENS" if native else "JPN",
            "collection_period": "2011", "role": "native-control" if native else "eval-only",
            "draft_version": None, "native_control_group": "ENS" if native else None,
            "ell_status": None,
        },
    }


class EvaluationTests(unittest.TestCase):
    def test_writer_trials_and_exact_one_sided_upper_bound(self):
        rows = tuple(human_row(i, str(i % 299)) for i in range(300))
        dataset = FrozenDataset("fixture", rows, (), (), dict.fromkeys(
            (row["paragraph_id"] for row in rows), "test"
        ))
        scores = dict.fromkeys((row["text"] for row in rows), ParagraphScore(0, 0.5))
        report = evaluate(StubScorer(scores), dataset, ("test",), DecisionSettings())
        rate = report.false_accusations["test"]["icnale_country"]["JPN"]
        self.assertEqual((rate.writer_trials, rate.paragraph_trials), (299, 300))
        self.assertAlmostEqual(rate.writer_upper_95, 0.00996914679289927)
        self.assertLess(rate.writer_upper_95, 0.01)

        scores[rows[-1]["text"]] = ParagraphScore(1, 0.5)
        report = evaluate(StubScorer(scores), dataset, ("test",), DecisionSettings())
        rate = report.false_accusations["test"]["corpus"]["ICNALE"]
        self.assertEqual(rate.writer_rate, 1 / 299)
        self.assertEqual(rate.paragraph_rate, 1 / 300)
        self.assertAlmostEqual(rate.writer_upper_95, 0.01576678312761137, places=5)
