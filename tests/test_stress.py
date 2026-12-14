import unittest

from paragraph_provenance.assessment import DecisionSettings
from paragraph_provenance.evaluation import evaluate_stress
from paragraph_provenance.generation_config import POLISH_REQUEST, STYLES, GenerationConfig
from paragraph_provenance.scoring import ParagraphScore
from paragraph_provenance.stress import StressSource, accept_polished, polish_requests, require_held_out
from tests.support import StubScorer
from tests.test_spliced import dataset, essay_rows

TEXT = "my brother go to school every day and he like his teacher very much because she is kind"


def source(essay="held", writer="w-held", cohort="L2") -> StressSource:
    return StressSource(f"PERSUADE:{essay}:0", TEXT, "PERSUADE", essay, writer, cohort)


class PolishGenerationTests(unittest.TestCase):
    def test_polish_requests_ask_to_fix_the_paragraph_on_the_training_pool(self):
        config = GenerationConfig(seed=1)
        requests = polish_requests(config, [source()])
        self.assertEqual([r.source for r in requests], ["Claude", "ChatGPT"])
        self.assertNotIn("polish", STYLES)
        for request in requests:
            self.assertEqual(request.prompt_style, "polish")
            self.assertIn(request.model, (*config.claude_pool, *config.chatgpt_pool))
            self.assertEqual(request.target_length, len(TEXT.split()))
            self.assertEqual(config.prompt(request), f"{POLISH_REQUEST}\n\n{TEXT}")
        self.assertEqual(len({r.request_id for r in requests}), 2)

    def test_polished_text_keeps_the_wording_but_must_keep_the_length_and_skip_meta_text(self):
        fixed = "My brother goes to school every day, and he likes his teacher very much because she is kind."
        self.assertEqual(accept_polished(fixed, TEXT)[1], "accepted")
        self.assertEqual(accept_polished("Sure! Here is the corrected paragraph: " + fixed, TEXT)[1], "meta_text")
        self.assertEqual(accept_polished("My brother goes to school.", TEXT)[1], "length")


class HeldOutTests(unittest.TestCase):
    def test_paragraphs_from_dataset_essays_or_writers_are_refused(self):
        data = dataset(essay_rows("a", "train", 1))
        require_held_out(data, [source()])
        with self.assertRaises(ValueError):
            require_held_out(data, [source(essay="a", writer="other")])
        with self.assertRaises(ValueError):
            require_held_out(data, [source(essay="other", writer="w-a")])


class StressEvaluationTests(unittest.TestCase):
    def test_verdicts_are_reported_per_set_and_cohort(self):
        scorer = StubScorer({"o1": ParagraphScore(0.1, 0.5), "o2": ParagraphScore(0.2, 0.5),
                             "p1": ParagraphScore(0.99, 0.9), "p2": ParagraphScore(0.7, 0.1)})
        items = [{"text": "o1", "set": "original", "cohort": "L2"},
                 {"text": "o2", "set": "original", "cohort": "native"},
                 {"text": "p1", "set": "polished", "cohort": "L2"},
                 {"text": "p2", "set": "polished", "cohort": "native"}]
        results = evaluate_stress(scorer, items, DecisionSettings(ai_threshold=0.9, human_threshold=0.5))
        self.assertEqual(results["polished L2"].verdicts, {"Claude": 1})
        self.assertEqual(results["polished native"].verdicts, {"Inconclusive": 1})
        self.assertEqual((results["polished"].ai_share, results["polished"].inconclusive_share), (0.5, 0.5))
        self.assertEqual(results["original"].verdicts, {"Human": 2})
