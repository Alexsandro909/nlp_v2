import unittest

from paragraph_provenance.assessment import DecisionSettings
from paragraph_provenance.dataset import FrozenDataset, ParagraphRow
from paragraph_provenance.evaluation import evaluate
from paragraph_provenance.generation import SOURCES
from paragraph_provenance.pilot_rules import GateRule, PilotGateConfig
from paragraph_provenance.scoring import ParagraphScore
from paragraph_provenance.splits import Split
from paragraph_provenance.tfidf import train_tfidf
from paragraph_provenance.tfidf_features import TfidfFeature
from tests.support import StubScorer


class CleanFeatureScorer(StubScorer):
    def top_features(self, count: int) -> tuple[TfidfFeature, ...]:
        return (TfidfFeature("Human", "garden", 1.0),)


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


def frozen(rows: tuple[ParagraphRow, ...], train_count: int = 0) -> FrozenDataset:
    assignments: dict[str, Split] = {
        row["paragraph_id"]: "train" if index < train_count else "test"
        for index, row in enumerate(rows)
    }
    return FrozenDataset(
        input_hash="fixture", paragraphs=rows, generation_manifest=(), rejection_audit=(),
        split_manifest=assignments, config={}, rejection_counts={},
        incomplete_triplet_count=0, incomplete_triplet_ids=(),
    )


class EvaluationTests(unittest.TestCase):
    def test_gate_audits_learned_anonymization_and_markup_features(self):
        cases = (
            ("Generic_Name", "generic_name"), ("<em>", "<em>"),
            ("_emphasis_", "_emphasis_"), ("[paper]: https://example.org", "[paper]: https://example.org"),
            ("<!-- a comment -->", "<!-- a comment -->"), ("<!--", "<!--"),
            ("-->", "-->"), ("[paper][source]", "[paper][source]"),
            ("[paper](https://example.org)", "[paper](https://example.org)"),
            ("This is a generic example.", None), ("Anon wrote this.", None),
            ("a generic name", None), ("[generic name]", "[generic name]"),
            ("proper_name", "proper_name"),
            ("teacher_name", "teacher_name"), ('<a href="/paper">', '<a href="/paper">'),
            ("<*>", "<*>"), ("For x<y and y>z", None),
            ("<ICLE-FR-UCL-0001.2>", "<icle-fr-ucl-0001.2>"),
            ("ref ICLE-FR-UCL-0001", "icle-fr-ucl-0001"),
        )
        for text, artifact in cases:
            with self.subTest(text=text):
                rule = self._audit_feature(text)
                self.assertEqual(rule.passed, artifact is None)
                self.assertEqual(rule.measured["artifact_tokens"], [artifact] if artifact else [])

    def _audit_feature(self, candidate: str) -> GateRule:
        rows = tuple(
            human_row(index, str(index))
            | {"source": source, "text": text, "paragraph_id": f"{index}:{source}"}
            for index in range(2)
            for source, text in zip(SOURCES, ("garden", candidate, "orchard"), strict=True)
        )
        dataset = frozen(rows, train_count=3)
        model = train_tfidf(dataset)
        confounds = dict.fromkeys(("length", "register_readability", "topic"), model)
        report = evaluate(
            model, dataset, ("test",), DecisionSettings(),
            confounds=confounds, gate=PilotGateConfig(top_features_per_source=20),
        )
        return report.pilot_gate["iii"]

    def test_gate_inclusive_boundaries(self):
        rows = tuple(
            human_row(source_index * 100 + index, str(index))
            | {"source": source}
            for source_index, source in enumerate(SOURCES)
            for index in range(100)
        )
        for index in range(40):
            rows[index]["metadata"]["native_control_group"] = "XX_1"
        dataset = frozen(rows)
        scores = dict(zip(SOURCES, (
            ParagraphScore(0, 0.5), ParagraphScore(1, 1), ParagraphScore(1, 0),
        ), strict=True))

        def scorer(correct, *, native_errors=None):
            verdicts = {}
            for position, row in enumerate(rows):
                source_index, index = divmod(position, 100)
                right = index < correct
                if source_index == 0 and native_errors is not None:
                    right = index >= native_errors if index < 40 else index >= 80 - native_errors
                verdicts[row["text"]] = scores[SOURCES[(source_index + (not right)) % 3]]
            return CleanFeatureScorer(verdicts)

        for baseline, accuracy, native_errors, expected in (
            (44, 60, 10, (True, True, True, True)),
            (45, 60, 11, (True, True, True, True)),
            (45, 60, 10, (True, True, True, True)),
            (46, 60, 10, (False, False, True, True)),
            (45, 59, 10, (True, False, True, True)),
            (45, 60, 9, (True, True, True, False)),
            (45, 60, 0, (True, True, True, False)),
        ):
            with self.subTest(baseline=baseline, accuracy=accuracy, native_errors=native_errors):
                # Rebalance the L2 errors whenever overall accuracy changes.
                model = scorer(accuracy, native_errors=native_errors if accuracy == 60 else None)
                report = evaluate(
                    model, dataset, ("test",), DecisionSettings(),
                    confounds=dict.fromkeys(("length", "register_readability", "topic"), scorer(baseline)),
                    gate=PilotGateConfig(),
                )
                self.assertEqual(tuple(item.passed for item in report.pilot_gate.values())[:3], expected[:3])
                if accuracy == 60:
                    self.assertEqual(report.pilot_gate["iv"].passed, expected[3])
        report = evaluate(
            scorer(100), dataset, ("test",), DecisionSettings(),
            confounds=dict.fromkeys(("length", "register_readability", "topic"), scorer(45)),
            gate=PilotGateConfig(),
        )
        self.assertTrue(report.pilot_gate["iv"].passed)
        self.assertEqual(report.pilot_gate["iv"].measured["status"], "both-zero")
    def test_writer_trials_and_exact_one_sided_upper_bound(self):
        rows = tuple(human_row(i, str(i % 299)) for i in range(300))
        dataset = frozen(rows)
        scores = dict.fromkeys((row["text"] for row in rows), ParagraphScore(0, 0.5))
        report = evaluate(StubScorer(scores), dataset, ("test",), DecisionSettings())
        rate = report.false_accusations["test"]["icnale_country"]["JPN"]
        self.assertEqual((rate.writer_trials, rate.paragraph_trials), (299, 300))
        breakdown = report.false_accusations["test"]
        self.assertEqual(set(breakdown["corpus_length_bin"]), {"ICNALE 1-49"})
        self.assertEqual(set(breakdown["proficiency"]), {"unknown"})
        self.assertAlmostEqual(rate.writer_upper_95, 0.00996914679289927)
        self.assertLess(rate.writer_upper_95, 0.01)

        scores[rows[-1]["text"]] = ParagraphScore(1, 0.5)
        report = evaluate(StubScorer(scores), dataset, ("test",), DecisionSettings())
        rate = report.false_accusations["test"]["corpus"]["ICNALE"]
        self.assertEqual(rate.writer_rate, 1 / 299)
        self.assertEqual(rate.paragraph_rate, 1 / 300)
        self.assertAlmostEqual(rate.writer_upper_95, 0.01576678312761137, places=5)

    def test_confounds_are_scored_at_uncalibrated_05_even_under_strict_operating_settings(self):
        rows = (
            human_row(0, "w0") | {"source": "Human", "text": " ".join(["human"] * 30)},
            human_row(1, "w1") | {"source": "Claude", "text": " ".join(["claude"] * 30)},
            human_row(2, "w2") | {"source": "ChatGPT", "text": " ".join(["chatgpt"] * 30)},
        )
        dataset = frozen(rows)
        main = StubScorer({
            rows[0]["text"]: ParagraphScore(0.01, 0.5),
            rows[1]["text"]: ParagraphScore(0.9999, 0.99),
            rows[2]["text"]: ParagraphScore(0.9999, 0.01),
        })
        # Confound predicts every Source right at moderate confidence (0.70), which would all turn
        # Inconclusive if mistakenly scored with the main model's strict 0.99 threshold.
        confound = StubScorer({
            rows[0]["text"]: ParagraphScore(0.30, 0.5),
            rows[1]["text"]: ParagraphScore(0.70, 0.80),
            rows[2]["text"]: ParagraphScore(0.70, 0.20),
        })
        strict = DecisionSettings(ai_threshold=0.99, human_threshold=0.5, temperature=1.9, minimum_words=25)
        report = evaluate(main, dataset, ("test",), strict, confounds={"register_readability": confound})
        self.assertAlmostEqual(report.confound_macro_f1["test"]["register_readability"], 1.0)
        self.assertAlmostEqual(report.margin_over_best_confound["test"], 0.0)
