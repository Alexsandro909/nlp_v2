import importlib.util
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from paragraph_provenance.assessment import DecisionSettings, assess
from paragraph_provenance.confounds import train_confounds
from paragraph_provenance.dataset import build_dataset
from paragraph_provenance.evaluation import evaluate
from paragraph_provenance.scoring import ParagraphScore
from paragraph_provenance.tfidf import train_tfidf
from tests import test_pipeline
from tests.support import StubScorer
from tests.test_evaluation import frozen, human_row


HAS_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "transformers"))


class AblationStubScorer(StubScorer):
    ablation_only = True


class PerplexityAssessmentExclusionTests(unittest.TestCase):
    def test_assess_refuses_ablation_only_scorers(self):
        scorer = AblationStubScorer({"The fence has a loose board.": ParagraphScore(0.8, 0.5)})
        with self.assertRaisesRegex(ValueError, "ablation.*evaluation only|cannot be used in assess"):
            assess("The fence has a loose board.", scorer, DecisionSettings())


class AblationEvaluationTests(unittest.TestCase):
    def _fixture_dataset(self):
        rows = (
            *(human_row(i, f"native-{i}", native=True) for i in range(4)),
            *(human_row(10 + i, f"l2-{i}", native=False) for i in range(4)),
            *(human_row(20 + i, f"c-{i}") | {"source": "Claude", "text": f"Claude Paragraph {i}."}
              for i in range(4)),
            *(human_row(30 + i, f"g-{i}") | {"source": "ChatGPT", "text": f"ChatGPT Paragraph {i}."}
              for i in range(4)),
        )
        return frozen(rows)

    def test_evaluate_reports_ablation_macro_f1_margin_and_fa_gap_side_by_side(self):
        dataset = self._fixture_dataset()
        rows = dataset.paragraphs_for("test")

        # Confound predicts Human for everything: F1 = (2/3 + 0 + 0) / 3 = 2/9.
        confound = StubScorer({row["text"]: ParagraphScore(0.1, 0.5) for row in rows})

        # Main model: 1/4 native FA, 1/4 L2 FA, all Claude & ChatGPT right.
        main_scores = {}
        for row in rows:
            if row["source"] == "Human":
                accused = row["paragraph_id"] in {"0", "10"}
                main_scores[row["text"]] = ParagraphScore(0.9 if accused else 0.1, 0.9)
            elif row["source"] == "Claude":
                main_scores[row["text"]] = ParagraphScore(0.9, 0.9)
            else:
                main_scores[row["text"]] = ParagraphScore(0.9, 0.1)
        main = StubScorer(main_scores)

        # Perplexity ablation: 1/4 native FA, 3/4 L2 FA, all AI flagged with p_claude_given_ai=0.5.
        perp_scores = {}
        for row in rows:
            if row["source"] == "Human":
                accused = row["paragraph_id"] in {"0", "10", "11", "12"}
                perp_scores[row["text"]] = ParagraphScore(0.8 if accused else 0.2, 0.5)
            else:
                perp_scores[row["text"]] = ParagraphScore(0.8, 0.5)
        perplexity = AblationStubScorer(perp_scores)

        report = evaluate(
            main, dataset, ("test",), DecisionSettings(),
            confounds={"length": confound},
            ablation_scorers={"perplexity": perplexity},
        )

        comparison = report.ablation_comparisons["test"]
        self.assertAlmostEqual(comparison.main.macro_f1, 31 / 35)
        self.assertAlmostEqual(comparison.main.margin_over_best_confound, 209 / 315)
        self.assertEqual(comparison.main.false_accusation_gap.native_writer_rate, 0.25)
        self.assertEqual(comparison.main.false_accusation_gap.l2_writer_rate, 0.25)
        self.assertAlmostEqual(comparison.main.false_accusation_gap.l2_to_native_ratio, 1.0)
        self.assertAlmostEqual(comparison.main.false_accusation_gap.rate_difference, 0.0)
        self.assertEqual(comparison.main.false_accusation_gap.status, "measured")

        ablation = comparison.ablations["perplexity"]
        self.assertAlmostEqual(ablation.macro_f1, 7 / 18)
        self.assertAlmostEqual(ablation.margin_over_best_confound, 1 / 6)
        self.assertEqual(ablation.false_accusation_gap.native_writer_rate, 0.25)
        self.assertEqual(ablation.false_accusation_gap.l2_writer_rate, 0.75)
        self.assertAlmostEqual(ablation.false_accusation_gap.l2_to_native_ratio, 3.0)
        self.assertAlmostEqual(ablation.false_accusation_gap.rate_difference, 0.5)
        self.assertEqual(ablation.false_accusation_gap.status, "measured")
        self.assertGreater(ablation.false_accusation_gap.l2_writer_upper_95, 0.75)
        self.assertGreater(ablation.false_accusation_gap.native_writer_upper_95, 0.25)

        # Must serialize cleanly to strict JSON (no NaN/Inf).
        serialized = json.dumps(asdict(report), allow_nan=False)
        self.assertIn('"perplexity"', serialized)

    def test_ablation_gap_handles_zero_rates_and_separate_ablation_settings(self):
        dataset = self._fixture_dataset()
        rows = dataset.paragraphs_for("test")

        # Main accuses nobody (both-zero).
        main = StubScorer({row["text"]: ParagraphScore(0.1, 0.5) for row in rows})
        # Ablation gives native humans 0.6 and L2 humans 0.85 -> at threshold 0.75, native=0, L2=1.0!
        ablation = AblationStubScorer({
            row["text"]: ParagraphScore(
                0.6 if row["metadata"]["native_control_group"] else 0.85, 0.5,
            )
            for row in rows
        })

        report = evaluate(
            main, dataset, ("test",), DecisionSettings(),
            ablation_scorers={"perplexity": ablation},
            ablation_settings={"perplexity": DecisionSettings(ai_threshold=0.75)},
        )
        comparison = report.ablation_comparisons["test"]
        self.assertEqual(comparison.main.false_accusation_gap.status, "both-zero")
        self.assertEqual(comparison.main.false_accusation_gap.l2_to_native_ratio, 1.0)
        self.assertEqual(comparison.main.false_accusation_gap.rate_difference, 0.0)

        gap = comparison.ablations["perplexity"].false_accusation_gap
        self.assertEqual(gap.status, "native-zero")
        self.assertEqual(gap.native_writer_rate, 0.0)
        self.assertEqual(gap.l2_writer_rate, 1.0)
        self.assertIsNone(gap.l2_to_native_ratio)
        self.assertEqual(gap.rate_difference, 1.0)
        json.dumps(asdict(report), allow_nan=False)

    def test_ablation_gap_handles_l2_zero_and_missing_cohort(self):
        rows = (
            human_row(0, "native-0", native=True),
            human_row(1, "l2-0", native=False),
        )
        both_cohorts = frozen(rows)
        l2_only = frozen((human_row(1, "l2-0", native=False),))

        scorer = AblationStubScorer({
            rows[0]["text"]: ParagraphScore(0.9, 0.5),
            rows[1]["text"]: ParagraphScore(0.1, 0.5),
        })
        report = evaluate(
            scorer, both_cohorts, ("test",), DecisionSettings(),
            ablation_scorers={"perplexity": scorer},
        )
        gap = report.ablation_comparisons["test"].ablations["perplexity"].false_accusation_gap
        self.assertEqual(gap.status, "l2-zero")
        self.assertEqual(gap.l2_to_native_ratio, 0.0)
        self.assertEqual(gap.rate_difference, -1.0)

        missing = evaluate(
            scorer, l2_only, ("test",), DecisionSettings(),
            ablation_scorers={"perplexity": scorer},
        )
        missing_gap = missing.ablation_comparisons["test"].ablations["perplexity"].false_accusation_gap
        self.assertEqual(missing_gap.status, "missing-cohort")
        self.assertIsNone(missing_gap.native_writer_rate)
        self.assertEqual(missing_gap.l2_writer_rate, 0.0)
        self.assertIsNone(missing_gap.l2_to_native_ratio)
        self.assertIsNone(missing_gap.rate_difference)


class FixedRatioBackend:
    """Deterministic Binoculars-ratio backend for unit tests without neural weights."""
    def __init__(self, scores: dict[str, float], default: float = 0.9):
        self.scores = scores
        self.default = default

    def binoculars_scores(self, paragraphs):
        return [self.scores.get(text, self.default) for text in paragraphs]


class PerplexityAblationSeamTests(unittest.TestCase):
    setUp = test_pipeline.WalkingSkeletonTests.setUp

    def test_fit_perplexity_ablation_calibrates_binoculars_ratios_for_evaluate_only(self):
        from paragraph_provenance.perplexity import (
            PerplexitySettings,
            fit_perplexity_ablation,
        )

        dataset = build_dataset(self.corpora, self.generator, self.config)
        # Lower Binoculars ratio for AI text than Human text (matches Hans et al., 2024).
        ratios = {
            row["text"]: 0.55 if row["source"] != "Human" else 1.15
            for row in dataset.paragraphs
        }
        backend = FixedRatioBackend(ratios)
        scorer = fit_perplexity_ablation(
            dataset, PerplexitySettings(device="cpu"), backend=backend, log=lambda _: None,
        )

        self.assertTrue(scorer.ablation_only)
        self.assertEqual(scorer.score(()), ())
        scores = scorer.score(["We mended the wooden fence.", "The damaged boards needed replacing."])
        self.assertEqual(len(scores), 2)
        human_score, ai_score = scores
        self.assertLess(human_score.p_ai, ai_score.p_ai)
        self.assertEqual(human_score.p_claude_given_ai, 0.5)
        self.assertEqual(ai_score.p_claude_given_ai, 0.5)

        # Balanced class weighting keeps the 0.5 decision boundary at the midpoint (0.85) despite
        # 2:1 AI:Human Matched triplets in train.
        backend.default = 0.85
        midpoint = scorer.score(["__midpoint__"])[0]
        self.assertAlmostEqual(midpoint.p_ai, 0.5, delta=0.05)

        # Excluded from assess.
        with self.assertRaisesRegex(ValueError, "evaluation only|cannot be used in assess"):
            assess("We mended the wooden fence.", scorer, DecisionSettings())

        # Accepted directly by evaluate and as an ablation_scorer alongside the main model.
        direct = evaluate(scorer, dataset, ("test",), DecisionSettings())
        self.assertIn("test", direct.macro_f1)
        self.assertGreaterEqual(direct.macro_f1["test"], 0.0)

        main = train_tfidf(dataset)
        confounds = train_confounds(dataset)
        compared = evaluate(
            main, dataset, ("test",), DecisionSettings(),
            confounds=confounds,
            ablation_scorers={"perplexity": scorer},
        )
        self.assertIn("perplexity", compared.ablation_comparisons["test"].ablations)
        self.assertIsNotNone(
            compared.ablation_comparisons["test"].ablations["perplexity"].margin_over_best_confound
        )


@unittest.skipUnless(HAS_TORCH, "needs the optional deberta extra: uv sync --extra deberta")
class PerplexityNeuralSmokeTests(unittest.TestCase):
    """Runs offline tiny GPT-2 observer+performer Binoculars on CPU with zero network calls."""
    setUp = test_pipeline.WalkingSkeletonTests.setUp

    def test_offline_tiny_binoculars_smoke_on_cpu_without_network(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from paragraph_provenance.perplexity import (
            PerplexityScorer,
            PerplexitySettings,
            fit_perplexity_ablation,
        )

        dataset = build_dataset(self.corpora, self.generator, self.config)
        settings = PerplexitySettings(
            offline_tiny=True, device="cpu", max_length=32, batch_size=4, seed=42,
        )
        with (
            patch.object(AutoModelForCausalLM, "from_pretrained", side_effect=AssertionError("network call")),
            patch.object(AutoTokenizer, "from_pretrained", side_effect=AssertionError("network call")),
            tempfile.TemporaryDirectory() as directory,
        ):
            model_dir = Path(directory) / "perplexity"
            scorer = fit_perplexity_ablation(dataset, settings, model_dir, log=lambda _: None)
            again = fit_perplexity_ablation(dataset, settings, log=lambda _: None)
            reloaded = PerplexityScorer.load(model_dir, device="cpu")
            record = (model_dir / "perplexity.json").read_text(encoding="utf-8")

            paragraphs = ["We stained the fence.", "The stain dried overnight.", "A"]
            first_scores = scorer.score(paragraphs)
            second_scores = again.score(paragraphs)
            reloaded_scores = reloaded.score(paragraphs)

        self.assertTrue(scorer.ablation_only)
        for first, second, loaded in zip(first_scores, second_scores, reloaded_scores, strict=True):
            self.assertGreaterEqual(first.p_ai, 0.0)
            self.assertLessEqual(first.p_ai, 1.0)
            self.assertEqual(first.p_claude_given_ai, 0.5)
            self.assertAlmostEqual(first.p_ai, second.p_ai, places=5)
            self.assertAlmostEqual(first.p_ai, loaded.p_ai, places=5)

        self.assertIn(dataset.input_hash, record)
        for key in ('"settings"', '"calibration"', '"torch"', '"transformers"'):
            self.assertIn(key, record)

        # Accepted by evaluate, refused by assess.
        report = evaluate(scorer, dataset, ("test",), DecisionSettings())
        self.assertIn("test", report.macro_f1)
        with self.assertRaisesRegex(ValueError, "evaluation only|cannot be used in assess"):
            assess("We stained the fence.\n\nThe stain dried overnight.", scorer, DecisionSettings())

    def test_perplexity_ablation_script_writes_side_by_side_json(self):
        from scripts.perplexity_ablation import main

        dataset = build_dataset(self.corpora, self.generator, self.config)
        exit_code = main([
            str(self.config.output_dir),
            "--offline-tiny",
            "--device", "cpu",
            "--max-length", "32",
            "--batch-size", "4",
        ])
        self.assertEqual(exit_code, 0)
        out = self.config.output_dir / "perplexity-ablation.json"
        self.assertTrue(out.exists())
        payload = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(payload["dataset_hash"], dataset.input_hash)
        self.assertEqual(payload["main_scorer"], "tfidf")
        comparison = payload["ablation_comparisons"]["test"]
        self.assertIn("perplexity", comparison["ablations"])
        self.assertIn("false_accusation_gap", comparison["main"])
        self.assertIn("false_accusation_gap", comparison["ablations"]["perplexity"])


if __name__ == "__main__":
    unittest.main()
