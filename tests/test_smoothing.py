import json
import pickle
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from paragraph_provenance.assessment import DECISION_FILE, DecisionSettings, assess
from paragraph_provenance.evaluation import (
    SmoothingComparison, SplicedSmoothingComparison, evaluate, evaluate_spliced_comparison,
)
from paragraph_provenance.scoring import ParagraphScore
from paragraph_provenance.smoothing import (
    SmoothingSettings, fit_smoothing, fit_smoothing_from_scores, smooth_scores,
)
from paragraph_provenance.spliced import (
    build_spliced_documents, build_training_spliced_documents, eligible_essays,
)
from tests.support import StubScorer
from tests.test_spliced import dataset, essay_rows


class ScoreSmoothingTests(unittest.TestCase):
    def test_borderline_score_surrounded_by_confident_ai_neighbours_moves_toward_ai(self):
        settings = SmoothingSettings(stay_probability=0.75)
        smoothed = smooth_scores([0.99, 0.60, 0.99], settings)
        self.assertEqual(len(smoothed), 3)
        self.assertGreater(smoothed[1], 0.90)
        self.assertLessEqual(smoothed[1], 1.0)

    def test_lone_confident_human_score_among_extreme_ai_neighbours_stays_human(self):
        settings = SmoothingSettings(stay_probability=0.80)
        smoothed = smooth_scores([1.0, 0.05, 1.0], settings)
        self.assertLess(smoothed[1], 0.50)

    def test_single_paragraph_document_is_unchanged(self):
        settings = SmoothingSettings(stay_probability=0.80)
        self.assertEqual(smooth_scores([0.63], settings), [0.63])
        self.assertEqual(smooth_scores([], settings), [])

    def test_stay_probability_half_leaves_scores_unchanged(self):
        scores = [0.99, 0.55, 0.05, 0.82]
        smoothed = smooth_scores(scores, SmoothingSettings(stay_probability=0.5))
        for original, result in zip(scores, smoothed, strict=True):
            self.assertAlmostEqual(result, original)

    def test_invalid_stay_probability_is_rejected(self):
        for bad in (0.49, 1.0, 1.2, -0.1):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    SmoothingSettings(stay_probability=bad)


class SmoothingFittingTests(unittest.TestCase):
    def test_fit_smoothing_from_scores_learns_clustering_on_clustered_documents(self):
        # Clustered Documents with noisy middle Paragraphs: smoothing reduces log loss.
        scores = [
            [0.95, 0.55, 0.95], [0.95, 0.60, 0.95],
            [0.05, 0.45, 0.05], [0.05, 0.40, 0.05],
            [0.95, 0.95, 0.05], [0.05, 0.05, 0.95],
        ]
        is_ai_flags = [
            [True, True, True], [True, True, True],
            [False, False, False], [False, False, False],
            [True, True, False], [False, False, True],
        ]
        fitted = fit_smoothing_from_scores(scores, is_ai_flags)
        self.assertGreater(fitted.stay_probability, 0.60)
        self.assertLessEqual(fitted.stay_probability, 0.80)

    def test_fit_smoothing_from_scores_returns_no_op_when_neighbours_alternate(self):
        scores = [[0.7, 0.3, 0.7, 0.3], [0.3, 0.7, 0.3, 0.7]]
        is_ai_flags = [[True, False, True, False], [False, True, False, True]]
        fitted = fit_smoothing_from_scores(scores, is_ai_flags)
        self.assertEqual(fitted.stay_probability, 0.5)

    def test_training_spliced_documents_require_explicit_opt_in_and_refuse_held_out_splits(self):
        gap_rows, gap_manifest = essay_rows("train_gap", "train", 3)
        gap_rows = [r for r in gap_rows if r["position"] != 2]
        data = dataset(
            essay_rows("train_full", "train", 3),
            (gap_rows, gap_manifest),
            essay_rows("val_full", "validation", 2),
            essay_rows("held_out", "test", 3),
            incomplete=("PERSUADE:train_gap:2",),
        )
        # Default evaluation guard still refuses training splits.
        with self.assertRaises(ValueError):
            eligible_essays(data, "train")
        with self.assertRaises(ValueError):
            build_spliced_documents(data, "validation")

        # Explicit opt-in allows training-side Spliced documents (with or without gaps).
        self.assertEqual(set(eligible_essays(data, "train", allow_training=True)), {("PERSUADE", "train_full")})
        self.assertEqual(
            set(eligible_essays(data, "train", allow_training=True, allow_gaps=True)),
            {("PERSUADE", "train_full"), ("PERSUADE", "train_gap")},
        )
        train_docs = build_training_spliced_documents(data, split="train", seed=0, allow_gaps=True)
        self.assertTrue(train_docs)
        self.assertEqual({d.essay for d in train_docs}, {("PERSUADE", "train_full"), ("PERSUADE", "train_gap")})
        val_docs = build_training_spliced_documents(data, split="validation", seed=0)
        self.assertEqual({d.essay for d in val_docs}, {("PERSUADE", "val_full")})

        # Training helper refuses held-out splits so test data cannot leak into smoothing fits.
        with self.assertRaises(ValueError):
            build_training_spliced_documents(data, split="test")  # type: ignore[arg-type]

    def test_fit_smoothing_on_training_spliced_documents_is_deterministic_and_uses_calibration(self):
        data = dataset(essay_rows("t1", "train", 4, heading=False), essay_rows("t2", "train", 4, heading=False))
        docs = build_training_spliced_documents(data, split="train", seed=0)
        scores = {}
        for essay in ("t1", "t2"):
            for i in range(4):
                # Make middle Paragraphs noisier so clustering helps recover their true Source.
                scores[f"{essay} Human {i}"] = ParagraphScore(0.45 if i in (1, 2) else 0.05, 0.5)
                scores[f"{essay} Claude {i}"] = ParagraphScore(0.55 if i in (1, 2) else 0.95, 0.9)
                scores[f"{essay} ChatGPT {i}"] = ParagraphScore(0.55 if i in (1, 2) else 0.95, 0.1)
        scorer = StubScorer(scores)
        first = fit_smoothing(docs, scorer, DecisionSettings(temperature=1.5))
        second = fit_smoothing(docs, scorer, DecisionSettings(temperature=1.5))
        self.assertEqual(first, second)
        self.assertGreater(first.stay_probability, 0.55)


PARAGRAPHS = (
    "The first committee report outlined the proposal in plain detail.",
    "The middle section described the schedule for the autumn term.",
    "The closing remarks listed the remaining items for the meeting.",
)


class AssessmentSmoothingTests(unittest.TestCase):
    def test_borderline_paragraph_surrounded_by_confident_ai_neighbours_moves_toward_ai(self):
        scorer = StubScorer({
            PARAGRAPHS[0]: ParagraphScore(0.99, 0.9),
            PARAGRAPHS[1]: ParagraphScore(0.65, 0.2),  # Borderline Stage 1; leans ChatGPT alone.
            PARAGRAPHS[2]: ParagraphScore(0.99, 0.95),
        })
        document = "\n\n".join(PARAGRAPHS)
        base = DecisionSettings(ai_threshold=0.90, human_threshold=0.50)
        unsmoothed = assess(document, scorer, base)
        self.assertEqual([b.verdict for b in unsmoothed.blocks], ["Claude", "Inconclusive", "Claude"])
        self.assertEqual(unsmoothed.blocks[1].reason, "low-confidence")

        smoothed = assess(document, scorer, replace(base, smoothing=SmoothingSettings(stay_probability=0.75)))
        self.assertEqual([b.verdict for b in smoothed.blocks], ["Claude", "Claude", "Claude"])
        self.assertEqual(smoothed.ai_family, "Claude")
        self.assertGreater(smoothed.blocks[1].confidence, unsmoothed.blocks[1].confidence)

    def test_lone_confident_human_paragraph_among_ai_neighbours_keeps_human_verdict(self):
        scorer = StubScorer({
            PARAGRAPHS[0]: ParagraphScore(0.999, 0.95),
            PARAGRAPHS[1]: ParagraphScore(0.05, 0.95),
            PARAGRAPHS[2]: ParagraphScore(0.999, 0.95),
        })
        document = "\n\n".join(PARAGRAPHS)
        settings = DecisionSettings(
            ai_threshold=0.90, human_threshold=0.50,
            smoothing=SmoothingSettings(stay_probability=0.80),
        )
        result = assess(document, scorer, settings)
        self.assertEqual([b.verdict for b in result.blocks], ["Claude", "Human", "Claude"])
        self.assertGreater(result.blocks[1].confidence, 0.50)

    def test_single_paragraph_document_is_unchanged_by_smoothing(self):
        scorer = StubScorer({PARAGRAPHS[1]: ParagraphScore(0.65, 0.8)})
        base = DecisionSettings(ai_threshold=0.90, human_threshold=0.50)
        smoothed = replace(base, smoothing=SmoothingSettings(stay_probability=0.80))
        self.assertEqual(assess(PARAGRAPHS[1], scorer, smoothed), assess(PARAGRAPHS[1], scorer, base))

    def test_not_assessed_blocks_stay_not_assessed_and_do_not_disrupt_smoothing(self):
        scorer = StubScorer({
            PARAGRAPHS[0]: ParagraphScore(0.99, 0.9),
            PARAGRAPHS[1]: ParagraphScore(0.65, 0.9),
            PARAGRAPHS[2]: ParagraphScore(0.99, 0.9),
        })
        document = f"Introduction\n\n{PARAGRAPHS[0]}\n\n{PARAGRAPHS[1]}\n\n{PARAGRAPHS[2]}"
        settings = DecisionSettings(
            ai_threshold=0.90, human_threshold=0.50,
            smoothing=SmoothingSettings(stay_probability=0.75),
        )
        result = assess(document, scorer, settings)
        self.assertIsNone(result.blocks[0].verdict)
        self.assertTrue(result.blocks[0].block.not_assessed)
        self.assertEqual([b.verdict for b in result.blocks[1:]], ["Claude", "Claude", "Claude"])

    def test_smoother_depends_only_on_numeric_scores_and_never_neighbour_text(self):
        alternate_neighbours = (
            "Completely unrelated prose about coastal tides and wooden lighthouses.",
            PARAGRAPHS[1],
            "Another distinct passage discussing alpine rail schedules in winter.",
        )

        class RecordingScorer(StubScorer):
            def __init__(self, scores):
                super().__init__(scores)
                self.received_paragraphs: list[str] = []

            def score(self, paragraphs):
                self.received_paragraphs.extend(paragraphs)
                return super().score(paragraphs)

        first_scorer = RecordingScorer({
            PARAGRAPHS[0]: ParagraphScore(0.99, 0.9),
            PARAGRAPHS[1]: ParagraphScore(0.65, 0.9),
            PARAGRAPHS[2]: ParagraphScore(0.99, 0.9),
        })
        second_scorer = RecordingScorer({
            alternate_neighbours[0]: ParagraphScore(0.99, 0.9),
            alternate_neighbours[1]: ParagraphScore(0.65, 0.9),
            alternate_neighbours[2]: ParagraphScore(0.99, 0.9),
        })
        human_neighbour_scorer = RecordingScorer({
            alternate_neighbours[0]: ParagraphScore(0.01, 0.5),
            alternate_neighbours[1]: ParagraphScore(0.65, 0.9),
            alternate_neighbours[2]: ParagraphScore(0.01, 0.5),
        })
        settings = DecisionSettings(
            ai_threshold=0.90, human_threshold=0.50,
            smoothing=SmoothingSettings(stay_probability=0.75),
        )

        first = assess("\n\n".join(PARAGRAPHS), first_scorer, settings)
        second = assess("\n\n".join(alternate_neighbours), second_scorer, settings)
        shifted = assess("\n\n".join(alternate_neighbours), human_neighbour_scorer, settings)

        # Scorer only ever sees individual Paragraphs, never concatenated neighbour context.
        self.assertEqual(first_scorer.received_paragraphs, list(PARAGRAPHS))
        self.assertEqual(second_scorer.received_paragraphs, list(alternate_neighbours))
        # Completely different neighbour text with identical numeric scores yields identical output.
        self.assertEqual(first.blocks[1].verdict, second.blocks[1].verdict)
        self.assertAlmostEqual(first.blocks[1].confidence, second.blocks[1].confidence)
        # Changing only the neighbours' numeric scores shifts the middle Verdict and Confidence.
        self.assertEqual(first.blocks[1].verdict, "Claude")
        self.assertEqual(shifted.blocks[1].verdict, "Human")
        # Public smoothing API accepts only numeric scores, rejecting prose text.
        with self.assertRaises((TypeError, ValueError)):
            smooth_scores(["neighbour prose", "other prose"], SmoothingSettings(stay_probability=0.75))  # type: ignore[list-item]

    def test_fitted_smoothing_saves_reloads_and_preserves_old_decision_json_compatibility(self):
        data = dataset(essay_rows("t1", "train", 4, heading=False))
        docs = build_training_spliced_documents(data, split="train", seed=0)
        train_scores = {}
        for i in range(4):
            train_scores[f"t1 Human {i}"] = ParagraphScore(0.45 if i in (1, 2) else 0.05, 0.5)
            train_scores[f"t1 Claude {i}"] = ParagraphScore(0.55 if i in (1, 2) else 0.95, 0.9)
            train_scores[f"t1 ChatGPT {i}"] = ParagraphScore(0.55 if i in (1, 2) else 0.95, 0.1)
        base = DecisionSettings(ai_threshold=0.90, human_threshold=0.50, temperature=1.4)
        fitted = fit_smoothing(docs, StubScorer(train_scores), base)
        settings = replace(base, smoothing=fitted)

        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            settings.save(model_dir)
            reloaded = DecisionSettings.load(model_dir)
            self.assertEqual(reloaded, settings)
            self.assertEqual(reloaded.smoothing, fitted)

            doc_scorer = StubScorer({
                PARAGRAPHS[0]: ParagraphScore(0.99, 0.9),
                PARAGRAPHS[1]: ParagraphScore(0.65, 0.9),
                PARAGRAPHS[2]: ParagraphScore(0.99, 0.9),
            })
            self.assertEqual(
                assess("\n\n".join(PARAGRAPHS), doc_scorer, reloaded),
                assess("\n\n".join(PARAGRAPHS), doc_scorer, settings),
            )

            # Backward compatibility: a legacy decision.json without a "smoothing" key still loads.
            legacy_dir = model_dir / "legacy"
            legacy_dir.mkdir()
            legacy_payload = {
                "ai_threshold": 0.99,
                "human_threshold": 0.5,
                "temperature": 1.9,
                "minimum_words": 25,
                "length_thresholds": [[25, 0.99], [50, 0.99], [100, 0.96]],
                "strong_disagreement": 0.99,
            }
            (legacy_dir / DECISION_FILE).write_text(json.dumps(legacy_payload), encoding="utf-8")
            legacy = DecisionSettings.load(legacy_dir)
            self.assertIsNone(legacy.smoothing)
            self.assertEqual(legacy.temperature, 1.9)
            self.assertEqual(legacy.length_thresholds, ((25, 0.99), (50, 0.99), (100, 0.96)))


def _full_metadata(essay: str) -> dict:
    return {
        "corpus": "PERSUADE", "writer_id": f"w-{essay}", "writer_id_is_assumed": False,
        "essay_id": essay, "content_hash": essay, "prompt_id": None, "prompt": None,
        "discipline": None, "genre": None, "l1": None, "country": None,
        "collection_period": "2019", "role": "native-control", "draft_version": None,
        "native_control_group": "PERSUADE", "ell_status": "No",
    }


def _eval_essay_rows(essay: str, split: str, paragraphs: int):
    rows, manifest = essay_rows(essay, split, paragraphs, heading=False)
    meta = _full_metadata(essay)
    for row in rows:
        row["metadata"] = dict(meta)
    return rows, manifest


class EvaluationSmoothingTests(unittest.TestCase):
    def _fixture(self):
        data = dataset(_eval_essay_rows("e1", "test", 3))
        # Human essay has a noisy middle Paragraph (0.92) flanked by confident Human (0.02).
        # AI essays have a borderline middle Paragraph (0.65) flanked by confident AI (0.99).
        scores = {
            "e1 Human 0": ParagraphScore(0.02, 0.5),
            "e1 Human 1": ParagraphScore(0.92, 0.9),
            "e1 Human 2": ParagraphScore(0.02, 0.5),
            "e1 Claude 0": ParagraphScore(0.99, 0.9),
            "e1 Claude 1": ParagraphScore(0.65, 0.9),
            "e1 Claude 2": ParagraphScore(0.99, 0.9),
            "e1 ChatGPT 0": ParagraphScore(0.99, 0.1),
            "e1 ChatGPT 1": ParagraphScore(0.65, 0.1),
            "e1 ChatGPT 2": ParagraphScore(0.99, 0.1),
        }
        return data, scores

    def test_evaluate_reports_false_accusations_and_spliced_results_with_and_without_smoothing(self):
        data, scores = self._fixture()
        spliced_docs = build_spliced_documents(data, "test", seed=0)
        settings = DecisionSettings(
            ai_threshold=0.90, human_threshold=0.50,
            smoothing=SmoothingSettings(stay_probability=0.75),
        )
        report = evaluate(
            StubScorer(scores), data, ("test",), settings, spliced_documents=spliced_docs,
        )
        self.assertIsInstance(report.smoothing_comparison, SmoothingComparison)
        comp = report.smoothing_comparison
        assert comp is not None

        # False accusations: smoothing rescues the isolated noisy Human Paragraph.
        fa_without = comp.false_accusations_without_smoothing["test"]["overall"]["all"]
        fa_with = comp.false_accusations_with_smoothing["test"]["overall"]["all"]
        self.assertEqual((fa_without.writer_accused, fa_without.paragraph_accused), (1, 1))
        self.assertEqual((fa_with.writer_accused, fa_with.paragraph_accused), (0, 0))
        self.assertEqual(report.false_accusations["test"], comp.false_accusations_with_smoothing["test"])

        # Macro-F1 improves because both the Human false accusation and borderline AI misses improve.
        self.assertGreater(comp.macro_f1_with_smoothing["test"], comp.macro_f1_without_smoothing["test"])

        # Spliced-document results: smoothing raises all-AI recall and eliminates k=0 false accusation.
        assert comp.spliced_without_smoothing is not None
        assert comp.spliced_with_smoothing is not None
        self.assertEqual(report.spliced, comp.spliced_with_smoothing)
        self.assertAlmostEqual(comp.spliced_without_smoothing["all"].ai_recall, 4 / 6)
        self.assertAlmostEqual(comp.spliced_with_smoothing["all"].ai_recall, 1.0)
        self.assertEqual(comp.spliced_without_smoothing["none"].documents_flagged, 1)
        self.assertEqual(comp.spliced_with_smoothing["none"].documents_flagged, 0)

    def test_evaluate_without_smoothing_leaves_smoothing_comparison_none(self):
        data, scores = self._fixture()
        spliced_docs = build_spliced_documents(data, "test", seed=0)
        base = DecisionSettings(ai_threshold=0.90, human_threshold=0.50)
        report = evaluate(StubScorer(scores), data, ("test",), base, spliced_documents=spliced_docs)
        self.assertIsNone(report.smoothing_comparison)
        self.assertIsNotNone(report.spliced)
        assert report.spliced is not None
        self.assertAlmostEqual(report.spliced["all"].ai_recall, 4 / 6)

    def test_evaluate_spliced_comparison_returns_with_and_without_smoothing_side_by_side(self):
        data, scores = self._fixture()
        spliced_docs = build_spliced_documents(data, "test", seed=0)
        settings = DecisionSettings(
            ai_threshold=0.90, human_threshold=0.50,
            smoothing=SmoothingSettings(stay_probability=0.75),
        )
        comparison = evaluate_spliced_comparison(StubScorer(scores), spliced_docs, settings)
        self.assertIsInstance(comparison, SplicedSmoothingComparison)
        self.assertAlmostEqual(comparison.without_smoothing["all"].ai_recall, 4 / 6)
        self.assertAlmostEqual(comparison.with_smoothing["all"].ai_recall, 1.0)
        self.assertEqual(comparison.without_smoothing["none"].documents_flagged, 1)
        self.assertEqual(comparison.with_smoothing["none"].documents_flagged, 0)

    def test_evaluate_smoothing_keeps_matched_triplet_sources_isolated_per_essay(self):
        # Human essay has borderline 0.65 surrounded by confident Human (0.02), while the same
        # essay's Claude/ChatGPT counterparts score 0.999. Smoothing must never leak AI triplet
        # counterparts into the Human essay's scores.
        data = dataset(_eval_essay_rows("e1", "test", 3))
        scores = {
            "e1 Human 0": ParagraphScore(0.02, 0.5),
            "e1 Human 1": ParagraphScore(0.65, 0.9),
            "e1 Human 2": ParagraphScore(0.02, 0.5),
            "e1 Claude 0": ParagraphScore(0.999, 0.9),
            "e1 Claude 1": ParagraphScore(0.999, 0.9),
            "e1 Claude 2": ParagraphScore(0.999, 0.9),
            "e1 ChatGPT 0": ParagraphScore(0.999, 0.1),
            "e1 ChatGPT 1": ParagraphScore(0.999, 0.1),
            "e1 ChatGPT 2": ParagraphScore(0.999, 0.1),
        }
        settings = DecisionSettings(
            ai_threshold=0.90, human_threshold=0.50,
            smoothing=SmoothingSettings(stay_probability=0.80),
        )
        report = evaluate(StubScorer(scores), data, ("test",), settings)
        fa = report.false_accusations["test"]["overall"]["all"]
        self.assertEqual((fa.writer_accused, fa.paragraph_accused), (0, 0))
        # Because Human neighbours pull 0.65 below 0.50, all 3 Human Paragraphs become Human
        # (inconclusive_rate drops to 0).
        self.assertEqual(report.inconclusive_rate["test"], 0.0)


class FitSmoothingScriptTests(unittest.TestCase):
    def test_fit_smoothing_script_fits_evaluates_and_saves_smoothing_eval_json(self):
        from paragraph_provenance.tfidf import train_tfidf

        t1_rows, t1_manifest = _eval_essay_rows("t1", "train", 3)
        t2_rows, t2_manifest = _eval_essay_rows("t2", "train", 3)
        v1_rows, v1_manifest = _eval_essay_rows("v1", "validation", 3)
        e1_rows, e1_manifest = _eval_essay_rows("e1", "test", 3)
        # Give each Source distinct vocabulary so TF-IDF learns clean scores on the tiny fixture.
        vocab = {"Human": "garden meadow river stone", "Claude": "algorithm theorem lattice",
                 "ChatGPT": "satellite orbit telescope"}
        for rows in (t1_rows, t2_rows, v1_rows, e1_rows):
            for row in rows:
                row["text"] = f"{vocab[row['source']]} {row['text']}"
        data = dataset((t1_rows, t1_manifest), (t2_rows, t2_manifest),
                       (v1_rows, v1_manifest), (e1_rows, e1_manifest))
        tfidf = train_tfidf(data)

        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory)
            (out_dir / "dataset.json").write_text(json.dumps(asdict(data)), encoding="utf-8")
            with (out_dir / "models.pkl").open("wb") as handle:
                pickle.dump({"scorers": {"tfidf": tfidf}}, handle)

            script = Path(__file__).resolve().parents[1] / "scripts" / "fit_smoothing.py"
            completed = subprocess.run(
                [sys.executable, str(script), str(out_dir), "--scorer", "tfidf", "--train-split", "validation"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(completed.returncode, 0, msg=completed.stderr)

            eval_path = out_dir / "smoothing-eval.json"
            self.assertTrue(eval_path.exists())
            payload = json.loads(eval_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["dataset_hash"], data.input_hash)
            self.assertEqual(payload["train_split"], "validation")
            tfidf_res = payload["results"]["tfidf"]
            self.assertIn("stay_probability", tfidf_res["smoothing"])
            self.assertGreaterEqual(tfidf_res["smoothing"]["stay_probability"], 0.5)
            self.assertIn("without_smoothing", tfidf_res["false_accusations"])
            self.assertIn("with_smoothing", tfidf_res["false_accusations"])
            self.assertIn("without_smoothing", tfidf_res["spliced"])
            self.assertIn("with_smoothing", tfidf_res["spliced"])
