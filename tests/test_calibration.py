import math
import random
import tempfile
import unittest
from pathlib import Path

from paragraph_provenance.assessment import DecisionSettings, assess
from paragraph_provenance.calibration import (
    band_settings, choose_minimum_length, expected_calibration_error, fit_temperature,
    fitted_settings, tune_ai_threshold, tune_band_thresholds,
)
from paragraph_provenance.scoring import ParagraphScore
from tests.support import StubScorer


LONG = "The council planted new trees along the river path last spring for the town."
SHORT = "Trees grew."


class InconclusiveTests(unittest.TestCase):
    def test_paragraphs_under_the_minimum_length_are_inconclusive_too_short(self):
        scorer = StubScorer({LONG: ParagraphScore(0.99, 0.9), SHORT: ParagraphScore(0.99, 0.9)})
        result = assess(f"{LONG}\n\n{SHORT}", scorer, DecisionSettings(minimum_words=5))
        self.assertEqual([b.verdict for b in result.blocks], ["Claude", "Inconclusive"])
        self.assertEqual([b.reason for b in result.blocks], [None, "too-short"])

    def test_scores_either_side_of_the_thresholds_give_a_verdict_or_low_confidence(self):
        settings = DecisionSettings(ai_threshold=0.9, human_threshold=0.4)
        expected = {0.95: ("ChatGPT", None), 0.9: ("ChatGPT", None), 0.89: ("Inconclusive", "low-confidence"),
                    0.4: ("Inconclusive", "low-confidence"), 0.39: ("Human", None)}
        for p_ai, (verdict, reason) in expected.items():
            block = assess(LONG, StubScorer({LONG: ParagraphScore(p_ai, 0.2)}), settings).blocks[0]
            self.assertEqual((block.verdict, block.reason), (verdict, reason), p_ai)

    def test_every_verdict_carries_a_confidence(self):
        settings = DecisionSettings(ai_threshold=0.9, human_threshold=0.4, temperature=2.0, minimum_words=5)
        for p_ai in (0.01, 0.5, 0.99):
            text = f"{LONG}\n\n{SHORT}"
            scorer = StubScorer({LONG: ParagraphScore(p_ai, 0.7), SHORT: ParagraphScore(p_ai, 0.7)})
            for block in assess(text, scorer, settings).blocks:
                self.assertIsNotNone(block.confidence)
                self.assertTrue(0.5 <= block.confidence <= 1 or block.verdict != "Human")

    def test_temperature_is_applied_before_the_thresholds(self):
        # logit(0.8) / 2 gives 0.667: AI at T=1, below an AI threshold of 0.7 at T=2.
        scorer = StubScorer({LONG: ParagraphScore(0.8, 0.9)})
        self.assertEqual(assess(LONG, scorer, DecisionSettings(ai_threshold=0.7)).blocks[0].verdict, "Claude")
        sharp = assess(LONG, scorer, DecisionSettings(ai_threshold=0.7, human_threshold=0.5, temperature=2.0))
        self.assertEqual(sharp.blocks[0].verdict, "Inconclusive")
        self.assertAlmostEqual(sharp.blocks[0].confidence, 2 / 3 * 0.9)


class FittingTests(unittest.TestCase):
    def test_threshold_tuning_picks_the_loosest_threshold_within_the_cap(self):
        # 200 writers: the cap of 1% allows 2 to be accused.
        humans = [(f"w{i}", i / 1000) for i in range(198)] + [("x", 0.95), ("y", 0.97)]
        humans += [("w5", 0.5)]  # A second Paragraph from one writer counts once, at its worst.
        fit = tune_ai_threshold(humans, 0.01)
        self.assertEqual((fit.writers, fit.accused), (200, 2))
        self.assertGreater(fit.threshold, 0.5)
        self.assertLessEqual(fit.threshold, 0.95)
        # Any looser threshold would accuse a third writer.
        self.assertEqual(sum(p >= 0.5 for _, p in humans if _ != "w5") + 1, 3)

    def test_threshold_tuning_with_ties_stays_within_the_cap(self):
        fit = tune_ai_threshold([(i, 0.9 if i < 3 else 0.1) for i in range(100)], 0.02)
        self.assertEqual(fit.accused, 0)
        self.assertGreater(fit.threshold, 0.9)

    def test_upper_bound_tuning_is_stricter_than_the_observed_rate(self):
        humans = [(i, i / 400) for i in range(400)]
        observed = tune_ai_threshold(humans, 0.01)
        bounded = tune_ai_threshold(humans, 0.01, use_upper_bound=True)
        self.assertEqual(observed.accused, 4)
        self.assertLess(bounded.accused, observed.accused)
        self.assertLessEqual(bounded.upper_95, 0.01)

    def test_temperature_scaling_improves_a_miscalibrated_scorer(self):
        rng = random.Random(0)
        labels = [rng.random() < 0.5 for _ in range(2000)]
        # True probability sigmoid(z); the Scorer reports sigmoid(3z), far too confident.
        z = [rng.gauss(1 if label else -1, 1.0) for label in labels]
        truth = [1 / (1 + math.exp(-(2 * v))) for v in z]
        labels = [rng.random() < t for t in truth]
        reported = [1 / (1 + math.exp(-(6 * v))) for v in z]
        temperature = fit_temperature(reported, labels)
        self.assertAlmostEqual(temperature, 3.0, delta=0.5)
        self.assertLess(expected_calibration_error(reported, labels, temperature),
                        expected_calibration_error(reported, labels) / 2)

    def test_minimum_length_is_the_shortest_length_with_useful_recall_under_the_cap(self):
        humans = [(f"h{i}", 30, 0.2 + i / 200) for i in range(100)]   # Short humans look AI-like.
        humans += [(f"l{i}", 60, i / 400) for i in range(100)]
        ai = [(30, 0.6)] * 50 + [(60, 0.9)] * 50
        fit = choose_minimum_length(humans, ai, candidates=(0, 50, 100))
        self.assertEqual(fit.minimum_words, 50)
        self.assertEqual(fit.band_recall[0], 0.0)
        self.assertEqual(fit.band_recall[50], 1.0)

    def test_fitted_values_are_saved_with_the_model_and_reloaded_for_assess(self):
        humans = [(i, 50, i / 200) for i in range(200)]
        length = choose_minimum_length(humans, [(60, 0.99)] * 10, candidates=(0, 10))
        settings = fitted_settings(1.7, length)
        with tempfile.TemporaryDirectory() as directory:
            settings.save(Path(directory))
            reloaded = DecisionSettings.load(Path(directory))
        self.assertEqual(reloaded, settings)
        self.assertEqual(reloaded.temperature, 1.7)
        scorer = StubScorer({LONG: ParagraphScore(0.999, 0.9)})
        self.assertEqual(assess(LONG, scorer, reloaded), assess(LONG, scorer, settings))


if __name__ == "__main__":
    unittest.main()


def words(n: int) -> str:
    return " ".join(["word"] * n)


class LengthBandTests(unittest.TestCase):
    def test_each_paragraph_uses_the_threshold_of_its_length_band(self):
        settings = DecisionSettings(ai_threshold=0.99, human_threshold=0.5, minimum_words=5,
                                    length_thresholds=((5, 0.99), (10, 0.8)))
        short, long = words(6), words(12)
        scorer = StubScorer({short: ParagraphScore(0.9, 0.9), long: ParagraphScore(0.9, 0.9)})
        result = assess(f"{short}\n\n{long}", scorer, settings)
        self.assertEqual([b.verdict for b in result.blocks], ["Inconclusive", "Claude"])
        self.assertEqual(settings.threshold_for(3), 0.99)

    def test_band_thresholds_are_saved_and_reloaded(self):
        settings = DecisionSettings(ai_threshold=0.99, human_threshold=0.5, temperature=1.5,
                                    minimum_words=25, length_thresholds=((25, 0.99), (50, 0.9)))
        with tempfile.TemporaryDirectory() as directory:
            settings.save(Path(directory))
            self.assertEqual(DecisionSettings.load(Path(directory)), settings)

    def test_band_thresholds_must_ascend_and_stay_above_the_human_threshold(self):
        with self.assertRaises(ValueError):
            DecisionSettings(length_thresholds=((50, 0.9), (25, 0.95)))
        with self.assertRaises(ValueError):
            DecisionSettings(ai_threshold=0.9, human_threshold=0.6, length_thresholds=((25, 0.5),))

    def test_short_paragraphs_get_a_stricter_threshold_and_the_writer_cap_holds(self):
        # 200 writers, so the 1% cap allows 2 accused. Short Human Paragraphs score high and long
        # ones low, so one threshold for all lengths would have to accuse short writers or miss
        # long AI Paragraphs.
        rng = random.Random(0)
        humans = [(f"w{i}", 30, rng.uniform(0.5, 0.97)) for i in range(100)]
        humans += [(f"w{i}", 120, rng.uniform(0.0, 0.6)) for i in range(100, 200)]
        ai = [(30, 0.99)] * 20 + [(120, 0.8)] * 20
        fit = tune_band_thresholds(humans, ai, bands=(25, 100))
        short, long = dict(fit.thresholds)[25], dict(fit.thresholds)[100]
        self.assertGreater(short, 0.9)
        self.assertLess(long, 0.8)
        self.assertEqual((fit.ai_caught, fit.ai_total), (40, 40))
        self.assertLessEqual(fit.groups["all"].accused, 2)
        accused = {w for w, n, p in humans if p >= dict(fit.thresholds)[25 if n < 100 else 100]}
        self.assertEqual(len(accused), fit.groups["all"].accused)

    def test_every_group_is_held_to_the_cap(self):
        # The "native" group is 100 writers whose Paragraphs score highest, so on its own it
        # allows only 1 accusation; the whole pool of 300 would allow 3. Catching the second AI
        # group costs one writer, the third group two more.
        humans = [(f"n{i}", 60, 0.95 + i / 10_000) for i in range(100)]
        humans += [(f"l{i}", 60, i / 1000) for i in range(200)]
        ai = [(60, 0.999)] * 10 + [(60, 0.95985)] * 5 + [(60, 0.95965)] * 5
        native = {f"n{i}" for i in range(100)}
        overall = tune_band_thresholds(humans, ai, bands=(25,))
        separate = tune_band_thresholds(humans, ai, bands=(25,), groups={"all": {w for w, _, _ in humans},
                                                                         "native": native})
        self.assertEqual(overall.groups["all"].accused, 3)
        self.assertEqual(separate.groups["native"].accused, 1)
        self.assertGreater(dict(separate.thresholds)[25], dict(overall.thresholds)[25])

    def test_upper_bound_tuning_refuses_a_group_too_small_to_show_the_cap(self):
        humans = [(f"w{i}", 60, 0.1) for i in range(50)]
        with self.assertRaises(ValueError):
            tune_band_thresholds(humans, [(60, 0.9)], bands=(25,), use_upper_bound=True)

    def test_band_settings_use_the_strictest_band_below_the_first(self):
        humans = [(f"w{i}", 30 if i % 2 else 120, i / 400) for i in range(200)]
        fit = tune_band_thresholds(humans, [(30, 0.99), (120, 0.99)], bands=(25, 100))
        settings = band_settings(1.2, fit, minimum_words=25)
        self.assertEqual(settings.length_thresholds, fit.thresholds)
        self.assertEqual(settings.ai_threshold, max(t for _, t in fit.thresholds))
        self.assertEqual(settings.minimum_words, 25)
