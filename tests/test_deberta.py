import importlib.util
import tempfile
import unittest
from pathlib import Path

from paragraph_provenance.assessment import DecisionSettings, assess
from paragraph_provenance.dataset import build_dataset
from paragraph_provenance.evaluation import evaluate
from tests import test_pipeline


HAS_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "sentencepiece"))


@unittest.skipUnless(HAS_TORCH, "needs the optional deberta extra: uv sync --extra deberta")
class DebertaSmokeTests(unittest.TestCase):
    """Fine-tunes a tiny randomly initialized DeBERTa-v3 with the real tokenizer, on CPU.

    The first run downloads the DeBERTa-v3-base tokenizer files (a few MB) into the Hugging Face
    cache.
    """
    setUp = test_pipeline.WalkingSkeletonTests.setUp

    def test_trained_scorer_works_with_assess_and_evaluate_and_reloads_identically(self):
        from paragraph_provenance.deberta import DebertaScorer, DebertaSettings, train_deberta

        dataset = build_dataset(self.corpora, self.generator, self.config)
        settings = DebertaSettings(
            epochs=2, batch_size=4, accumulation_steps=1, max_length=32, device="cpu",
            config_overrides=dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                                  intermediate_size=64, pooler_hidden_size=32),
        )
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory) / "deberta"
            scorer = train_deberta(dataset, settings, model_dir, log=lambda _: None)
            again = train_deberta(dataset, settings, log=lambda _: None)
            reloaded = DebertaScorer.load(model_dir, device="cpu")
            record = (model_dir / "training.json").read_text(encoding="utf-8")

        text = "We stained the fence.\n\nThe stain dried overnight."
        assessment = assess(text, scorer, DecisionSettings())
        self.assertEqual(len(assessment.blocks), 2)
        for block in assessment.blocks:
            self.assertIn(block.verdict, {"Human", "Claude", "ChatGPT"})
            self.assertIsNotNone(block.confidence)
        report = evaluate(scorer, dataset, ("test",), DecisionSettings())
        self.assertIn("test", report.macro_f1)

        paragraphs = ["We stained the fence.", "The stain dried overnight."]
        self.assertEqual(scorer.labels, ("Human", "Claude", "ChatGPT"))
        for first, second, third in zip(scorer.score(paragraphs), reloaded.score(paragraphs),
                                        again.score(paragraphs), strict=True):
            self.assertAlmostEqual(first.p_ai, second.p_ai, places=5)
            self.assertAlmostEqual(first.p_ai, third.p_ai, places=5)  # Seeded.
        self.assertIn(dataset.input_hash, record)
        for key in ('"settings"', '"torch"', '"transformers"', '"selected_epoch"'):
            self.assertIn(key, record)

    def test_model_input_is_the_single_paragraph_only(self):
        from paragraph_provenance.deberta import DebertaScorer

        seen = []

        class Tokenizer:
            def __call__(self, texts, **_):
                seen.extend(texts)
                raise StopIteration

        scorer = DebertaScorer.__new__(DebertaScorer)
        scorer.tokenizer, scorer.batch_size, scorer.max_length = Tokenizer(), 32, 16
        scorer.labels = ("Human", "Claude", "ChatGPT")
        with self.assertRaises(StopIteration):
            assess("First paragraph here.\n\nSecond paragraph here.", scorer, DecisionSettings())
        self.assertEqual(sorted(seen), ["First paragraph here.", "Second paragraph here."])


if __name__ == "__main__":
    unittest.main()
