import csv
import json
import pickle
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from paragraph_provenance.assessment import DecisionSettings, assess
from paragraph_provenance.dataset import FrozenDataset
from paragraph_provenance.evaluation import evaluate
from paragraph_provenance.generation import GeneratedText, SOURCES
from paragraph_provenance.pilot_gate import main
from tests.support import ScriptedGenerator


class PilotCommandTests(unittest.TestCase):
    def test_command_builds_trains_and_reports_with_scripted_generator(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            pelic = root / "corpora" / "pelic" / "repo"
            (pelic / "corpus_files").mkdir(parents=True)
            prompts = ["Describe a repair.", "Discuss public transportation.", "Explain a recipe."]
            with (pelic / "corpus_files" / "question.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("question_id", "stem"))
                writer.writerows(enumerate(prompts, start=1))
            with (pelic / "PELIC_compiled.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("answer_id", "anon_id", "L1", "semester", "class_id",
                                 "question_id", "version", "text"))
                for index, topic in enumerate(("fence", "bus", "pie"), start=1):
                    writer.writerow((index, f"writer-{index}", "Japanese", "2011_fall", "w",
                                     index, 1, f"Generic_Name\nI told my neighbor about the {topic}."))
            generator = ScriptedGenerator({
                f"PELIC:{essay}:1:{source}": GeneratedText(text, "2026-01-01")
                for essay in range(1, 4)
                for source, text in (
                    ("Claude", "A neighbor offered assistance when asked for advice."),
                    ("ChatGPT", "Our conversation started at the local community center."),
                )
            })
            output = root / "artifacts" / "pilot"
            stdout = StringIO()
            with redirect_stdout(stdout):
                status = main(
                    ["--corpora-root", str(root / "corpora"), "--corpus", "pelic",
                     "--output-dir", str(output), "--target-triplets", "3",
                     "--eval-set", "unseen-model"], generator=generator,
                )
            self.assertEqual(status, 0)
            report_json = (output / "gate-report.json").read_text(encoding="utf-8")
            self.assertEqual(stdout.getvalue(), report_json)
            self.assertTrue((output / "dataset.json").is_file())
            self.assertTrue((output / "models.pkl").is_file())

            report = json.loads(report_json)
            test_metrics = report["evaluation"]["confound_macro_f1"]["test"]
            self.assertEqual(set(test_metrics), {"length", "register_readability", "topic"})
            self.assertEqual(set(report["evaluation"]["pilot_gate"]), {"i", "ii", "iii", "iv"})
            self.assertEqual(report["evaluation"]["pilot_gate"]["iv"]["measured"]["status"], "missing-cohort")
            dataset = FrozenDataset.load(output)
            self.assertIn("unseen-model", report["evaluation"]["margin_over_best_confound"])
            held_out_rows = dataset.paragraphs_for("unseen-model")
            self.assertEqual(len(held_out_rows), 3)
            held_out_context = held_out_rows[0]["triplet_id"]
            self.assertEqual(
                {entry["model"] for entry in dataset.generation_manifest
                 if entry["writing_context_id"] == held_out_context},
                {"scripted-claude-held-out", "scripted-chatgpt-held-out"},
            )
            with (output / "models.pkl").open("rb") as file:
                scorers = pickle.load(file)["scorers"]
            for name in test_metrics:
                with self.subTest(confound=name):
                    scorer = scorers[name]
                    settings = DecisionSettings()
                    assessment = assess("I told my neighbor about the fence.", scorer, settings)
                    self.assertIn(assessment.blocks[0].verdict, SOURCES)
                    self.assertEqual(evaluate(scorer, dataset, ("test",), settings).macro_f1["test"],
                                     test_metrics[name])

            unused_generator = ScriptedGenerator({})
            stderr = StringIO()
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                main(
                    ["--corpora-root", str(root / "corpora"), "--corpus", "pelic",
                     "--output-dir", str(root / "artifacts" / "missing"), "--eval-set", "eval-only"],
                    generator=unused_generator,
                )
            self.assertEqual(error.exception.code, 2)
            self.assertIn("Requested evaluation set 'eval-only' has no assessable Paragraphs", stderr.getvalue())
            self.assertEqual(unused_generator.requests, {})

    def test_invalid_options_are_rejected_before_generation(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "pelic").mkdir()
            generator = ScriptedGenerator({})
            for options, message in (
                (["--eval-set", "tset"], "invalid choice"),
                (["--corpus", "icnale"], "Corpus root is not a directory"),
                (["--ledger", str(root / "missing.sqlite3")], "Cannot open generation ledger"),
                (["--eval-set", "unseen-corpus"], "requires --held-out-corpus"),
                (["--eval-set", "unseen-discipline"], "built-in readers lack discipline labels"),
                (["--eval-set", "unseen-model", "--held-out-model-triplets", "0"], "must be positive"),
            ):
                with self.subTest(options=options):
                    stderr = StringIO()
                    with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                        main(["--corpora-root", str(root), "--corpus", "pelic", *options],
                             generator=generator)
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn(message, stderr.getvalue())
                    self.assertEqual(generator.requests, {})
