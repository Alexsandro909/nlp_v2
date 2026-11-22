import csv
import json
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from paragraph_provenance.dataset import DatasetConfig, build_dataset
from paragraph_provenance.generation import GeneratedText, GenerationFailure, Generator
from paragraph_provenance.pelic import read_pelic
from tests.support import ScriptedGenerator, StubScorer


class WalkingSkeletonTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        corpus = root / "PELIC_compiled.csv"
        fields = ("answer_id,anon_id,L1,gender,semester,placement_test,course_id,"
                  "level_id,class_id,question_id,version,text_len,text,tokens,tok_lem_POS")
        with corpus.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fields.split(","))
            writer.writeheader()
            for index in range(1, 4):
                writer.writerow({
                    "answer_id": index,
                    "anon_id": f"student-{index}",
                    "L1": "Japanese",
                    "semester": "2011_fall",
                    "class_id": "w",
                    "question_id": index,
                    "version": 1,
                    "text": f"We mended the {('wooden', 'garden', 'broken')[index - 1]} fence."
                            "\n\nOur neighbor brought spare nails.",
                })
        prompts = root / "question.csv"
        prompts.write_text(
            "question_id,question_type_id,stem,allow_text\n"
            "1,1,Describe a repair.,1\n2,1,Describe a favor.,1\n3,1,Describe a chore.,1\n",
            encoding="utf-8",
        )
        self.corpora = (tuple(read_pelic(corpus, prompts)),)
        self.config = DatasetConfig(root / "dataset")
        self.generator = ScriptedGenerator({
            f"PELIC:{essay}:{position}:{source}": GeneratedText(text, "2026-01-01")
            for essay in range(1, 4)
            for position in range(2)
            for source, text in (
                ("Claude", "The damaged boards needed replacing."),
                ("ChatGPT", "A simple repair improved safety."),
            )
        })

    def test_build_freezes_matched_triplets_and_keeps_each_essay_together(self):
        dataset = build_dataset(self.corpora, self.generator, self.config)

        self.assertEqual(len(dataset.paragraphs), 18)
        self.assertEqual(len(dataset.generation_manifest), 12)
        self.assertEqual(dataset.rejection_audit, ())
        self.assertEqual(set(dataset.split_manifest.values()), {"train", "validation", "test"})
        for essay in ("1", "2", "3"):
            rows = [row for row in dataset.paragraphs if row["metadata"]["essay_id"] == essay]
            self.assertEqual(len(rows), 6)
            self.assertEqual(len({dataset.split_manifest[row["paragraph_id"]] for row in rows}), 1)
            for position in (0, 1):
                triplet = [row for row in rows if row["position"] == position]
                self.assertEqual({row["triplet_id"] for row in triplet}, {f"PELIC:{essay}:{position}"})
                self.assertEqual({row["source"] for row in triplet}, {"Human", "Claude", "ChatGPT"})
        entry = dataset.generation_manifest[0]
        self.assertEqual(entry["writing_context_id"], "PELIC:1:0")
        self.assertEqual(entry["date"], "2026-01-01")
        self.assertEqual(entry["reason"], "accepted")

        request = self.generator.requests["PELIC:1:1:Claude"]
        self.assertEqual(request.writing_context.prompt, "Describe a repair.")
        self.assertEqual(request.writing_context.preceding_paragraphs, ("We mended the wooden fence.",))
        self.assertEqual(request.target_length, 5)
        self.assertEqual(request.target_sentence_lengths, (5,))
        self.assertEqual(request.source, "Claude")

        replay = build_dataset(self.corpora, ScriptedGenerator({}), self.config)
        self.assertEqual(replay, dataset)

    def test_rejections_exclude_entire_triplets_and_are_audited(self):
        examples = {
            "PELIC:1:0:Claude": ("Here is the next paragraph: one two three four five", "meta_text"),
            "PELIC:1:1:Claude": ("Too short", "length"),
            "PELIC:2:0:Claude": ("One two three four five six seven eight nine", "length"),
            "PELIC:2:1:Claude": ("Our neighbor brought spare nails.", "overlap"),
        }
        for request_id, (text, _) in examples.items():
            self.generator.outputs[request_id] = GeneratedText(text, "2026-01-01")
        dataset = build_dataset(self.corpora, self.generator, self.config)
        rejected = {f'{e["writing_context_id"]}:{e["source"]}': e["reason"] for e in dataset.rejection_audit}
        self.assertEqual(rejected, {key: value[1] for key, value in examples.items()})
        self.assertEqual(dataset.rejection_counts,
                         {"meta_text": 1, "length": 2, "overlap": 1, "generation_failed": 0})
        self.assertEqual(dataset.incomplete_triplet_count, 4)
        self.assertEqual({row["paragraph_id"] for row in dataset.paragraphs}, {
            f"PELIC:3:{position}:{source}"
            for position in (0, 1) for source in ("Human", "Claude", "ChatGPT")
        })
        self.assertEqual(dataset.incomplete_triplet_ids,
                         ("PELIC:1:0", "PELIC:1:1", "PELIC:2:0", "PELIC:2:1"))
        manifest = {f'{e["writing_context_id"]}:{e["source"]}': e for e in dataset.generation_manifest}
        for request_id, (_, reason) in examples.items():
            self.assertFalse(manifest[request_id]["accepted"])
            self.assertEqual(manifest[request_id]["reason"], reason)
        self.assertEqual(dataset.config["incomplete_triplet_rule"], "exclude")
        self.assertEqual(build_dataset(self.corpora, ScriptedGenerator({}), self.config), dataset)

    def test_best_of_n_keeps_the_passing_candidate_closest_in_register(self):
        config = replace(self.config, candidates_per_request=3)
        self.generator.outputs.update({
            # Human: "We mended the wooden fence." Candidate 0 is the default Claude text.
            "PELIC:1:0:Claude:1": GeneratedText("We repaired the garden gate.", "2026-01-01"),
            "PELIC:1:0:Claude:2": GeneratedText("Sure! We mended the gate.", "2026-01-01"),
            # One failing candidate does not sink the triplet when another passes.
            "PELIC:1:1:Claude": GeneratedText("Too short", "2026-01-01"),
            "PELIC:1:1:Claude:1": GeneratedText("The damaged boards needed replacing.", "2026-01-01"),
            "PELIC:1:1:Claude:2": GeneratedText("Too short", "2026-01-01"),
        })
        dataset = build_dataset(self.corpora, self.generator, config)

        self.assertEqual(len(dataset.generation_manifest), 36)
        self.assertEqual(dataset.incomplete_triplet_count, 0)
        self.assertEqual(len(dataset.paragraphs), 18)
        texts = {row["paragraph_id"]: row["text"] for row in dataset.paragraphs}
        self.assertEqual(texts["PELIC:1:0:Claude"], "We repaired the garden gate.")
        self.assertEqual(texts["PELIC:1:1:Claude"], "The damaged boards needed replacing.")

        entries = sorted((e for e in dataset.generation_manifest
                          if e["writing_context_id"] == "PELIC:1:0" and e["source"] == "Claude"),
                         key=lambda e: e["candidate"])
        self.assertEqual([(e["candidate"], e["reason"], e["accepted"]) for e in entries],
                         [(0, "not_selected", False), (1, "accepted", True), (2, "meta_text", False)])
        self.assertLess(entries[1]["register_distance"], entries[0]["register_distance"])
        self.assertNotIn("register_distance", entries[2])
        # Candidates differ only by index, so selection cannot shift the model or style mix.
        self.assertEqual(len({e["request_id"] for e in entries}), 3)
        self.assertEqual(len({(e["model"], e["prompt_style"], e["temperature"]) for e in entries}), 1)
        # A candidate that passed but lost is not a rejection.
        self.assertEqual(dataset.rejection_counts,
                         {"meta_text": 1, "length": 2, "overlap": 0, "generation_failed": 0})
        self.assertEqual({e["reason"] for e in dataset.rejection_audit}, {"meta_text", "length"})
        self.assertEqual(dataset.config["candidates_per_request"], 3)
        self.assertEqual(build_dataset(self.corpora, ScriptedGenerator({}), config), dataset)

    def test_single_candidate_builds_record_no_selection(self):
        dataset = build_dataset(self.corpora, self.generator, self.config)
        self.assertNotIn("candidates_per_request", dataset.config)
        self.assertTrue(all("candidate" not in e and "register_distance" not in e
                            for e in dataset.generation_manifest))

    def test_placeholder_sign_offs_are_trimmed_and_other_placeholders_rejected(self):
        cases = [
            ("The old boards were replaced. Sincerely, [Your Name]", "accepted", True),
            ("The old boards were replaced.\n\nBest regards,\n[Your Name]\n", "accepted", True),
            ("The old boards were replaced. Thanks, [Name]", "accepted", True),
            ("The old boards were replaced. [Your Name]", "accepted", True),
            ("Dear [Recipient Name], the old boards were replaced.", "meta_text", False),
            ("[Insert name] replaced the old boards.", "meta_text", False),
            ("Sincerely, [Your Name] replaced the old boards.", "meta_text", False),
            ("The old boards were replaced [sic] quickly.", "accepted", False),
            ("Thank you for replacing the old boards.", "accepted", False),
        ]
        for index, (text, reason, trimmed) in enumerate(cases):
            with self.subTest(text=text):
                config = replace(self.config, output_dir=self.config.output_dir / str(index), length_tolerance=1)
                self.generator.outputs["PELIC:1:0:Claude"] = GeneratedText(text, "2026-01-01")
                dataset = build_dataset(self.corpora, self.generator, config)
                entry = next(e for e in dataset.generation_manifest
                             if e["writing_context_id"] == "PELIC:1:0" and e["source"] == "Claude")
                self.assertEqual((entry["reason"], entry["trimmed_sign_off"]), (reason, trimmed))
                if reason == "accepted" and trimmed:
                    row = next(r for r in dataset.paragraphs if r["paragraph_id"] == "PELIC:1:0:Claude")
                    self.assertEqual(row["text"], "The old boards were replaced.")

    def test_rejection_boundaries_and_short_overlap(self):
        cases = [
            ("Sure! apples pears oranges grapes melon", "meta_text"),
            ("Sure. apples pears oranges grapes melon", "meta_text"),
            ("Sure, here is a paragraph about apples.", "meta_text"),
            ("Sure thing, apples pears oranges grapes melon", "meta_text"),
            ("Sure, uniforms make school safer.", "accepted"),
            ("**Here's the next paragraph:** We left.", "meta_text"),
            ("  > # __Here is the next paragraph:__ We left.", "meta_text"),
            ("**Sure, uniforms make school safer.", "accepted"),
            ("Certainly, apples pears oranges grapes melon", "meta_text"),
            ("As an AI, apples pears oranges grapes melon", "meta_text"),
            ("Here\u2019s the next paragraph: apples pears oranges grapes melon", "meta_text"),
            ("Here is the next paragraph: apples pears oranges grapes melon", "meta_text"),
            ("<quote>Here is the next paragraph:</quote> apples pears oranges grapes melon", "meta_text"),
            ("apples pears oranges grapes melon. Let me know if you need more.", "meta_text"),
            ("He said sure! before leaving town today.", "accepted"),
            ("She quoted here is the next paragraph: yesterday.", "accepted"),
            ("They said let me know if it rains today.", "accepted"),
        ]
        for index, (text, expected) in enumerate(cases):
            with self.subTest(text=text):
                config = replace(self.config, output_dir=self.config.output_dir / str(index), length_tolerance=1)
                self.generator.outputs["PELIC:1:0:Claude"] = GeneratedText(text, "2026-01-01")
                dataset = build_dataset(self.corpora, self.generator, config)
                entry = next(e for e in dataset.generation_manifest
                             if e["writing_context_id"] == "PELIC:1:0" and e["source"] == "Claude")
                self.assertEqual(entry["reason"], expected)

        doc = replace(self.corpora[0][0], text="Two words.")
        outputs = {f"PELIC:1:0:{source}": GeneratedText("Two words.", "2026-01-01")
                   for source in ("Claude", "ChatGPT")}
        dataset = build_dataset(((doc,),), ScriptedGenerator(outputs),
                                replace(self.config, output_dir=self.config.output_dir / "short"))
        self.assertEqual([e["reason"] for e in dataset.generation_manifest], ["overlap", "overlap"])

        doc = replace(doc, text="one two three four five six seven eight nine ten")
        outputs = {f"PELIC:1:0:Claude": GeneratedText("a b c d e f g", "2026-01-01"),
                   f"PELIC:1:0:ChatGPT": GeneratedText("a b c d e f g h i j k l m", "2026-01-01")}
        dataset = build_dataset(((doc,),), ScriptedGenerator(outputs),
                                replace(self.config, output_dir=self.config.output_dir / "bounds"))
        self.assertTrue(all(e["accepted"] for e in dataset.generation_manifest))

    def test_old_freeze_reports_incompatibility(self):
        self.config.output_dir.mkdir()
        (self.config.output_dir / "dataset.json").write_text(json.dumps({"input_hash": "old"}))
        with self.assertRaisesRegex(ValueError, "incompatible freeze|inputs changed"):
            build_dataset(self.corpora, self.generator, self.config)

    def test_generation_failures_leave_output_location_retryable(self):
        failed_ids = ("PELIC:1:0:Claude", "PELIC:2:1:ChatGPT")
        original = {request_id: self.generator.outputs[request_id] for request_id in failed_ids}
        for request_id in failed_ids:
            self.generator.outputs[request_id] = GenerationFailure("temporary failure", "2026-01-01")

        with self.assertRaisesRegex(RuntimeError, "Generation failed") as error:
            build_dataset(self.corpora, self.generator, self.config)
        for request_id in failed_ids:
            self.assertIn(request_id, str(error.exception))

        self.generator.outputs.update(original)
        self.generator.requests.clear()
        dataset = build_dataset(self.corpora, self.generator, self.config)
        self.assertTrue(set(failed_ids).issubset(self.generator.requests))
        self.assertEqual(len(dataset.paragraphs), 18)
        self.assertEqual(dataset.rejection_audit, ())

    def test_final_generation_failures_exclude_their_triplets(self):
        self.generator.outputs["PELIC:1:0:Claude"] = GenerationFailure(
            "output reached token limit", "2026-01-01", 0.0001, retryable=False,
        )
        dataset = build_dataset(self.corpora, self.generator, self.config)
        self.assertEqual(dataset.incomplete_triplet_ids, ("PELIC:1:0",))
        self.assertEqual(dataset.rejection_counts["generation_failed"], 1)
        self.assertNotIn("PELIC:1:0", {row["triplet_id"] for row in dataset.paragraphs})
        self.assertEqual(len(dataset.paragraphs), 15)
        [entry] = dataset.rejection_audit
        self.assertEqual((entry["writing_context_id"], entry["source"]), ("PELIC:1:0", "Claude"))
        self.assertEqual((entry["reason"], entry["cost_usd"]), ("generation_failed", 0.0001))
        self.assertFalse(entry["accepted"])

    def test_invalid_generator_returns_report_the_contract_violation(self):
        request_id = "PELIC:1:0:Claude"
        invalid_outputs = self.generator.outputs | {request_id: None}
        generator = Mock(spec=Generator)
        for invalid, message in ((False, "must return a mapping"), (True, request_id)):
            with self.subTest(message=message):
                generator.generate.side_effect = (
                    lambda requests: {request.request_id: invalid_outputs[request.request_id.rsplit(":", 1)[0]]
                                      for request in requests}
                ) if invalid else lambda requests: None
                with self.assertRaisesRegex(TypeError, message):
                    build_dataset(self.corpora, generator, self.config)

    def test_evaluate_reports_hand_computed_macro_f1(self):
        from paragraph_provenance.assessment import DecisionSettings
        from paragraph_provenance.evaluation import evaluate
        from paragraph_provenance.scoring import ParagraphScore

        dataset = build_dataset(self.corpora, self.generator, self.config)
        scorer = StubScorer({
            "We mended the wooden fence.": ParagraphScore(0.1, 0.5),
            "We mended the garden fence.": ParagraphScore(0.1, 0.5),
            "We mended the broken fence.": ParagraphScore(0.1, 0.5),
            "Our neighbor brought spare nails.": ParagraphScore(0.1, 0.5),
            "The damaged boards needed replacing.": ParagraphScore(0.9, 0.9),
            "A simple repair improved safety.": ParagraphScore(0.9, 0.9),
        })

        report = evaluate(scorer, dataset, ("test",), DecisionSettings())

        # F1 = 1 for Human, 2/3 for Claude, and 0 for ChatGPT.
        self.assertAlmostEqual(report.macro_f1["test"], 5 / 9)

    def test_tfidf_trainer_produces_a_scorer_for_assessment_and_evaluation(self):
        from paragraph_provenance.assessment import DecisionSettings, assess
        from paragraph_provenance.evaluation import evaluate
        from paragraph_provenance.tfidf import train_tfidf

        dataset = build_dataset(self.corpora, self.generator, self.config)
        scorer = train_tfidf(dataset)

        assessment = assess("We stained the fence.\n\nThe stain dried overnight.", scorer, DecisionSettings())
        report = evaluate(scorer, dataset, ("test",), DecisionSettings())

        self.assertEqual(len(assessment.blocks), 2)
        for block in assessment.blocks:
            self.assertIn(block.verdict, {"Human", "Claude", "ChatGPT"})
            self.assertIsNotNone(block.confidence)
            self.assertGreaterEqual(block.confidence, 0)
            self.assertLessEqual(block.confidence, 1)
        self.assertGreaterEqual(report.macro_f1["test"], 0)
        self.assertLessEqual(report.macro_f1["test"], 1)

    def test_blocks_and_normalization_are_shared_with_dataset(self):
        from paragraph_provenance.assessment import DecisionSettings, assess
        from paragraph_provenance.scoring import ParagraphScore

        corpus = tuple(read_pelic(Path(__file__).parent / "fixtures" / "pelic_segmentation.csv"))
        text = corpus[0].text
        expected = ['said "hello"-today.',
                    'Yesterday, Alice told me she moved here in 2020.',
                    '1999. That was the year we moved.']
        expected_ai = [
            'answered "yes"-today.',
            'My friend walked past our school on Monday.',
            'The weather stayed warm throughout the trip.',
        ]
        self.generator.outputs = {
            f'PELIC:1:{position}:{source}': GeneratedText(output, '2026-01-01')
            for position, output in ((1, '**answered \u201cyes\u201d\u2014today.**'),
                                     (6, expected_ai[1]), (7, expected_ai[2]))
            for source in ('Claude', 'ChatGPT')
        }
        dataset = build_dataset((corpus,), self.generator, self.config)
        result = assess(text, StubScorer({value: ParagraphScore(0.1, 0.5) for value in expected}), DecisionSettings())
        humans = [row for row in dataset.paragraphs if row['source'] == 'Human']
        self.assertEqual([block.block.kind for block in result.blocks],
                         ['heading', 'paragraph', 'bullet item', 'block quote', 'heading',
                          'reference entry', 'paragraph', 'paragraph'])
        self.assertEqual([block.block.not_assessed for block in result.blocks],
                         [row['not_assessed'] for row in humans])
        self.assertEqual([block.verdict for block in result.blocks if block.block.not_assessed], [None] * 5)
        for split in ('train', 'validation', 'test'):
            self.assertTrue(all(not row['not_assessed'] for row in dataset.paragraphs_for(split)))
        for position, human_text, ai_text in zip((1, 6, 7), expected, expected_ai):
            rows = [row for row in dataset.paragraphs if row['position'] == position]
            self.assertEqual(
                {row['source']: row['text'] for row in rows},
                {'Human': human_text, 'Claude': ai_text, 'ChatGPT': ai_text},
            )

    def test_preprocessing_version_invalidates_freeze(self):
        build_dataset(self.corpora, self.generator, self.config)
        with unittest.mock.patch('paragraph_provenance.dataset.PREPROCESSING_VERSION', -1):
            with self.assertRaisesRegex(ValueError, 'inputs changed'):
                build_dataset(self.corpora, self.generator, self.config)

    def test_blocks_without_normalized_words_are_not_assessed_or_generated(self):
        from dataclasses import replace

        from paragraph_provenance.assessment import DecisionSettings, assess
        from paragraph_provenance.scoring import ParagraphScore

        document = "Generic_Name\n!!!\nOur neighbor brought spare nails."
        human = replace(self.corpora[0][0], text=document)
        generator = ScriptedGenerator({
            f"PELIC:1:2:{source}": GeneratedText("They offered to lend a hammer.", "2026-01-01")
            for source in ("Claude", "ChatGPT")
        })
        dataset = build_dataset(((human,),), generator, self.config)
        ignored = [row for row in dataset.paragraphs if row["not_assessed"]]
        self.assertEqual([row["kind"] for row in ignored], ["empty-after-normalization"] * 2)
        self.assertEqual([row["triplet_id"] for row in ignored], [None, None])
        self.assertEqual(set(generator.requests), set(generator.outputs))
        self.assertEqual(len(dataset.paragraphs_for("train")), 3)

        scorer = StubScorer({"Our neighbor brought spare nails.": ParagraphScore(0.1, 0.5)})
        result = assess(document, scorer, DecisionSettings())
        self.assertEqual([item.block.kind for item in result.blocks[:2]], ["empty-after-normalization"] * 2)
        self.assertEqual([item.verdict for item in result.blocks], [None, None, "Human"])
        result = assess("Generic_Name", StubScorer({}), DecisionSettings())
        self.assertEqual(result.blocks[0].block.kind, "empty-after-normalization")
        self.assertIsNone(result.blocks[0].verdict)

    def test_typography_and_markers_at_assessment(self):
        from paragraph_provenance.assessment import DecisionSettings, assess
        from paragraph_provenance.scoring import ParagraphScore

        expected = 'A-B-C-D-E-F-G link.'
        text = 'A\u2010B\u2011C\u2013D\u2014E\u2212F-G [link](https://example.com/a_(b)).'
        result = assess(text, StubScorer({expected: ParagraphScore(0.1, 0.5)}), DecisionSettings())
        self.assertEqual(result.blocks[0].verdict, 'Human')

    def test_assessment_removes_corpus_markers_and_preserves_comparisons(self):
        from paragraph_provenance.assessment import DecisionSettings, assess
        from paragraph_provenance.scoring import ParagraphScore

        comparison = "For x<y and y>z, the result changes."
        document = f"{comparison}\nWe <*> kept <quote>this</quote> <blank> example."
        scorer = StubScorer({
            comparison: ParagraphScore(0.1, 0.5),
            "We kept this example.": ParagraphScore(0.1, 0.5),
        })

        result = assess(document, scorer, DecisionSettings())

        self.assertEqual([block.verdict for block in result.blocks], ["Human", "Human"])

    def test_reference_markdown_is_removed_at_build_and_assessment(self):
        from dataclasses import replace

        from paragraph_provenance.assessment import DecisionSettings, assess
        from paragraph_provenance.scoring import ParagraphScore

        document = "Read [this][paper].\n\n[paper]: http://example.com/paper"
        generated = GeneratedText(document, "2026-01-01")
        generator = ScriptedGenerator({
            f"PELIC:1:0:{source}": generated for source in ("Claude", "ChatGPT")
        })
        human = replace(self.corpora[0][0], text="Study carefully.")

        dataset = build_dataset(((human,),), generator, self.config)
        self.assertEqual(
            [row["text"] for row in dataset.paragraphs
             if row["triplet_id"] == "PELIC:1:0" and row["source"] != "Human"],
            ["Read this.", "Read this."],
        )

        scorer = StubScorer({"Read this.": ParagraphScore(0.1, 0.5)})
        result = assess(document, scorer, DecisionSettings())
        self.assertEqual([block.verdict for block in result.blocks], ["Human", None])
        self.assertTrue(result.blocks[1].block.not_assessed)
