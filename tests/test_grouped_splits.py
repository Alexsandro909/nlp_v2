import tempfile
import unittest
from pathlib import Path
from dataclasses import replace

from paragraph_provenance.assessment import DecisionSettings
from paragraph_provenance.corpus import DocumentMetadata, KnownHumanDocument, document_content_hash
from paragraph_provenance.dataset import DatasetConfig, build_dataset
from paragraph_provenance.evaluation import evaluate
from paragraph_provenance.generation import GeneratedText
from paragraph_provenance.scoring import ParagraphScore
from tests.support import ScriptedGenerator, StubScorer


def essay(corpus, essay_id, prompt, *, writer=None, text=None, version=None, role="train",
          discipline=None, ell_status=None, prompt_text=None):
    content = text or f"The students discussed how to improve the library near {essay_id}."
    return KnownHumanDocument(content, DocumentMetadata(
        corpus=corpus, essay_id=essay_id, writer_id=writer, writer_id_is_assumed=False,
        prompt_id=prompt, prompt=prompt_text, content_hash=document_content_hash(content),
        draft_version=version, role=role, discipline=discipline, ell_status=ell_status,
        genre=None, l1=None, country=None, collection_period="2010", native_control_group=None,
    ))


class FixtureGenerator:
    def estimate_cost(self, requests):
        return 0.0

    def generate(self, requests):
        return {
            request.request_id: GeneratedText(
                "Several volunteers worked together to organize books for their neighbors.",
                "2026-01-01",
            )
            for request in requests
        }


class GroupedSplitsTests(unittest.TestCase):
    def test_prompt_and_essay_quote_styles_cannot_cross_splits(self):
        documents = [
            essay("Main", "named", "one", prompt_text='Discuss "public schools".'),
            essay("Main", "linked", "one"),
            essay("Main", "copy", "two", text='The teacher said "read often" during the long lesson.'),
            essay("Extra", "prompt", "three", prompt_text="Discuss \u201cpublic schools\u201d."),
            essay("Extra", "essay", "four", text="The teacher said \u201cread often\u201d during the long lesson."),
        ]
        self.assertEqual(documents[2].metadata["content_hash"], documents[4].metadata["content_hash"])
        legacy_copy = documents[2]
        documents[2] = replace(legacy_copy, metadata=legacy_copy.metadata | {"content_hash": "legacy"})
        with tempfile.TemporaryDirectory() as root:
            dataset = build_dataset([documents], FixtureGenerator(),
                                    DatasetConfig(Path(root), held_out_corpus="Extra"))

        self.assertEqual(dataset.split_exclusions["Main"], {
            "linked": "bridging-prompt", "named": "bridging-prompt", "copy": "duplicate",
        })
        self.assertEqual({row["metadata"]["essay_id"] for row in dataset.paragraphs_for("unseen-corpus")},
                         {"prompt", "essay"})

    def test_generator_registers_final_request_ids_during_preparation(self):
        class RegisteringGenerator(FixtureGenerator):
            def prepare_requests(self, requests):
                self.registered = {request.request_id for request in requests}
                return requests

            def generate(self, requests):
                self.submitted = {request.request_id for request in requests}
                return super().generate(requests)

        generator = RegisteringGenerator()
        with tempfile.TemporaryDirectory() as root:
            dataset = build_dataset([[essay("Main", "1", "1")]], generator, DatasetConfig(Path(root)))

        self.assertEqual(generator.registered, generator.submitted)
        self.assertEqual(generator.registered, {entry["request_id"] for entry in dataset.generation_manifest})
        for request_id in generator.registered:
            self.assertRegex(request_id, r"^Main:1:0:(Claude|ChatGPT):[a-f0-9]{16}$")

    def test_raw_copies_stay_linked_when_line_breaks_change_assessed_prose(self):
        text = "Several students waited for the bus to arrive after school."
        first = essay("Main", "copy", "one", text=f"{text}\n# After School")
        second = essay("Extra", "held", "two", text=f"{text} # After School")
        self.assertNotEqual(first.metadata["content_hash"], second.metadata["content_hash"])

        with tempfile.TemporaryDirectory() as root:
            dataset = build_dataset([[first, second]], FixtureGenerator(),
                                    DatasetConfig(Path(root), held_out_corpus="Extra"))

        self.assertEqual(dataset.split_exclusions["Main"], {"copy": "bridging-duplicate"})

    def test_build_excludes_bridges_and_superseded_drafts(self):
        documents = [
            essay("PELIC", "first", "one", writer="reviser", version=1),
            essay("PELIC", "final", "one", writer="reviser", version=2),
            essay("PELIC", "retained", "one", writer="reviser"),
            essay("PELIC", "bridge", "two", writer="reviser"),
            essay("PELIC", "independent", "two"),
            essay("PELIC", "third", "three"),
            essay("ICNALE", "eval", "smoking", role="eval-only"),
            essay("PERSUADE", "unknown", "four", role="eval-only"),
        ]
        with tempfile.TemporaryDirectory() as root:
            dataset = build_dataset([documents], FixtureGenerator(), DatasetConfig(Path(root)))

        self.assertEqual(dataset.split_exclusions["PELIC"]["first"], "superseded-draft")
        self.assertEqual(dataset.split_exclusions["PELIC"]["bridge"], "bridging-writer")
        self.assertEqual(dataset.split_exclusions["PERSUADE"]["unknown"], "unknown-ell-status")
        self.assertEqual(
            {row["metadata"]["essay_id"] for row in dataset.paragraphs},
            {"final", "retained", "independent", "third", "eval"},
        )
        for split in ("train", "validation"):
            self.assertNotIn("ICNALE", {row["metadata"]["corpus"] for row in dataset.paragraphs_for(split)})
        self.assertEqual(
            {row["metadata"]["essay_id"] for row in dataset.paragraphs_for("eval-only")},
            {"eval"},
        )

    def test_build_freezes_named_holdouts_and_deduplicates_across_corpora(self):
        duplicate = "Several students planned a school trip to the museum in the spring."
        documents = [
            essay("ELLIPSE", "original", "one", text=duplicate),
            *(essay("ELLIPSE", str(index), str(index)) for index in range(12)),
            essay("ELLIPSE", "topic", "six", discipline="history"),
            essay("PERSUADE", "copy", "seven", text=duplicate, ell_status="Yes"),
            essay("Extra", "held", "eight"),
        ]
        with tempfile.TemporaryDirectory() as root:
            config = DatasetConfig(Path(root), held_out_corpus="Extra",
                                   held_out_discipline="history", held_out_model_triplets=33)
            dataset = build_dataset([documents], FixtureGenerator(), config)
            self.assertEqual(build_dataset([reversed(documents)], ScriptedGenerator({}), config), dataset)
            with self.assertRaisesRegex(ValueError, "Dataset inputs changed"):
                build_dataset([documents[:-1]], ScriptedGenerator({}), config)

        self.assertEqual(set(dataset.split_exclusions["PERSUADE"]), {"copy"})
        self.assertEqual(dataset.split_exclusion_counts["PERSUADE"], {"bridging-duplicate": 1})
        self.assertEqual(dataset.split_counts["Extra"], {"train": 0, "validation": 0, "test": 1})
        self.assertEqual(dataset.split_counts["PERSUADE"], {"train": 0, "validation": 0, "test": 0})
        self.assertEqual(dataset.split_proportions["Extra"], {
            "train": 0.0, "validation": 0.0, "test": 1.0,
        })
        expected = {"unseen-corpus": {"held"}, "unseen-discipline": {"topic"}}
        for name, essays in expected.items():
            self.assertEqual({r["metadata"]["essay_id"] for r in dataset.paragraphs_for(name)}, essays)
        unseen_models = dataset.paragraphs_for("unseen-model")
        self.assertEqual({row["source"] for row in unseen_models}, {"Human", "Claude", "ChatGPT"})
        self.assertTrue(set(dataset.test_slices["unseen-model"]).issubset(
            {row["paragraph_id"] for row in dataset.paragraphs_for("test")}
        ))
        model_contexts = {row["triplet_id"] for row in unseen_models}
        held_out_models = {entry["model"] for entry in dataset.generation_manifest
                           if entry["writing_context_id"] in model_contexts}
        self.assertEqual(held_out_models, {"scripted-claude-held-out", "scripted-chatgpt-held-out"})
        self.assertTrue(held_out_models.isdisjoint(
            entry["model"] for entry in dataset.generation_manifest
            if entry["writing_context_id"] not in model_contexts
        ))
        scorer = StubScorer({row["text"]: ParagraphScore(0.1, 0.5) for row in dataset.paragraphs})
        report = evaluate(scorer, dataset, (*expected, "unseen-model"), DecisionSettings())
        self.assertEqual(set(report.macro_f1), {*expected, "unseen-model"})

    def test_build_removes_essay_bridges_between_linked_prompt_groups(self):
        copy = "Local students proposed a new sports field for their school district."
        documents = [
            essay("PELIC", "original", "large", writer="shared", text=copy),
            essay("PELIC", "same-prompt-copy", "large", text=copy),
            essay("PELIC", "another", "large", writer="shared"),
            essay("PELIC", "writer-bridge", "small", writer="shared"),
            essay("PELIC", "other-writer", "small"),
            essay("PELIC", "hash-bridge", "third", text=copy),
            essay("PELIC", "unlinked", "third"),
        ]
        with tempfile.TemporaryDirectory() as root:
            dataset = build_dataset([documents], FixtureGenerator(), DatasetConfig(Path(root)))

        self.assertEqual(dataset.split_exclusions["PELIC"], {
            "writer-bridge": "bridging-writer", "hash-bridge": "bridging-duplicate",
        })
        retained = {}
        for row in dataset.paragraphs:
            essay_id = row["metadata"]["essay_id"]
            retained.setdefault(essay_id, set()).add(dataset.split_manifest[row["paragraph_id"]])
        self.assertEqual(retained, {
            "original": {"train"}, "same-prompt-copy": {"train"}, "another": {"train"},
            "other-writer": {"validation"}, "unlinked": {"test"},
        })

    def test_held_out_prompt_text_also_reserves_its_corpus_local_aliases(self):
        documents = [
            essay("Main", "named", "one", prompt_text="A shared topic"),
            essay("Main", "unnamed", "one"),
            essay("Main", "unrelated", "two"),
            essay("Extra", "held", "three", prompt_text=" a Shared  topic "),
        ]
        with tempfile.TemporaryDirectory() as root:
            config = DatasetConfig(Path(root), held_out_corpus="Extra")
            dataset = build_dataset([documents], FixtureGenerator(), config)

        self.assertEqual(dataset.split_exclusions["Main"], {
            "named": "bridging-prompt", "unnamed": "bridging-prompt",
        })
        self.assertEqual({row["metadata"]["essay_id"] for row in dataset.paragraphs_for("unseen-corpus")},
                         {"held"})

    def test_final_draft_wins_across_prompts_with_the_same_canonical_key(self):
        documents = [
            essay("PELIC", "draft", "one", writer="writer", version=1, prompt_text="An assignment"),
            essay("PELIC", "final", "two", writer="writer", version=2, prompt_text="an ASSIGNMENT"),
            essay("PELIC", "other", "three"),
        ]
        with tempfile.TemporaryDirectory() as root:
            dataset = build_dataset([documents], FixtureGenerator(), DatasetConfig(Path(root)))
        self.assertEqual(dataset.split_exclusions["PELIC"], {"draft": "superseded-draft"})
        self.assertIn("final", {row["metadata"]["essay_id"] for row in dataset.paragraphs})

    def test_pelic_fills_split_targets_in_semester_order(self):
        periods = ("2010_spring",) * 4 + ("2010_summer",) * 4 + ("2010_fall", "2011_spring")
        documents = []
        for index, period in enumerate(periods):
            document = essay("PELIC", str(index), str(index))
            documents.append(replace(document, metadata=document.metadata | {"collection_period": period}))
        with tempfile.TemporaryDirectory() as root:
            dataset = build_dataset([documents], FixtureGenerator(), DatasetConfig(Path(root)))
        self.assertEqual(dataset.split_counts["PELIC"], {"train": 7, "validation": 2, "test": 1})
        self.assertEqual({row["metadata"]["collection_period"] for row in dataset.paragraphs_for("test")},
                         {"2011_spring"})

    def test_explicit_holdout_must_have_assessed_rows_after_rejection(self):
        class RejectingGenerator(FixtureGenerator):
            def generate(self, requests):
                return {request.request_id: GeneratedText("Too short.", "2026-01-01")
                        for request in requests}

        with tempfile.TemporaryDirectory() as root:
            config = DatasetConfig(Path(root) / "freeze")
            docs = [essay("Extra", "held", "one", discipline="history")]
            for field, value, name in (
                ("held_out_corpus", "Extra", "unseen-corpus"),
                ("held_out_discipline", "history", "unseen-discipline"),
            ):
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, f"Requested {name} holdout"):
                        build_dataset([docs], RejectingGenerator(), replace(config, **{field: value}))
                    self.assertFalse((config.output_dir / "dataset.json").exists())
            with self.assertRaisesRegex(ValueError, "Requested unseen-model holdout"):
                build_dataset([docs], FixtureGenerator(), replace(config, held_out_model_triplets=1))
            dataset = build_dataset([docs], FixtureGenerator(), config)
            self.assertEqual(dataset.test_slices, {})
