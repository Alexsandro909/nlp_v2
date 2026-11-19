import tempfile
import unittest
from pathlib import Path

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
    def test_build_excludes_bridges_and_superseded_drafts(self):
        documents = [
            essay("PELIC", "first", "one", writer="reviser", version=1),
            essay("PELIC", "final", "one", writer="reviser", version=2),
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
            {"final", "independent", "third", "eval"},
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
            config = DatasetConfig(Path(root), held_out_corpus="Extra", held_out_discipline="history")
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
        model_ids = {row["paragraph_id"] for row in unseen_models}
        held_out_models = {entry["model"] for entry in dataset.generation_manifest
                           if entry["request_id"] in model_ids}
        self.assertEqual(held_out_models, {"scripted-claude-held-out", "scripted-chatgpt-held-out"})
        self.assertTrue(held_out_models.isdisjoint(
            entry["model"] for entry in dataset.generation_manifest if entry["request_id"] not in model_ids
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
