import tempfile
import unittest
from pathlib import Path

from paragraph_provenance.corpus import DocumentMetadata, KnownHumanDocument, document_content_hash
from paragraph_provenance.dataset import DatasetConfig, build_dataset
from paragraph_provenance.generation import GeneratedText


def essay(corpus, essay_id, prompt, *, writer=None, text=None, version=None, role="train",
          discipline=None, ell_status=None):
    content = text or f"The students discussed how to improve the library near {essay_id}."
    return KnownHumanDocument(content, DocumentMetadata(
        corpus=corpus, essay_id=essay_id, writer_id=writer, writer_id_is_assumed=False,
        prompt_id=prompt, prompt=None, content_hash=document_content_hash(content),
        draft_version=version, role=role, discipline=discipline, ell_status=ell_status,
        genre=None, l1=None, country=None, collection_period="2010", native_control_group=None,
    ))


class Generator:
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
            dataset = build_dataset([documents], Generator(), DatasetConfig(Path(root)))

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
