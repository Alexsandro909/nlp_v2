import csv
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from paragraph_provenance.dataset import DatasetConfig, build_dataset
from paragraph_provenance.generation import GeneratedText
from tests.support import ScriptedGenerator


ESSAY = "We repaired the fence together and shared the cost of the materials."


def csv_file(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def zip_member(path, member, content):
    with ZipFile(path, "w") as archive:
        archive.writestr(member, content)


class CorpusReaderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def assert_build_accepts(self, reader, expected):
        outputs = {
            f"{corpus}:{essay}:0:{source}": GeneratedText(text, "2026-01-01")
            for corpus, essay in expected
            for source, text in (
                ("Claude", "A neighbor offered to help while we finished the repairs."),
                ("ChatGPT", "The hardware store had enough lumber for the entire project."),
            )
        }
        dataset = build_dataset(
            [reader], ScriptedGenerator(outputs), DatasetConfig(self.root / "dataset")
        )
        humans = {
            (row["metadata"]["corpus"], row["metadata"]["essay_id"]): row["metadata"]
            for row in dataset.paragraphs
            if row["source"] == "Human"
        }
        self.assertEqual(humans.keys(), expected)
        return humans

    def test_ellipse_reads_train_and_test_with_prompt_titles(self):
        from paragraph_provenance.ellipse import read_ellipse

        header = ["text_id_kaggle", "full_text", "task", "prompt", "set"]
        repo = self.root / "repo"
        csv_file(repo / "ELLIPSE_Final_github_train.csv", header, [
            ["E1", ESSAY, "Independent", "Community projects", "train"],
        ])
        zip_member(repo / "ELLIPSE_Final_github_test.zip", "ELLIPSE_Final_github_test.csv",
                   f"{','.join(header)}\nE2,{ESSAY},Independent,Community projects,test\n")
        documents = self.assert_build_accepts(
            read_ellipse(self.root), {("ELLIPSE", "E1"), ("ELLIPSE", "E2")}
        )
        for metadata in documents.values():
            self.assertEqual(metadata["prompt"], "Community projects")
            self.assertEqual(metadata["prompt_id"], "Community projects")
            self.assertEqual(metadata["role"], "train")
            self.assertIsNone(metadata["writer_id"])
            self.assertIsNone(metadata["l1"])
