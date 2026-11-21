import csv
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from paragraph_provenance.dataset import DatasetConfig, build_dataset
from paragraph_provenance.generation import GeneratedText
from tests.support import ScriptedGenerator


ESSAY = "We repaired the fence together and shared the cost of the materials."
FIXTURES = Path(__file__).parent / "fixtures"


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
        shutil.copyfile(FIXTURES / "ELLIPSE_Final_github_test.zip", repo / "ELLIPSE_Final_github_test.zip")
        documents = self.assert_build_accepts(
            read_ellipse(self.root), {("ELLIPSE", "E1"), ("ELLIPSE", "E2")}
        )
        for metadata in documents.values():
            self.assertEqual(metadata["prompt"], "Community projects")
            self.assertEqual(metadata["prompt_id"], "Community projects")
            self.assertEqual(metadata["role"], "train")
            self.assertIsNone(metadata["writer_id"])
            self.assertIsNone(metadata["l1"])

    def test_persuade_collapses_discourse_rows_and_preserves_ell_status(self):
        from paragraph_provenance.persuade import read_persuade

        header = ["essay_id", "essay_id_comp", "full_text", "discourse_id", "task", "prompt_name",
                  "assignment", "ell_status", "date"]
        csv_file(self.root / "persuade_corpus_2.0_train.csv", header, [
            ["raw1", "P1", ESSAY, "D1", "Independent", "Community", "Should we volunteer?", "No", ""],
            ["raw2", "P2", ESSAY, "D2", "Independent", "Community", "Should we volunteer?", "Yes", ""],
            ["raw1", "P1", ESSAY, "D3", "Independent", "Community", "Should we volunteer?", "No", "2019-04-12"],
        ])
        archive = "persuade_corpus_2.0_test.zip"
        shutil.copyfile(FIXTURES / archive, self.root / archive)
        records = tuple(read_persuade(self.root))
        documents = {(record.metadata["corpus"], record.metadata["essay_id"]): record.metadata
                     for record in records}
        self.assert_build_accepts(records, {("PERSUADE", "P1"), ("PERSUADE", "P2")})
        for essay, status, role in (
            ("P1", "No", "native-control"), ("P2", "Yes", "train"), ("P3", None, "eval-only")
        ):
            metadata = documents["PERSUADE", essay]
            self.assertEqual(metadata["ell_status"], status)
            self.assertEqual(metadata["role"], role)
            self.assertEqual(metadata["writer_id"], essay)
            self.assertTrue(metadata["writer_id_is_assumed"])
            self.assertEqual(metadata["prompt_id"], "Community")
            self.assertEqual(metadata["prompt"], "Should we volunteer?")
        self.assertEqual(documents["PERSUADE", "P1"]["collection_period"], "2019-04-12")
        self.assertEqual(documents["PERSUADE", "P3"]["collection_period"], "2020-05-01")

    def test_persuade_rejects_a_post_cutoff_date_on_a_later_discourse_row(self):
        from paragraph_provenance.persuade import read_persuade

        csv_file(self.root / "persuade_corpus_2.0_train.csv",
                 ["essay_id_comp", "full_text", "prompt_name", "assignment", "ell_status", "date"],
                 [["P1", ESSAY, "Community", "Write an essay.", "Yes", "2022-10-31"],
                  ["P1", ESSAY, "Community", "Write an essay.", "Yes", "2022-11-01"]])
        with self.assertRaisesRegex(ValueError, "PERSUADE essay P1.*2022-11-01"):
            next(read_persuade(self.root))

    def test_readers_keep_cross_corpus_duplicates_with_the_same_content_hash(self):
        from paragraph_provenance.ellipse import read_ellipse
        from paragraph_provenance.persuade import read_persuade

        csv_file(self.root / "repo" / "ELLIPSE_Final_github_train.csv",
                 ["text_id_kaggle", "full_text", "prompt"],
                 [["E1", "  Caf\u00e9\r\n\r\nwriting sample. ", "Community"]])
        csv_file(self.root / "persuade_corpus_2.0_train.csv",
                 ["essay_id_comp", "full_text", "prompt_name", "assignment", "ell_status"],
                 [["P1", "Cafe\u0301 writing\tsample.", "Community", "Write an essay.", "Yes"],
                  ["P2", "A different essay.", "Community", "Write an essay.", "Yes"]])
        archive = "persuade_corpus_2.0_test.zip"
        shutil.copyfile(FIXTURES / archive, self.root / archive)
        ellipse_reader = read_ellipse(self.root)
        self.addCleanup(ellipse_reader.close)
        ellipse = next(ellipse_reader)
        persuade = read_persuade(self.root)
        self.addCleanup(persuade.close)
        duplicate = next(persuade)
        distinct = next(persuade)
        self.assertNotEqual(ellipse.metadata["essay_id"], duplicate.metadata["essay_id"])
        self.assertEqual(ellipse.metadata["content_hash"], duplicate.metadata["content_hash"])
        self.assertNotEqual(ellipse.metadata["content_hash"], distinct.metadata["content_hash"])

    def test_ellipse_honors_row_dates_and_refuses_the_cutoff_date(self):
        from paragraph_provenance.ellipse import read_ellipse

        csv_file(self.root / "repo" / "ELLIPSE_Final_github_train.csv",
                 ["text_id_kaggle", "full_text", "prompt", "collection_date"],
                 [["E1", ESSAY, "Community", "2022-10-31"],
                  ["E2", ESSAY, "Community", "2022-11-01"]])
        reader = read_ellipse(self.root)
        self.addCleanup(reader.close)
        self.assertEqual(next(reader).metadata["collection_period"], "2022-10-31")
        with self.assertRaisesRegex(ValueError, "ELLIPSE essay E2.*2022-11-01"):
            next(reader)

    def test_icnale_reads_only_original_essays_and_groups_writers_across_prompts(self):
        from paragraph_provenance.icnale import read_icnale

        with ZipFile(self.root / "ICNALE_WE_2.6.zip", "w") as archive:
            for stem in ("WE_JPN_PTJ0_001_B1_1", "WE_JPN_SMK0_001_B1_1", "WE_ENS_PTJ0_001_XX_2"):
                archive.writestr(f"ICNALE_WE_2.6/WE_0_Unclassified_Unmerged/{stem}.txt", ESSAY)
            archive.writestr("ICNALE_WE_2.6/WE_1_Classified_Unmerged/WE_JPN_PTJ0_001_B1_1.txt", ESSAY)
            archive.writestr("ICNALE_WE_Plus/WE_0_Unclassified_Unmerged/WE_JPN_PTJ0_002_B1_1.txt", ESSAY)
        with patch.dict("os.environ", {"ICNALE_ZIP_PASSWORD": "fixture"}):
            documents = self.assert_build_accepts(read_icnale(self.root), {
                ("ICNALE", "WE_JPN_PTJ0_001_B1_1"), ("ICNALE", "WE_JPN_SMK0_001_B1_1"),
                ("ICNALE", "WE_ENS_PTJ0_001_XX_2"),
            })
        ptj = documents["ICNALE", "WE_JPN_PTJ0_001_B1_1"]
        smk = documents["ICNALE", "WE_JPN_SMK0_001_B1_1"]
        native = documents["ICNALE", "WE_ENS_PTJ0_001_XX_2"]
        self.assertEqual(ptj["writer_id"], smk["writer_id"])
        self.assertNotEqual(ptj["writer_id"], native["writer_id"])
        self.assertEqual(ptj["country"], "JPN")
        self.assertEqual(smk["prompt_id"], "SMK")
        self.assertIsNone(native["country"])
        self.assertEqual(native["l1"], "English")
        self.assertEqual(native["native_control_group"], "XX_2")
        self.assertTrue(all(doc["role"] == "eval-only" for doc in documents.values()))
        # Native writers have no CEFR band, so they get no level (ticket 25).
        self.assertEqual((ptj["proficiency"], native["proficiency"]), ("intermediate", None))

    def test_corpus_scores_band_into_the_shared_proficiency_scale(self):
        from paragraph_provenance.corpus import score_proficiency
        from paragraph_provenance.pelic import _LEVELS

        ellipse = {score: score_proficiency(score, basic_max=2.0, advanced_min=4.0)
                   for score in ("1.5", "2", "2.5", "3.5", "4", "5")}
        self.assertEqual(ellipse, {"1.5": "basic", "2": "basic", "2.5": "intermediate",
                                   "3.5": "intermediate", "4": "advanced", "5": "advanced"})
        persuade = [score_proficiency(str(score), basic_max=2, advanced_min=5) for score in range(1, 7)]
        self.assertEqual(persuade, ["basic", "basic", "intermediate", "intermediate", "advanced", "advanced"])
        for missing in (None, "", " ", "n/a"):
            self.assertIsNone(score_proficiency(missing, basic_max=2, advanced_min=5))
        self.assertEqual([_LEVELS[level] for level in "2345"],
                         ["basic", "intermediate", "intermediate", "advanced"])

    def test_icnale_refuses_archive_without_dated_written_essays(self):
        from paragraph_provenance.icnale import read_icnale

        zip_member(
            self.root / "ICNALE_WE_2.6.zip",
            "ICNALE_WE_Plus/WE_0_Unclassified_Unmerged/WE_JPN_PTJ0_001_B1_1.txt",
            ESSAY,
        )
        with self.assertRaisesRegex(ValueError, "pre-November-2022"):
            list(read_icnale(self.root))

    def test_icnale_decrypts_the_archive_with_the_runtime_password(self):
        from paragraph_provenance.icnale import read_icnale

        fixture = FIXTURES / "ICNALE_WE_2.6.zip"
        shutil.copyfile(fixture, self.root / fixture.name)
        with patch.dict("os.environ", {"ICNALE_ZIP_PASSWORD": "wrong"}):
            with self.assertRaisesRegex(ValueError, "ICNALE_ZIP_PASSWORD could not decrypt"):
                list(read_icnale(self.root))
        with patch.dict("os.environ", {"ICNALE_ZIP_PASSWORD": "fixture"}):
            documents = list(read_icnale(self.root))
        self.assertEqual([doc.text for doc in documents], [ESSAY])

    def test_icnale_requires_a_password_for_the_encrypted_archive(self):
        from paragraph_provenance.icnale import read_icnale

        fixture = FIXTURES / "ICNALE_WE_2.6.zip"
        shutil.copyfile(fixture, self.root / fixture.name)
        with patch.dict("os.environ", {"ICNALE_ZIP_PASSWORD": ""}):
            with self.assertRaisesRegex(ValueError, "Set ICNALE_ZIP_PASSWORD"):
                list(read_icnale(self.root))

    def test_pelic_preserves_drafts_with_missing_prompt_stems(self):
        from paragraph_provenance.pelic import read_pelic

        repo = self.root / "repo"
        csv_file(repo / "PELIC_compiled.csv",
                 ["answer_id", "anon_id", "L1", "semester", "question_id", "version", "text"], [
                     ["A1", "S1", "Arabic", "2011_fall", "Q1", 1, ESSAY],
                     ["A2", "S1", "Arabic", "2011_fall", "Q1", 3, ESSAY],
                 ])
        csv_file(repo / "corpus_files" / "question.csv", ["question_id", "stem"], [])
        records = tuple(read_pelic(root=self.root))
        documents = {(record.metadata["corpus"], record.metadata["essay_id"]): record.metadata
                     for record in records}
        self.assert_build_accepts(records, {("PELIC", "A2")})
        for essay, version in (("A1", 1), ("A2", 3)):
            metadata = documents["PELIC", essay]
            self.assertEqual(metadata["writer_id"], "S1")
            self.assertEqual(metadata["prompt_id"], "Q1")
            self.assertIsNone(metadata["prompt"])
            self.assertEqual(metadata["draft_version"], version)

    def test_pelic_refuses_unknown_or_unverified_semesters(self):
        from paragraph_provenance.pelic import read_pelic

        path = self.root / "PELIC_compiled.csv"
        for semester in ("", "unknown", "2022_fall", "2023_spring"):
            with self.subTest(semester=semester):
                csv_file(path, ["answer_id", "semester", "text"], [["A1", semester, ESSAY]])
                with self.assertRaisesRegex(ValueError, "pre-November-2022"):
                    list(read_pelic(path))
