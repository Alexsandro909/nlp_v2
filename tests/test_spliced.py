import unittest

from paragraph_provenance.assessment import DecisionSettings
from paragraph_provenance.dataset import FrozenDataset
from paragraph_provenance.evaluation import evaluate_spliced
from paragraph_provenance.scoring import ParagraphScore
from paragraph_provenance.spliced import build_spliced_documents, eligible_essays
from tests.support import StubScorer


def metadata(essay: str) -> dict:
    return {"corpus": "PERSUADE", "essay_id": essay, "writer_id": f"w-{essay}", "prompt": None}


def essay_rows(essay: str, split: str, paragraphs: int, *, heading: bool = True, missing_ai: bool = False):
    rows, manifest = [], {}
    position = 0
    if heading:
        rows.append({"paragraph_id": f"PERSUADE:{essay}:0:Human", "text": "Title", "source": "Human",
                     "not_assessed": True, "metadata": metadata(essay), "position": 0, "triplet_id": None})
        manifest[rows[-1]["paragraph_id"]] = split
        position = 1
    for index in range(paragraphs):
        triplet = f"PERSUADE:{essay}:{position}"
        for source in ("Human", "Claude", "ChatGPT"):
            if missing_ai and source == "ChatGPT" and index == 0:
                continue
            rows.append({"paragraph_id": f"{triplet}:{source}", "text": f"{essay} {source} {index}",
                         "source": source, "not_assessed": False, "metadata": metadata(essay),
                         "position": position, "triplet_id": triplet})
            manifest[rows[-1]["paragraph_id"]] = split
        position += 1
    return rows, manifest


def dataset(*essays, incomplete=()) -> FrozenDataset:
    rows, manifest = [], {}
    for essay_rows_, essay_manifest in essays:
        rows += essay_rows_
        manifest |= essay_manifest
    return FrozenDataset("hash", tuple(rows), (), (), manifest, {}, {}, len(incomplete), tuple(incomplete))


class SplicedBuilderTests(unittest.TestCase):
    def setUp(self):
        # An Incomplete triplet drops its Human row too, so essay "gap" is missing position 2.
        gap_rows, gap_manifest = essay_rows("gap", "test", 3)
        gap_rows = [r for r in gap_rows if r["position"] != 2]
        self.dataset = dataset(
            essay_rows("a", "test", 3), essay_rows("train", "train", 2), (gap_rows, gap_manifest),
            essay_rows("partial", "test", 2, missing_ai=True),
            incomplete=("PERSUADE:gap:2",),
        )

    def test_only_held_out_essays_with_every_triplet_complete_are_used(self):
        self.assertEqual(set(eligible_essays(self.dataset)), {("PERSUADE", "a")})
        with self.assertRaises(ValueError):
            eligible_essays(self.dataset, "train")

    def test_one_document_per_k_and_source_with_a_run_from_one_source_and_block_truth(self):
        documents = build_spliced_documents(self.dataset, seed=3)
        self.assertEqual(len(documents), 1 + 2 * 3)
        self.assertEqual([(d.source, d.k) for d in documents][:4],
                         [(None, 0), ("Claude", 1), ("Claude", 2), ("Claude", 3)])
        for document in documents:
            truths = [block.truth for block in document.paragraphs]
            self.assertEqual(document.blocks[0].truth, None)
            self.assertEqual(document.blocks[0].text, "Title")
            self.assertEqual(set(truths) - {"Human"}, {document.source} if document.k else set())
            replaced = [i for i, truth in enumerate(truths) if truth != "Human"]
            self.assertEqual(len(replaced), document.k)
            self.assertEqual(replaced, list(range(replaced[0], replaced[0] + document.k)) if replaced else [])
            for index, block in enumerate(document.paragraphs):
                self.assertEqual(block.text, f"a {block.truth} {index}")

    def test_allowing_gaps_keeps_an_essay_without_its_incomplete_paragraph(self):
        essays = eligible_essays(self.dataset, allow_gaps=True)
        self.assertEqual(set(essays), {("PERSUADE", "a"), ("PERSUADE", "gap")})
        documents = [d for d in build_spliced_documents(self.dataset, allow_gaps=True) if d.essay[1] == "gap"]
        self.assertEqual({d.n for d in documents}, {2})
        self.assertEqual(len(documents), 1 + 2 * 2)

    def test_the_build_is_seeded(self):
        self.assertEqual(build_spliced_documents(self.dataset, seed=1), build_spliced_documents(self.dataset, seed=1))


class SplicedEvaluationTests(unittest.TestCase):
    def test_results_by_k_with_document_false_accusation_and_stage_two_family(self):
        data = dataset(essay_rows("a", "test", 3, heading=False))
        scores = {f"a Human {i}": ParagraphScore(0.1, 0.5) for i in range(3)}
        scores |= {f"a Claude {i}": ParagraphScore(0.99, 0.9) for i in range(3)}
        scores["a Claude 1"] = ParagraphScore(0.99, 0.3)  # Leans ChatGPT on its own.
        scores |= {f"a ChatGPT {i}": ParagraphScore(0.99, 0.1) for i in range(3)}
        results = evaluate_spliced(StubScorer(scores), build_spliced_documents(data),
                                   DecisionSettings(ai_threshold=0.9, human_threshold=0.5))
        self.assertEqual(list(results), ["k=0", "k=1", "k=2", "k=3", "none", "some", "all"])
        clean = results["k=0"]
        self.assertEqual((clean.documents, clean.documents_flagged, clean.ai_recall), (1, 0, None))
        self.assertLess(clean.documents_flagged_upper_95, 1)
        full = results["all"]
        self.assertEqual((full.documents, full.documents_flagged, full.ai_recall), (2, 2, 1.0))
        self.assertEqual(full.document_family_correct, 1.0)
        # Pooling corrects the Claude Paragraph that leaned ChatGPT on its own.
        self.assertEqual(full.paragraph_family_correct, 1.0)
        self.assertAlmostEqual(full.own_family_correct, 5 / 6)
        self.assertEqual(full.paragraph_false_accusations, 0)
