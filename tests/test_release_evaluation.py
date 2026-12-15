import json
import pickle
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from paragraph_provenance.assessment import DECISION_FILE, DISCLAIMER, DecisionSettings
from paragraph_provenance.confounds import train_confounds
from paragraph_provenance.dataset import FrozenDataset, ParagraphRow
from paragraph_provenance.evaluation import (
    ReleaseCriterionConfig,
    check_icnale_isolation,
    evaluate,
)
from paragraph_provenance.release_report import (
    SupplementaryArtifacts,
    build_release_report,
    load_supplementary_artifacts,
    render_release_report,
)
from paragraph_provenance.scoring import ParagraphScore
from paragraph_provenance.smoothing import SmoothingSettings
from paragraph_provenance.spliced import SplicedBlock, SplicedDocument
from paragraph_provenance.splits import EvalSlice, Split
from paragraph_provenance.tfidf import train_tfidf
from tests.support import StubScorer


def _make_row(
    paragraph_id: str,
    text: str,
    *,
    source: str = "Human",
    corpus: str = "ICNALE",
    writer_id: str = "w0",
    essay_id: str | None = None,
    role: str = "eval-only",
    country: str | None = "JPN",
    native_control_group: str | None = None,
    ell_status: str | None = None,
    discipline: str | None = None,
    position: int = 0,
    triplet_id: str | None = None,
    not_assessed: bool = False,
) -> ParagraphRow:
    return {
        "paragraph_id": paragraph_id,
        "text": text,
        "source": source,  # type: ignore[typeddict-item]
        "not_assessed": not_assessed,
        "position": position,
        "triplet_id": triplet_id,
        "metadata": {
            "corpus": corpus,
            "writer_id": writer_id,
            "writer_id_is_assumed": False,
            "essay_id": essay_id or paragraph_id,
            "content_hash": paragraph_id,
            "prompt_id": "PTJ",
            "prompt": "Part-time jobs for college students.",
            "discipline": discipline,
            "genre": "argumentative",
            "l1": "English" if native_control_group else None,
            "country": None if native_control_group else country,
            "collection_period": "2011",
            "role": role,
            "draft_version": None,
            "native_control_group": native_control_group,
            "ell_status": ell_status,
            "proficiency": None if native_control_group else "intermediate",
        },
    }


def _icnale_dataset(
    writer_count: int,
    *,
    train_icnale: int = 0,
    validation_icnale: int = 0,
    include_persuade_native: bool = False,
    paragraphs_per_writer: int = 1,
) -> FrozenDataset:
    rows: list[ParagraphRow] = []
    manifest: dict[str, Split] = {}
    eval_only_ids: list[str] = []

    countries = ("JPN", "CHN", "KOR", "THA", "ENS")
    for w in range(writer_count):
        group = countries[w % len(countries)]
        is_native = group == "ENS"
        for p in range(paragraphs_per_writer):
            pid = f"icnale:{w}:{p}:Human"
            row = _make_row(
                pid,
                f"ICNALE sentinel prose from writer {w} paragraph {p} with enough words to assess.",
                corpus="ICNALE",
                writer_id=f"{group}_{w:04d}",
                essay_id=f"WE_{group}_{w:04d}",
                role="eval-only",
                country=None if is_native else group,
                native_control_group="XX_1" if is_native else None,
                position=p,
            )
            rows.append(row)
            manifest[pid] = "test"
            eval_only_ids.append(pid)

    for i in range(train_icnale):
        pid = f"icnale:leak-train:{i}:Human"
        rows.append(_make_row(pid, f"Leaked train ICNALE prose {i}.", writer_id=f"LEAK_T_{i}"))
        manifest[pid] = "train"

    for i in range(validation_icnale):
        pid = f"icnale:leak-val:{i}:Human"
        rows.append(_make_row(pid, f"Leaked val ICNALE prose {i}.", writer_id=f"LEAK_V_{i}"))
        manifest[pid] = "validation"

    if include_persuade_native:
        for i in range(5):
            pid = f"persuade:nat:{i}:Human"
            rows.append(_make_row(
                pid,
                f"PERSUADE native control prose {i} discussing student community projects.",
                corpus="PERSUADE",
                writer_id=f"P_NAT_{i}",
                essay_id=f"P_NAT_{i}",
                role="native-control",
                country=None,
                native_control_group="non-ELL",
                ell_status="No",
            ))
            manifest[pid] = "test"

    slices: dict[EvalSlice, tuple[str, ...]] = {}
    if eval_only_ids:
        slices["eval-only"] = tuple(eval_only_ids)

    return FrozenDataset(
        input_hash="icnale-fixture-hash",
        paragraphs=tuple(rows),
        generation_manifest=(),
        rejection_audit=(),
        split_manifest=manifest,
        config={},
        rejection_counts={},
        incomplete_triplet_count=0,
        incomplete_triplet_ids=(),
        test_slices=slices,
    )


class ReleaseCriterionTests(unittest.TestCase):
    def test_release_criterion_passes_at_300_writers_with_zero_false_accusations(self):
        dataset = _icnale_dataset(300, include_persuade_native=True, paragraphs_per_writer=2)
        all_rows = dataset.paragraphs_for("test")
        scorer = StubScorer({row["text"]: ParagraphScore(0.05, 0.5) for row in all_rows})

        # Automatically runs release criterion when "eval-only" is in eval_sets.
        report = evaluate(scorer, dataset, ("test", "eval-only"), DecisionSettings())
        rc = report.release_criterion
        self.assertIsNotNone(rc)
        assert rc is not None

        self.assertTrue(rc.passed)
        self.assertEqual(rc.evaluation_set, "eval-only")
        self.assertEqual(rc.reasons, ())
        self.assertTrue(rc.icnale_isolation.isolated)
        self.assertEqual(rc.icnale_isolation.train_paragraphs, 0)
        self.assertEqual(rc.icnale_isolation.validation_paragraphs, 0)
        self.assertEqual(rc.icnale_isolation.eval_only_paragraphs, 600)

        assert rc.icnale_overall is not None
        self.assertEqual(rc.icnale_overall.writer_trials, 300)
        self.assertEqual(rc.icnale_overall.paragraph_trials, 600)
        self.assertEqual(rc.icnale_overall.writer_accused, 0)
        self.assertLessEqual(rc.icnale_overall.writer_upper_95, 0.01)
        self.assertAlmostEqual(rc.icnale_overall.writer_upper_95, 1 - 0.05 ** (1 / 300), places=9)

        # Country breakdown includes every ICNALE country + ENS, and native controls include both ENS & PERSUADE.
        self.assertEqual(set(rc.icnale_by_country), {"JPN", "CHN", "KOR", "THA", "ENS"})
        self.assertEqual(rc.icnale_by_country["JPN"].writer_trials, 60)
        self.assertIn("ENS", rc.native_controls)
        self.assertIn("XX_1", rc.native_controls)
        self.assertIn("non-ELL", rc.native_controls)
        self.assertEqual(rc.native_controls["non-ELL"].writer_trials, 5)
        self.assertIsNotNone(rc.icnale_l2)
        assert rc.icnale_l2 is not None
        self.assertEqual(rc.icnale_l2.writer_trials, 240)

        # Strict JSON serialization succeeds with no NaN/Inf.
        serialized = json.dumps(asdict(report), allow_nan=False)
        self.assertIn('"release_criterion"', serialized)

    def test_release_criterion_flips_at_300_writer_and_1_percent_upper_bound_boundaries(self):
        # 299 writers, 0 errors: upper_95 is 0.00997 <= 0.01, but < 300 writers -> FAIL.
        ds_299 = _icnale_dataset(299)
        rows_299 = ds_299.paragraphs_for("eval-only")
        scorer_299 = StubScorer({r["text"]: ParagraphScore(0.05, 0.5) for r in rows_299})
        r_299 = evaluate(scorer_299, ds_299, ("eval-only",), DecisionSettings())
        assert r_299.release_criterion is not None
        self.assertFalse(r_299.release_criterion.passed)
        self.assertTrue(any("300" in reason for reason in r_299.release_criterion.reasons))

        # 300 writers, 1 accused: upper_95 is ~0.0157 > 0.01 -> FAIL.
        ds_300 = _icnale_dataset(300)
        rows_300 = ds_300.paragraphs_for("eval-only")
        scores_300 = {r["text"]: ParagraphScore(0.05, 0.5) for r in rows_300}
        scores_300[rows_300[0]["text"]] = ParagraphScore(0.95, 0.8)
        r_300_err = evaluate(StubScorer(scores_300), ds_300, ("eval-only",), DecisionSettings())
        assert r_300_err.release_criterion is not None
        self.assertFalse(r_300_err.release_criterion.passed)
        self.assertGreater(r_300_err.release_criterion.icnale_overall.writer_upper_95, 0.01)  # type: ignore[union-attr]
        self.assertTrue(any("upper bound" in reason.lower() for reason in r_300_err.release_criterion.reasons))

        # 472 writers, 1 accused: upper_95 = 0.010007 > 0.01 -> FAIL.
        ds_472 = _icnale_dataset(472)
        rows_472 = ds_472.paragraphs_for("eval-only")
        scores_472 = {r["text"]: ParagraphScore(0.05, 0.5) for r in rows_472}
        scores_472[rows_472[0]["text"]] = ParagraphScore(0.95, 0.8)
        r_472 = evaluate(StubScorer(scores_472), ds_472, ("eval-only",), DecisionSettings())
        assert r_472.release_criterion is not None
        self.assertFalse(r_472.release_criterion.passed)
        self.assertGreater(r_472.release_criterion.icnale_overall.writer_upper_95, 0.01)  # type: ignore[union-attr]

        # 473 writers, 1 accused: upper_95 = 0.009986 <= 0.01 -> PASS.
        ds_473 = _icnale_dataset(473)
        rows_473 = ds_473.paragraphs_for("eval-only")
        scores_473 = {r["text"]: ParagraphScore(0.05, 0.5) for r in rows_473}
        scores_473[rows_473[0]["text"]] = ParagraphScore(0.95, 0.8)
        r_473 = evaluate(StubScorer(scores_473), ds_473, ("eval-only",), DecisionSettings())
        assert r_473.release_criterion is not None
        self.assertTrue(r_473.release_criterion.passed)
        self.assertLessEqual(r_473.release_criterion.icnale_overall.writer_upper_95, 0.01)  # type: ignore[union-attr]

    def test_release_criterion_fails_if_any_icnale_paragraph_appears_in_train_or_validation(self):
        for train_leak, val_leak in ((1, 0), (0, 2)):
            with self.subTest(train_leak=train_leak, val_leak=val_leak):
                dataset = _icnale_dataset(300, train_icnale=train_leak, validation_icnale=val_leak)
                iso = check_icnale_isolation(dataset)
                self.assertFalse(iso.isolated)
                self.assertEqual(iso.train_paragraphs, train_leak)
                self.assertEqual(iso.validation_paragraphs, val_leak)

                rows = dataset.paragraphs_for("eval-only")
                scorer = StubScorer({r["text"]: ParagraphScore(0.05, 0.5) for r in rows})
                report = evaluate(scorer, dataset, ("eval-only",), DecisionSettings())
                assert report.release_criterion is not None
                self.assertFalse(report.release_criterion.passed)
                self.assertFalse(report.release_criterion.icnale_isolation.isolated)
                self.assertTrue(any("isolation" in reason.lower() for reason in report.release_criterion.reasons))

    def test_release_check_flag_works_on_test_split_and_stays_none_by_default_without_eval_only(self):
        dataset = _icnale_dataset(300)
        rows = dataset.paragraphs_for("test")
        scorer = StubScorer({r["text"]: ParagraphScore(0.05, 0.5) for r in rows})

        # Backward compatibility: without "eval-only" and without release_check, stays None.
        plain = evaluate(scorer, dataset, ("test",), DecisionSettings())
        self.assertIsNone(plain.release_criterion)

        # Explicit release_check=True evaluates on "test".
        checked = evaluate(scorer, dataset, ("test",), DecisionSettings(), release_check=True)
        assert checked.release_criterion is not None
        self.assertTrue(checked.release_criterion.passed)
        self.assertEqual(checked.release_criterion.evaluation_set, "test")

        # Explicit ReleaseCriterionConfig can override thresholds.
        custom = evaluate(
            scorer, dataset, ("test",), DecisionSettings(),
            release_check=ReleaseCriterionConfig(min_writers=400, max_upper_95=0.01),
        )
        assert custom.release_criterion is not None
        self.assertFalse(custom.release_criterion.passed)


class ReleaseReportTests(unittest.TestCase):
    def _multi_slice_dataset(self) -> tuple[FrozenDataset, list[str]]:
        sentinels: list[str] = []
        rows: list[ParagraphRow] = []
        manifest: dict[str, Split] = {}
        slices: dict[EvalSlice, list[str]] = {
            "eval-only": [],
            "unseen-corpus": [],
            "unseen-discipline": [],
            "unseen-model": [],
        }

        countries = ("JPN", "KOR", "CHN", "ENS")
        for w in range(300):
            group = countries[w % len(countries)]
            is_native = group == "ENS"
            for source in ("Human", "Claude", "ChatGPT"):
                sentinel = f"SENTINEL_CORPUS_TEXT_{w}_{source}_UNIQUE"
                sentinels.append(sentinel)
                pid = f"icnale:{w}:{source}"
                rows.append(_make_row(
                    pid,
                    f"{sentinel} discussing part time jobs for university students in detail.",
                    source=source,
                    corpus="ICNALE",
                    writer_id=f"{group}_{w:04d}",
                    essay_id=f"WE_{group}_{w:04d}",
                    role="eval-only",
                    country=None if is_native else group,
                    native_control_group="XX_1" if is_native else None,
                    triplet_id=f"icnale:{w}",
                ))
                manifest[pid] = "test"
                slices["eval-only"].append(pid)

        # Add held-out PERSUADE native-control + unseen-corpus, unseen-discipline, unseen-model triplets.
        for idx, slice_name in enumerate(("unseen-corpus", "unseen-discipline", "unseen-model")):
            for source in ("Human", "Claude", "ChatGPT"):
                sentinel = f"SENTINEL_SLICE_{slice_name}_{idx}_{source}"
                sentinels.append(sentinel)
                pid = f"slice:{slice_name}:{idx}:{source}"
                rows.append(_make_row(
                    pid,
                    f"{sentinel} arguing about student research and community initiatives.",
                    source=source,
                    corpus="PERSUADE",
                    writer_id=f"P_{slice_name}_{idx}",
                    essay_id=f"P_{slice_name}_{idx}",
                    role="native-control",
                    country=None,
                    native_control_group="non-ELL",
                    ell_status="No",
                    discipline="biology" if slice_name == "unseen-discipline" else None,
                    triplet_id=f"slice:{slice_name}:{idx}",
                ))
                manifest[pid] = "test"
                slices[slice_name].append(pid)

        dataset = FrozenDataset(
            input_hash="multi-slice-hash-abc123",
            paragraphs=tuple(rows),
            generation_manifest=(),
            rejection_audit=(),
            split_manifest=manifest,
            config={},
            rejection_counts={},
            incomplete_triplet_count=0,
            incomplete_triplet_ids=(),
            test_slices={k: tuple(v) for k, v in slices.items()},
        )
        return dataset, sentinels

    def test_release_report_includes_all_required_sections_and_zero_corpus_text(self):
        dataset, sentinels = self._multi_slice_dataset()
        test_rows = dataset.paragraphs_for("test")

        # Main scorer: accurate on all Sources (0 False accusations on ICNALE).
        main_scores = {}
        for row in test_rows:
            if row["source"] == "Human":
                main_scores[row["text"]] = ParagraphScore(0.05, 0.5)
            elif row["source"] == "Claude":
                main_scores[row["text"]] = ParagraphScore(0.95, 0.95)
            else:
                main_scores[row["text"]] = ParagraphScore(0.95, 0.05)
        main = StubScorer(main_scores)

        # Confound baselines always predict Human.
        confound = StubScorer({row["text"]: ParagraphScore(0.1, 0.5) for row in test_rows})
        confounds = {
            "length": confound,
            "register_readability": confound,
            "topic": confound,
        }

        # Ablation scorer (perplexity) accuses some L2 humans.
        perp_scores = {}
        for row in test_rows:
            if row["source"] == "Human" and row["metadata"]["country"] == "JPN":
                perp_scores[row["text"]] = ParagraphScore(0.9, 0.5)
            else:
                perp_scores[row["text"]] = ParagraphScore(0.1, 0.5)
        perplexity = StubScorer(perp_scores)

        # One simple spliced document + stress items.
        h0 = test_rows[0]["text"]
        c0 = test_rows[1]["text"]
        spliced_doc = SplicedDocument(
            document_id="doc-1",
            essay=("ICNALE", "WE_JPN_0000"),
            source="Claude",
            k=1,
            n=2,
            blocks=(SplicedBlock(h0, "Human"), SplicedBlock(c0, "Claude")),
            metadata=test_rows[0]["metadata"],
        )
        stress_sentinel = "SENTINEL_STRESS_POLISHED_TEXT_999"
        stress_items = [
            {"text": h0, "set": "original", "cohort": "L2"},
            {"text": stress_sentinel, "set": "polished", "cohort": "L2"},
        ]
        main_scores[stress_sentinel] = ParagraphScore(0.85, 0.9)

        settings = DecisionSettings(
            ai_threshold=0.8,
            human_threshold=0.5,
            temperature=1.2,
            minimum_words=5,
            smoothing=SmoothingSettings(stay_probability=0.75),
        )
        eval_sets = ("test", "eval-only", "unseen-corpus", "unseen-discipline", "unseen-model")
        report = evaluate(
            main,
            dataset,
            eval_sets,
            settings,
            confounds=confounds,
            ablation_scorers={"perplexity": perplexity},
            spliced_documents=(spliced_doc,),
            stress_items=stress_items,
        )

        payload = build_release_report(
            report,
            dataset,
            model_name="deberta-fixture",
            decision_settings=settings,
            command="uv run python scripts/release_report.py fixtures/run",
        )
        json_text = json.dumps(payload, indent=2, allow_nan=False)
        markdown = render_release_report(payload)

        # Release verdict PASS + exact writer counts + isolation confirmation.
        self.assertTrue(payload["release_criterion"]["passed"])
        self.assertIn("PASS", markdown)
        self.assertIn("300", markdown)
        self.assertIn("ICNALE", markdown)
        self.assertIn("0 train", markdown.lower())
        self.assertIn("0 validation", markdown.lower())

        # Required narrative & quantitative sections (Ticket 15, ADR-0001, ADR-0005).
        self.assertIn("ADR-0001", markdown)
        self.assertIn("v1", markdown)
        self.assertIn("register", markdown.lower())
        self.assertIn("Matched triplet", markdown)
        self.assertIn("ADR-0005", markdown)
        self.assertIn("FAIL", markdown)  # Pilot gate explicitly disclosed as FAIL on rule (i).
        self.assertIn("0.515", markdown)
        self.assertIn(DISCLAIMER, markdown)

        # Country & native-control breakdowns, slices, spliced, smoothing, stress, ablation.
        for token in (
            "JPN", "KOR", "CHN", "ENS", "non-ELL",
            "eval-only", "unseen-corpus", "unseen-discipline", "unseen-model",
            "Inconclusive", "Spliced", "Smoothing", "Stress", "Perplexity",
            "multi-slice-hash-abc123",
        ):
            self.assertIn(token, markdown)

        # Strict no-corpus-text guarantee: no raw Paragraph text anywhere in JSON or Markdown.
        for sentinel in sentinels[:30] + [stress_sentinel]:
            self.assertNotIn(sentinel, json_text)
            self.assertNotIn(sentinel, markdown)

    def test_load_supplementary_artifacts_skips_mismatched_hashes_and_strips_raw_paragraphs(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Matching stress-polish.json containing raw corpus paragraphs (must be stripped!).
            (root / "stress-polish.json").write_text(json.dumps({
                "dataset_hash": "expected-hash",
                "seed": 2,
                "changed_share_median": {"L2": 0.25, "native": 0.15},
                "results": {"deberta": {"polished": {"paragraphs": 10, "ai_share": 0.4, "inconclusive_share": 0.1, "verdicts": {"Human": 5, "Claude": 4, "Inconclusive": 1}}}},
                "paragraphs": [{"text": "RAW_POLISHED_CORPUS_TEXT_DO_NOT_LEAK"}],
                "manifest": [{"request_id": "r1"}],
            }), encoding="utf-8")
            # Mismatched gate-report.json (must be skipped!).
            (root / "gate-report.json").write_text(json.dumps({
                "dataset_hash": "wrong-hash",
                "passed": True,
                "evaluation": {},
            }), encoding="utf-8")

            supp = load_supplementary_artifacts(root, "expected-hash")
            self.assertIsNotNone(supp.stress_polish)
            self.assertIsNone(supp.gate_report)
            self.assertIn("stress-polish.json", supp.loaded_files)
            self.assertIn("gate-report.json", supp.skipped_mismatched_files)
            self.assertNotIn("RAW_POLISHED_CORPUS_TEXT_DO_NOT_LEAK", json.dumps(asdict(supp)))

    def test_release_report_states_fail_verdict_and_reasons_clearly(self):
        dataset = _icnale_dataset(10, train_icnale=1)
        rows = dataset.paragraphs_for("eval-only")
        scorer = StubScorer({r["text"]: ParagraphScore(0.05, 0.5) for r in rows})
        report = evaluate(scorer, dataset, ("eval-only",), DecisionSettings())

        payload = build_release_report(
            report, dataset, model_name="tfidf", decision_settings=DecisionSettings(),
        )
        markdown = render_release_report(payload)

        self.assertFalse(payload["release_criterion"]["passed"])
        self.assertIn("Release Criterion Verdict: FAIL", markdown)
        self.assertIn("Isolation Failed", markdown)
        self.assertIn("Insufficient independent ICNALE writers", markdown)


class ReleaseReportCLITests(unittest.TestCase):
    def _write_cli_fixture(self, output_dir: Path, *, icnale_writers: int = 300) -> tuple[FrozenDataset, list[str]]:
        rows: list[ParagraphRow] = []
        manifest: dict[str, Split] = {}
        eval_only_ids: list[str] = []
        sentinels: list[str] = []

        # Train split (non-ICNALE: PELIC + PERSUADE) so TF-IDF + confounds train cleanly with 0 ICNALE in train.
        for i in range(9):
            for source, motif in (
                ("Human", "garden bicycle notebook morning coffee campus"),
                ("Claude", "furthermore systematically demonstrates comprehensive empirical framework"),
                ("ChatGPT", "moreover pivotal transformative landscape multifaceted innovation"),
            ):
                sentinel = f"CLI_TRAIN_SENTINEL_{i}_{source}"
                sentinels.append(sentinel)
                pid = f"train:{i}:{source}"
                is_native = i % 2 == 0
                rows.append(_make_row(
                    pid,
                    f"{sentinel} {motif} essay paragraph number {i} for coursework analysis.",
                    source=source,
                    corpus="PERSUADE" if is_native else "PELIC",
                    writer_id=f"TR_{i}",
                    essay_id=f"TR_ESSAY_{i}",
                    role="native-control" if is_native else "train",
                    country=None,
                    native_control_group="non-ELL" if is_native else None,
                    ell_status="No" if is_native else "Yes",
                    triplet_id=f"train:{i}",
                ))
                manifest[pid] = "train"

        # Validation split (non-ICNALE).
        for i in range(3):
            for source, motif in (
                ("Human", "garden bicycle notebook morning coffee campus"),
                ("Claude", "furthermore systematically demonstrates comprehensive empirical framework"),
                ("ChatGPT", "moreover pivotal transformative landscape multifaceted innovation"),
            ):
                sentinel = f"CLI_VAL_SENTINEL_{i}_{source}"
                sentinels.append(sentinel)
                pid = f"val:{i}:{source}"
                rows.append(_make_row(
                    pid,
                    f"{sentinel} {motif} validation coursework paragraph {i}.",
                    source=source,
                    corpus="PELIC",
                    writer_id=f"VAL_{i}",
                    essay_id=f"VAL_ESSAY_{i}",
                    role="train",
                    country=None,
                    ell_status="Yes",
                    triplet_id=f"val:{i}",
                ))
                manifest[pid] = "validation"

        # Test split: PERSUADE native control + ICNALE eval-only writers.
        for i in range(3):
            for source, motif in (
                ("Human", "garden bicycle notebook morning coffee campus"),
                ("Claude", "furthermore systematically demonstrates comprehensive empirical framework"),
                ("ChatGPT", "moreover pivotal transformative landscape multifaceted innovation"),
            ):
                sentinel = f"CLI_TEST_PERSUADE_{i}_{source}"
                sentinels.append(sentinel)
                pid = f"test:persuade:{i}:{source}"
                rows.append(_make_row(
                    pid,
                    f"{sentinel} {motif} native control coursework paragraph {i}.",
                    source=source,
                    corpus="PERSUADE",
                    writer_id=f"TP_{i}",
                    essay_id=f"TP_ESSAY_{i}",
                    role="native-control",
                    country=None,
                    native_control_group="non-ELL",
                    ell_status="No",
                    triplet_id=f"test:persuade:{i}",
                ))
                manifest[pid] = "test"

        countries = ("JPN", "KOR", "THA", "ENS")
        for w in range(icnale_writers):
            group = countries[w % len(countries)]
            is_native = group == "ENS"
            sentinel = f"CLI_ICNALE_SENTINEL_{w}"
            sentinels.append(sentinel)
            pid = f"icnale:{w}:Human"
            rows.append(_make_row(
                pid,
                f"{sentinel} garden bicycle notebook morning coffee campus part time work {w}.",
                source="Human",
                corpus="ICNALE",
                writer_id=f"{group}_{w:04d}",
                essay_id=f"WE_{group}_{w:04d}",
                role="eval-only",
                country=None if is_native else group,
                native_control_group="XX_1" if is_native else None,
            ))
            manifest[pid] = "test"
            eval_only_ids.append(pid)

        dataset = FrozenDataset(
            input_hash="cli-fixture-hash-987654",
            paragraphs=tuple(rows),
            generation_manifest=(),
            rejection_audit=(),
            split_manifest=manifest,
            config={},
            rejection_counts={},
            incomplete_triplet_count=0,
            incomplete_triplet_ids=(),
            test_slices={"eval-only": tuple(eval_only_ids)},
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "dataset.json").write_text(
            json.dumps(asdict(dataset), indent=2), encoding="utf-8",
        )

        confounds = train_confounds(dataset)
        tfidf = train_tfidf(dataset)
        with (output_dir / "models.pkl").open("wb") as handle:
            pickle.dump(
                {"dataset_hash": dataset.input_hash, "scorers": {**confounds, "tfidf": tfidf}},
                handle,
            )
        # Strict AI threshold so fixture Human writers are not falsely accused.
        DecisionSettings(ai_threshold=0.99, human_threshold=0.5, minimum_words=5).save(output_dir)
        return dataset, sentinels

    def test_one_command_cli_runs_end_to_end_on_minimal_fixture_and_emits_json_and_markdown(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "release_report.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            extra_md = Path(tmp) / "shareable-summary.md"
            dataset, sentinels = self._write_cli_fixture(root, icnale_writers=300)

            completed = subprocess.run(
                [sys.executable, str(script), str(root), "--markdown-out", str(extra_md)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, msg=f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}")

            json_path = root / "release-report.json"
            md_path = root / "release-report.md"
            self.assertTrue(json_path.is_file())
            self.assertTrue(md_path.is_file())
            self.assertTrue(extra_md.is_file())
            self.assertEqual(md_path.read_text(encoding="utf-8"), extra_md.read_text(encoding="utf-8"))

            payload = json.loads(json_path.read_text(encoding="utf-8"))
            markdown = md_path.read_text(encoding="utf-8")

            self.assertEqual(payload["dataset"]["input_hash"], dataset.input_hash)
            self.assertEqual(payload["model"]["name"], "tfidf")
            self.assertTrue(payload["release_criterion"]["icnale_isolation"]["isolated"])
            self.assertEqual(payload["release_criterion"]["icnale_overall"]["writer_trials"], 300)
            self.assertTrue(payload["release_criterion"]["passed"])
            self.assertIn("Release Criterion Verdict: PASS", markdown)
            self.assertIn("ADR-0005", markdown)
            self.assertIn("JPN", markdown)
            self.assertIn("ENS", markdown)
            self.assertIn("non-ELL", markdown)

            # Verify zero raw corpus text leaks into either file.
            raw_json = json_path.read_text(encoding="utf-8")
            for sentinel in sentinels[:40]:
                self.assertNotIn(sentinel, raw_json)
                self.assertNotIn(sentinel, markdown)

    def test_one_command_cli_auto_discovers_supplementary_artifacts_and_ignores_stale_ones(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "release_report.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rich-run"
            dataset, _ = self._write_cli_fixture(root, icnale_writers=10)

            # Write matching supplementary artifacts plus one stale mismatched artifact.
            (root / "gate-report.json").write_text(json.dumps({
                "dataset_hash": dataset.input_hash,
                "passed": False,
                "evaluation": {
                    "pilot_gate": {
                        "i": {"rule": "i", "passed": False, "measured": {"confound_macro_f1": {"register_readability": 0.524}, "maximum": 0.45}},
                        "ii": {"rule": "ii", "passed": True, "measured": {"tfidf_macro_f1": 0.902, "margin": 0.378, "minimum_margin": 0.15}},
                    },
                    "confound_macro_f1": {"test": {"length": 0.254, "register_readability": 0.524, "topic": 0.167}},
                },
            }), encoding="utf-8")
            (root / "stress-polish.json").write_text(json.dumps({
                "dataset_hash": dataset.input_hash,
                "seed": 2,
                "changed_share_median": {"L2": 0.22, "native": 0.14},
                "results": {"tfidf": {
                    "original": {"paragraphs": 10, "verdicts": {"Human": 10}, "ai_share": 0.0, "inconclusive_share": 0.0},
                    "polished": {"paragraphs": 20, "verdicts": {"Human": 12, "Claude": 6, "Inconclusive": 2}, "ai_share": 0.3, "inconclusive_share": 0.1},
                }},
                "paragraphs": [{"text": "DO_NOT_LEAK_POLISH_CORPUS_TEXT"}],
            }), encoding="utf-8")
            (root / "unseen-model-eval.json").write_text(json.dumps({
                "dataset_hash": dataset.input_hash,
                "operating_point": "95% upper bound <= 1%, min 25 words",
                "sample": {"triplets": 100, "seed": 1},
                "results": {"tfidf": {
                    "length bands (ticket 38)": {
                        "unseen models": {"all": {"n": 192, "recall": 0.85, "family_correct": 0.72}},
                        "training models, same triplets": {"all": {"n": 192, "recall": 0.90, "family_correct": 0.80}},
                    },
                }},
                "paragraphs": [{"text": "DO_NOT_LEAK_UNSEEN_CORPUS_TEXT"}],
            }), encoding="utf-8")
            (root / "perplexity-ablation.json").write_text(json.dumps({
                "dataset_hash": dataset.input_hash,
                "main_scorer": "tfidf",
                "eval_sets": ["test"],
                "ablation_comparisons": {
                    "test": {
                        "main": {"macro_f1": 0.90, "margin_over_best_confound": 0.38, "inconclusive_rate": 0.0,
                                 "false_accusation_gap": {"native_writer_rate": 0.01, "l2_writer_rate": 0.01, "l2_to_native_ratio": 1.0, "status": "measured"}},
                        "ablations": {
                            "perplexity": {"macro_f1": 0.45, "margin_over_best_confound": -0.07, "inconclusive_rate": 0.0,
                                           "false_accusation_gap": {"native_writer_rate": 0.02, "l2_writer_rate": 0.20, "l2_to_native_ratio": 10.0, "status": "measured"}},
                        },
                    },
                },
            }), encoding="utf-8")
            # Write matching scorer-comparison, spliced-eval, and smoothing-eval too (and one stale artifact).
            (root / "scorer-comparison.json").write_text(json.dumps({
                "dataset_hash": dataset.input_hash,
                "pool": {"paragraphs": 500, "writers": 400, "by_corpus": {"ICNALE": 300, "PERSUADE": 100}},
                "results": {"tfidf": {
                    "validation_ece": {"raw": 0.12, "scaled": 0.03},
                    "test_stage1_auc": {"all": 0.96},
                    "operating_points": {
                        "length bands, 95% upper bound <= 1% for all and native, min 25 words": {
                            "report_false_accusations": {
                                "all": {"accused": 1, "writers": 200, "rate": 0.005, "upper_95": 0.0235},
                                "corpus ICNALE": {"accused": 0, "writers": 150, "rate": 0.0, "upper_95": 0.0198},
                            },
                            "test_ai_recall": {"all": {"recall": 0.88, "n": 100}},
                        },
                    },
                }},
            }), encoding="utf-8")
            (root / "spliced-eval.json").write_text(json.dumps({
                "dataset_hash": dataset.input_hash,
                "seed": 0,
                "documents": {"test split": 12, "essays": 4},
                "results": {"tfidf": {
                    "strong disagreement 0.99": {
                        "test split": {
                            "none": {"documents": 4, "paragraphs": 12, "paragraph_macro_f1": 0.95,
                                     "inconclusive_rate": 0.05, "ai_recall": None, "paragraph_false_accusations": 0,
                                     "human_paragraphs": 12, "documents_flagged": 0, "documents_flagged_upper_95": 0.527,
                                     "document_family_correct": None, "paragraph_family_correct": None, "own_family_correct": None},
                            "some": {"documents": 8, "paragraphs": 24, "paragraph_macro_f1": 0.91,
                                     "inconclusive_rate": 0.08, "ai_recall": 0.85, "paragraph_false_accusations": 0,
                                     "human_paragraphs": 12, "documents_flagged": 7, "documents_flagged_upper_95": 0.993,
                                     "document_family_correct": 1.0, "paragraph_family_correct": 1.0, "own_family_correct": 0.80},
                        },
                    },
                    "pooled family, unseen models": {"m=1": 0.70, "m=3": 0.88, "flagged": {"Claude": 50, "ChatGPT": 50}},
                }},
            }), encoding="utf-8")
            (root / "smoothing-eval.json").write_text(json.dumps({
                "dataset_hash": dataset.input_hash,
                "train_split": "validation",
                "seed": 0,
                "max_stay": 0.8,
                "allow_gaps": True,
                "eval_sets": ["test"],
                "documents": {"train_spliced": 6, "train_essays": 2, "test_spliced": 12, "test_essays": 4},
                "results": {"tfidf": {
                    "smoothing": {"stay_probability": 0.785},
                    "macro_f1": {"without_smoothing": {"test": 0.85}, "with_smoothing": {"test": 0.88}},
                    "inconclusive_rate": {"without_smoothing": {"test": 0.10}, "with_smoothing": {"test": 0.08}},
                    "false_accusations": {
                        "without_smoothing": {"test": {"overall": {"all": {"writer_accused": 0, "writer_trials": 10}}}},
                        "with_smoothing": {"test": {"overall": {"all": {"writer_accused": 0, "writer_trials": 10}}}},
                    },
                    "spliced": {
                        "without_smoothing": {"some": {"ai_recall": 0.82, "documents_flagged": 6, "documents": 8, "paragraph_macro_f1": 0.89}},
                        "with_smoothing": {"some": {"ai_recall": 0.87, "documents_flagged": 7, "documents": 8, "paragraph_macro_f1": 0.92}},
                    },
                }},
            }), encoding="utf-8")
            # Stale mismatched unseen-model-eval.json? No, keep unseen-model matching and add a mismatched gate-report?
            # Instead test hash mismatch explicitly in a second stale-artifact assertion below.

            completed = subprocess.run(
                [sys.executable, str(script), str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, msg=f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}")

            payload = json.loads((root / "release-report.json").read_text(encoding="utf-8"))
            markdown = (root / "release-report.md").read_text(encoding="utf-8")

            for fname in (
                "gate-report.json", "scorer-comparison.json", "spliced-eval.json",
                "smoothing-eval.json", "stress-polish.json", "unseen-model-eval.json",
                "perplexity-ablation.json",
            ):
                self.assertIn(fname, payload["reproducibility"]["supplementary_files_loaded"])

            # Release criterion must FAIL on 10 writers, and all auto-discovered sections render cleanly.
            self.assertFalse(payload["release_criterion"]["passed"])
            self.assertIn("Release Criterion Verdict: FAIL", markdown)
            self.assertIn("0.524", markdown)
            self.assertIn("Held-Out Human Pool False-Accusation Results", markdown)
            self.assertIn("Spliced Documents — `test split`", markdown)
            self.assertIn("stay_probability=0.7850", markdown)
            self.assertIn("AI-Polished Human Prose", markdown)
            self.assertIn("Unseen AI Models", markdown)
            self.assertIn("Perplexity Ablation Comparison", markdown)
            self.assertIn("Docs Flagged", markdown)
            self.assertNotIn("Doc FA", markdown)
            self.assertIn("Non-ELL / Control FA", markdown)
            self.assertNotIn("Native Writer FA", markdown)
            self.assertIn("Asian L2 subset", markdown)
            self.assertNotIn("DO_NOT_LEAK_POLISH_CORPUS_TEXT", markdown)
            self.assertNotIn("DO_NOT_LEAK_UNSEEN_CORPUS_TEXT", markdown)

            # Now replace smoothing-eval.json with a stale mismatched hash and confirm it is skipped.
            (root / "smoothing-eval.json").write_text(json.dumps({
                "dataset_hash": "stale-different-hash",
                "results": {},
            }), encoding="utf-8")
            completed_stale = subprocess.run(
                [sys.executable, str(script), str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed_stale.returncode, 0, msg=completed_stale.stderr)
            payload_stale = json.loads((root / "release-report.json").read_text(encoding="utf-8"))
            self.assertIn("smoothing-eval.json", payload_stale["reproducibility"]["supplementary_files_skipped"])
            self.assertIsNone(payload_stale["smoothing"])


if __name__ == "__main__":
    unittest.main()

