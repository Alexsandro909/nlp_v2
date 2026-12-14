"""One-command ICNALE release evaluation and report generator (ticket 15).

Loads a frozen dataset and its trained main model (DeBERTa or TF-IDF), runs `evaluate()`
with ICNALE isolation and release-criterion verification, auto-discovers matching sibling
artifact reports (`gate-report.json`, `scorer-comparison.json`, `spliced-eval.json`,
`smoothing-eval.json`, `stress-polish.json`, `unseen-model-eval.json`,
`perplexity-ablation.json`) when present, and emits both `release-report.json` and
`release-report.md` with zero redistributed corpus text.

    uv run --extra deberta python scripts/release_report.py artifacts/full
    uv run python scripts/release_report.py artifacts/full --scorer tfidf
"""

import argparse
import json
import pickle
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paragraph_provenance.assessment import DECISION_FILE, DecisionSettings  # noqa: E402
from paragraph_provenance.confounds import CONFOUND_NAMES, train_confounds  # noqa: E402
from paragraph_provenance.dataset import FrozenDataset  # noqa: E402
from paragraph_provenance.evaluation import ReleaseCriterionConfig, evaluate  # noqa: E402
from paragraph_provenance.release_report import (  # noqa: E402
    SupplementaryArtifacts,
    build_release_report,
    load_supplementary_artifacts,
    render_release_report,
)
from paragraph_provenance.spliced import build_spliced_documents, eligible_essays  # noqa: E402
from paragraph_provenance.splits import EVAL_SLICES, SPLITS, EvalSet  # noqa: E402


def _load_confounds_and_tfidf(
    output_dir: Path, dataset: FrozenDataset,
) -> tuple[dict[str, Any] | None, Any | None]:
    models_path = output_dir / "models.pkl"
    confounds = None
    tfidf = None
    if models_path.is_file():
        with models_path.open("rb") as handle:
            saved = pickle.load(handle)
        if saved.get("dataset_hash") == dataset.input_hash:
            scorers = saved.get("scorers", {})
            if all(name in scorers for name in CONFOUND_NAMES):
                confounds = {name: scorers[name] for name in CONFOUND_NAMES}
            tfidf = scorers.get("tfidf")
    if confounds is None and dataset.paragraphs_for("train"):
        confounds = train_confounds(dataset)
    return confounds, tfidf


def _load_main_scorer(
    output_dir: Path,
    dataset: FrozenDataset,
    choice: str,
    tfidf: Any | None,
    device: str | None,
) -> tuple[str, Any, dict[str, Any] | None]:
    deberta_dir = output_dir / "deberta"
    training_path = deberta_dir / "training.json"
    if choice in ("auto", "deberta") and training_path.is_file():
        record = json.loads(training_path.read_text(encoding="utf-8"))
        if record.get("dataset_hash") == dataset.input_hash:
            from paragraph_provenance.deberta import DebertaScorer

            return "deberta", DebertaScorer.load(deberta_dir, device=device), record
        if choice == "deberta":
            raise SystemExit("Saved DeBERTa model belongs to a different dataset hash.")
    elif choice == "deberta":
        raise SystemExit(f"No saved DeBERTa model found in {deberta_dir}.")

    if tfidf is not None:
        return "tfidf", tfidf, None
    raise SystemExit(
        f"No matching saved model (deberta/ or models.pkl) found in {output_dir} "
        f"for dataset hash {dataset.input_hash}."
    )


def _load_decision_settings(
    output_dir: Path,
    model_name: str,
    supplementary: SupplementaryArtifacts,
) -> DecisionSettings:
    if model_name == "deberta" and (output_dir / "deberta" / DECISION_FILE).is_file():
        return DecisionSettings.load(output_dir / "deberta")
    if (output_dir / DECISION_FILE).is_file():
        return DecisionSettings.load(output_dir)
    if supplementary.scorer_comparison:
        entry = (supplementary.scorer_comparison.get("results") or {}).get(model_name)
        if entry and "band_settings" in entry:
            return DecisionSettings(**entry["band_settings"])
    return DecisionSettings()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output_dir", type=Path, help="Directory with frozen dataset.json and saved model.")
    parser.add_argument("--scorer", choices=("auto", "deberta", "tfidf"), default="auto")
    parser.add_argument("--device", default=None, help="Override torch device for DeBERTa (e.g. cuda or cpu).")
    parser.add_argument("--min-writers", type=int, default=300, help="Release criterion writer minimum.")
    parser.add_argument("--max-upper-95", type=float, default=0.01, help="Release criterion 95% upper-bound cap.")
    parser.add_argument("--skip-train", action="store_true", help="Skip scoring the train split.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for on-the-fly Spliced documents.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional extra/override path for JSON output.")
    parser.add_argument("--markdown-out", type=Path, default=None, help="Optional extra path for Markdown summary.")
    args = parser.parse_args(argv)

    dataset = FrozenDataset.load(args.output_dir)
    supplementary = load_supplementary_artifacts(args.output_dir, dataset.input_hash)
    confounds, tfidf = _load_confounds_and_tfidf(args.output_dir, dataset)
    model_name, main_scorer, model_metadata = _load_main_scorer(
        args.output_dir, dataset, args.scorer, tfidf, args.device,
    )
    decision_settings = _load_decision_settings(args.output_dir, model_name, supplementary)

    candidate_splits: tuple[EvalSet, ...] = (
        *(("validation", "test") if args.skip_train else SPLITS),
        *EVAL_SLICES,
    )
    eval_sets = tuple(name for name in candidate_splits if dataset.paragraphs_for(name))
    if not eval_sets:
        raise SystemExit(f"Frozen dataset in {args.output_dir} has no assessable Paragraphs.")

    live_spliced = None
    if supplementary.spliced_eval is None and eligible_essays(dataset, split="test", allow_gaps=True):
        live_spliced = build_spliced_documents(dataset, split="test", seed=args.seed, allow_gaps=True)

    release_config = ReleaseCriterionConfig(
        min_writers=args.min_writers,
        max_upper_95=args.max_upper_95,
    )
    report = evaluate(
        main_scorer,
        dataset,
        eval_sets,
        decision_settings,
        confounds=confounds,
        spliced_documents=live_spliced,
        release_check=release_config,
    )

    gate_rule_report = None
    default_settings = DecisionSettings()
    if decision_settings != default_settings and confounds:
        held_out_sets = tuple(name for name in eval_sets if name != "train") or eval_sets
        gate_rule_report = evaluate(
            main_scorer,
            dataset,
            held_out_sets,
            default_settings,
            confounds=confounds,
            release_check=False,
        )

    command = " ".join(shlex.quote(part) for part in ("python", "scripts/release_report.py", str(args.output_dir)))
    payload = build_release_report(
        report,
        dataset,
        model_name=model_name,
        decision_settings=decision_settings,
        gate_rule_report=gate_rule_report,
        model_metadata=model_metadata,
        supplementary=supplementary,
        command=command,
    )
    markdown = render_release_report(payload)

    json_text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    json_path = args.json_out or (args.output_dir / "release-report.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json_text, encoding="utf-8")

    md_path = args.output_dir / "release-report.md"
    md_path.write_text(markdown, encoding="utf-8")
    if args.markdown_out is not None and args.markdown_out.resolve() != md_path.resolve():
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")

    rc = report.release_criterion
    assert rc is not None
    verdict = "PASS" if rc.passed else "FAIL"
    overall = rc.icnale_overall
    if overall is not None:
        print(
            f"Release Criterion: {verdict} | ICNALE ({rc.evaluation_set}): "
            f"{overall.writer_accused}/{overall.writer_trials} writers "
            f"({overall.writer_rate * 100:.2f}%, 95% upper {overall.writer_upper_95 * 100:.2f}%) | "
            f"ICNALE isolated: {rc.icnale_isolation.isolated}",
            flush=True,
        )
    else:
        print(f"Release Criterion: {verdict} | No ICNALE Human Paragraphs found.", flush=True)
    print(f"Saved {json_path} and {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
