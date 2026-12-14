"""Fit neighbour-score smoothing on training-side Spliced documents and evaluate with vs without (ticket 13).

Builds Spliced documents from the training side (`validation` by default, or `train`) to fit
score-only neighbour smoothing, then evaluates False-accusation rates (on `test` and held-out
`eval-only` Known-human writers when present) and test-split Spliced documents with and without
smoothing, saving `smoothing-eval.json` in `output_dir`.

    uv run --extra deberta python scripts/fit_smoothing.py artifacts/full
    uv run python scripts/fit_smoothing.py artifacts/full --scorer tfidf
"""
import argparse
import json
import pickle
import sys
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paragraph_provenance.assessment import DECISION_FILE, DecisionSettings  # noqa: E402
from paragraph_provenance.dataset import FrozenDataset  # noqa: E402
from paragraph_provenance.evaluation import Breakdown, evaluate  # noqa: E402
from paragraph_provenance.smoothing import DEFAULT_MAX_STAY, fit_smoothing  # noqa: E402
from paragraph_provenance.spliced import (  # noqa: E402
    build_spliced_documents, build_training_spliced_documents,
)
from paragraph_provenance.splits import EvalSet  # noqa: E402


def _serialize_breakdown(by_split: dict[EvalSet, Breakdown]) -> dict[str, dict]:
    return {
        split: {
            dimension: {group: asdict(rate) for group, rate in groups.items()}
            for dimension, groups in breakdown.items()
        }
        for split, breakdown in by_split.items()
    }


def _load_scorers(output_dir: Path, choice: str) -> dict:
    scorers = {}
    if choice in ("deberta", "all") and (output_dir / "deberta").exists():
        from paragraph_provenance.deberta import DebertaScorer
        scorers["deberta"] = DebertaScorer.load(output_dir / "deberta")
    if choice in ("tfidf", "all") and (output_dir / "models.pkl").exists():
        with (output_dir / "models.pkl").open("rb") as handle:
            scorers["tfidf"] = pickle.load(handle)["scorers"]["tfidf"]
    if not scorers:
        raise SystemExit(f"No matching Scorer found in {output_dir} for --scorer {choice!r}.")
    return scorers


def _base_settings(output_dir: Path, name: str, comparison: dict | None) -> DecisionSettings:
    if comparison and name in comparison.get("results", {}) and "band_settings" in comparison["results"][name]:
        base = DecisionSettings(**comparison["results"][name]["band_settings"])
        return replace(base, smoothing=None)
    if name == "deberta" and (output_dir / "deberta" / DECISION_FILE).exists():
        return replace(DecisionSettings.load(output_dir / "deberta"), smoothing=None)
    return DecisionSettings()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--scorer", choices=("deberta", "tfidf", "all"), default="all")
    parser.add_argument("--train-split", choices=("validation", "train"), default="validation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-stay", type=float, default=DEFAULT_MAX_STAY)
    parser.add_argument("--no-gaps", action="store_true")
    parser.add_argument("--save-decision", action="store_true")
    args = parser.parse_args()

    dataset = FrozenDataset.load(args.output_dir)
    comparison_path = args.output_dir / "scorer-comparison.json"
    comparison = json.loads(comparison_path.read_text(encoding="utf-8")) if comparison_path.exists() else None
    scorers = _load_scorers(args.output_dir, args.scorer)

    allow_gaps = not args.no_gaps
    train_spliced = build_training_spliced_documents(
        dataset, split=args.train_split, seed=args.seed, allow_gaps=allow_gaps,
    )
    test_spliced = build_spliced_documents(
        dataset, split="test", seed=args.seed, allow_gaps=allow_gaps,
    )
    if not train_spliced:
        raise SystemExit(f"No eligible {args.train_split!r} essays for training-side Spliced documents.")
    if not test_spliced:
        raise SystemExit("No eligible 'test' essays for test-split Spliced documents.")

    eval_sets: list[EvalSet] = ["test"]
    if dataset.paragraphs_for("eval-only"):
        eval_sets.append("eval-only")

    print(
        f"Fitting smoothing on {len(train_spliced)} {args.train_split} Spliced documents "
        f"({len({d.essay for d in train_spliced})} essays); evaluating on {len(test_spliced)} test "
        f"Spliced documents ({len({d.essay for d in test_spliced})} essays) and splits {eval_sets}.",
        flush=True,
    )

    results = {}
    for name, scorer in scorers.items():
        base = _base_settings(args.output_dir, name, comparison)
        fitted = fit_smoothing(train_spliced, scorer, base, max_stay=args.max_stay)
        smoothed = replace(base, smoothing=fitted)
        report = evaluate(scorer, dataset, eval_sets, smoothed, spliced_documents=test_spliced)
        comp = report.smoothing_comparison
        assert comp is not None
        assert comp.spliced_without_smoothing is not None
        assert comp.spliced_with_smoothing is not None

        if args.save_decision and name == "deberta" and (args.output_dir / "deberta").exists():
            smoothed.save(args.output_dir / "deberta")

        results[name] = {
            "smoothing": asdict(fitted),
            "base_settings": asdict(base),
            "smoothed_settings": asdict(smoothed),
            "macro_f1": {
                "without_smoothing": comp.macro_f1_without_smoothing,
                "with_smoothing": comp.macro_f1_with_smoothing,
            },
            "inconclusive_rate": {
                "without_smoothing": comp.inconclusive_rate_without_smoothing,
                "with_smoothing": comp.inconclusive_rate_with_smoothing,
            },
            "false_accusations": {
                "without_smoothing": _serialize_breakdown(comp.false_accusations_without_smoothing),
                "with_smoothing": _serialize_breakdown(comp.false_accusations_with_smoothing),
            },
            "spliced": {
                "without_smoothing": {k: asdict(v) for k, v in comp.spliced_without_smoothing.items()},
                "with_smoothing": {k: asdict(v) for k, v in comp.spliced_with_smoothing.items()},
            },
        }
        print(f"  {name}: fitted stay_probability={fitted.stay_probability:.4f}", flush=True)

    payload = {
        "dataset_hash": dataset.input_hash,
        "train_split": args.train_split,
        "seed": args.seed,
        "max_stay": args.max_stay,
        "allow_gaps": allow_gaps,
        "eval_sets": eval_sets,
        "documents": {
            "train_spliced": len(train_spliced),
            "train_essays": len({d.essay for d in train_spliced}),
            "test_spliced": len(test_spliced),
            "test_essays": len({d.essay for d in test_spliced}),
        },
        "results": results,
    }
    out = args.output_dir / "smoothing-eval.json"
    out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
