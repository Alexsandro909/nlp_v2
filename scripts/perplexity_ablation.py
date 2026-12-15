"""Run the Binoculars perplexity ablation on a frozen dataset (ticket 17).

Fits a 1D logistic calibration on train-split Binoculars ratios (observer base LM vs performer
instruction-tuned LM), then calls `evaluate` to report the perplexity ablation's macro-F1, margin
over the confound baselines, and native-vs-L2 False-accusation gap side by side with the main
model. Saves the full report to `<output_dir>/perplexity-ablation.json`.

Perplexity is an evaluation-only ablation (`ablation_only = True`) and is excluded from `assess`
and the reviewer app.

    uv run --extra deberta python scripts/perplexity_ablation.py artifacts/full
"""
import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paragraph_provenance.assessment import DecisionSettings  # noqa: E402
from paragraph_provenance.dataset import FrozenDataset  # noqa: E402
from paragraph_provenance.evaluation import evaluate  # noqa: E402
from paragraph_provenance.perplexity import (  # noqa: E402
    ABLATION_FILE, PerplexityScorer, PerplexitySettings, fit_perplexity_ablation,
)
from paragraph_provenance.splits import EVAL_SLICES, SPLITS, EvalSet  # noqa: E402
from scripts._artifacts import load_confounds_and_tfidf, load_main_scorer  # noqa: E402


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output_dir", type=Path, help="Frozen dataset directory (e.g. artifacts/full).")
    parser.add_argument("--observer-model", default=PerplexitySettings.observer_model)
    parser.add_argument("--performer-model", default=PerplexitySettings.performer_model)
    parser.add_argument("--max-length", type=int, default=PerplexitySettings.max_length)
    parser.add_argument("--batch-size", type=int, default=PerplexitySettings.batch_size)
    parser.add_argument("--device", default=None, help="Override torch device (e.g. cuda or cpu).")
    parser.add_argument("--no-bf16", action="store_true", help="Disable bf16 autocast on CUDA.")
    parser.add_argument("--seed", type=int, default=PerplexitySettings.seed)
    parser.add_argument("--main-scorer", choices=("auto", "deberta", "tfidf"), default="auto")
    parser.add_argument(
        "--eval-set", choices=(*SPLITS, *EVAL_SLICES), action="append",
        help="Evaluation sets to report (default: test plus any non-empty test slices).",
    )
    parser.add_argument("--refit", action="store_true", help="Refit perplexity calibration even if saved.")
    parser.add_argument("--offline-tiny", action="store_true", help="Use offline tiny random GPT-2 pair.")
    args = parser.parse_args(argv)

    dataset = FrozenDataset.load(args.output_dir)
    confounds, tfidf = load_confounds_and_tfidf(
        args.output_dir, dataset, train_missing_confounds=True, train_missing_tfidf=True,
    )
    main_name, main_scorer, _ = load_main_scorer(
        args.output_dir, dataset, args.main_scorer, tfidf, args.device,
    )

    settings = PerplexitySettings(
        observer_model=args.observer_model,
        performer_model=args.performer_model,
        max_length=args.max_length,
        batch_size=args.batch_size,
        bf16=not args.no_bf16,
        seed=args.seed,
        device=args.device,
        offline_tiny=args.offline_tiny,
    )
    perplexity_dir = args.output_dir / "perplexity"
    if (perplexity_dir / ABLATION_FILE).exists() and not args.refit:
        saved = json.loads((perplexity_dir / ABLATION_FILE).read_text(encoding="utf-8"))
        if saved.get("dataset_hash") != dataset.input_hash:
            raise SystemExit("Saved perplexity ablation belongs to a different dataset. Use --refit.")
        perplexity = PerplexityScorer.load(perplexity_dir, device=args.device)
    else:
        perplexity = fit_perplexity_ablation(dataset, settings, perplexity_dir)

    if args.eval_set:
        eval_sets: tuple[EvalSet, ...] = tuple(dict.fromkeys(args.eval_set))
    else:
        eval_sets = tuple(
            name for name in ("test", *dataset.test_slices)
            if dataset.paragraphs_for(name)
        )

    decision = DecisionSettings()
    report = evaluate(
        main_scorer,
        dataset,
        eval_sets,
        decision,
        confounds=confounds,
        ablation_scorers={"perplexity": perplexity},
    )

    payload = {
        "dataset_hash": dataset.input_hash,
        "main_scorer": main_name,
        "decision_settings": asdict(decision),
        "perplexity_settings": asdict(perplexity.settings),
        "perplexity_calibration": {"slope": perplexity.slope, "intercept": perplexity.intercept},
        "eval_sets": list(eval_sets),
        "confound_macro_f1": report.confound_macro_f1,
        "ablation_comparisons": {
            split: asdict(comparison)
            for split, comparison in report.ablation_comparisons.items()
        },
    }
    out = args.output_dir / "perplexity-ablation.json"
    out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    for split, comparison in report.ablation_comparisons.items():
        main_gap = comparison.main.false_accusation_gap
        perp = comparison.ablations["perplexity"]
        perp_gap = perp.false_accusation_gap
        print(
            f"[{split}] {main_name}: macro_f1={comparison.main.macro_f1:.4f}, "
            f"margin={comparison.main.margin_over_best_confound:.4f}, "
            f"native_fa={main_gap.native_writer_rate}, l2_fa={main_gap.l2_writer_rate}, "
            f"l2/native={main_gap.l2_to_native_ratio} ({main_gap.status})"
        )
        print(
            f"[{split}] perplexity: macro_f1={perp.macro_f1:.4f}, "
            f"margin={perp.margin_over_best_confound:.4f}, "
            f"native_fa={perp_gap.native_writer_rate}, l2_fa={perp_gap.l2_writer_rate}, "
            f"l2/native={perp_gap.l2_to_native_ratio} ({perp_gap.status})"
        )
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
