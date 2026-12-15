"""Shared saved-artifact loaders for CLI evaluation scripts."""

import json
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from paragraph_provenance.assessment import DECISION_FILE, DecisionSettings
from paragraph_provenance.confounds import CONFOUND_NAMES, train_confounds
from paragraph_provenance.dataset import FrozenDataset
from paragraph_provenance.tfidf import train_tfidf


def load_confounds_and_tfidf(
    output_dir: Path,
    dataset: FrozenDataset,
    *,
    train_missing_confounds: bool = False,
    train_missing_tfidf: bool = False,
) -> tuple[dict[str, Any] | None, Any | None]:
    """Load matching saved confounds and TF-IDF scorer from `models.pkl`, optionally training if absent."""
    models_path = output_dir / "models.pkl"
    confounds: dict[str, Any] | None = None
    tfidf: Any | None = None
    if models_path.is_file():
        with models_path.open("rb") as handle:
            saved = pickle.load(handle)
        if saved.get("dataset_hash") == dataset.input_hash:
            scorers = saved.get("scorers", {})
            if all(name in scorers for name in CONFOUND_NAMES):
                confounds = {name: scorers[name] for name in CONFOUND_NAMES}
            tfidf = scorers.get("tfidf")
    if confounds is None and train_missing_confounds and dataset.paragraphs_for("train"):
        confounds = train_confounds(dataset)
    if tfidf is None and train_missing_tfidf and dataset.paragraphs_for("train"):
        tfidf = train_tfidf(dataset)
    return confounds, tfidf


def load_main_scorer(
    output_dir: Path,
    dataset: FrozenDataset,
    choice: str,
    tfidf: Any | None,
    device: str | None = None,
) -> tuple[str, Any, dict[str, Any] | None]:
    """Load the requested main Scorer (`deberta`, `tfidf`, or `auto`) and optional training metadata."""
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


def load_decision_settings(
    output_dir: Path,
    model_name: str,
    scorer_comparison: Mapping[str, Any] | None = None,
) -> DecisionSettings:
    """Load saved DecisionSettings for `model_name`, falling back to `scorer-comparison.json` or defaults."""
    if model_name == "deberta" and (output_dir / "deberta" / DECISION_FILE).is_file():
        return DecisionSettings.load(output_dir / "deberta")
    if (output_dir / DECISION_FILE).is_file():
        return DecisionSettings.load(output_dir)
    if scorer_comparison:
        entry = (scorer_comparison.get("results") or {}).get(model_name)
        if entry and "band_settings" in entry:
            return DecisionSettings(**entry["band_settings"])
    return DecisionSettings()
