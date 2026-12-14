"""Compare DeBERTa with TF-IDF where TF-IDF fails: short Paragraphs under the 1% cap.

Trains (or reloads) both Scorers on a frozen dataset, fits Stage 1 temperature on validation,
and tunes the AI threshold on half of a pool of held-out Known-human writers, so the writer-level
False-accusation rate is at most 1%. It then reports, at that operating point:

- False accusations on the other half of the pool (overall, per corpus, L2 against native),
- recall of the test split's AI Paragraphs by length band, corpus and Source,
- Stage 1 ROC-AUC on test by length band, and test macro-F1 at the gate's 0.5 rule.

The pool is every Known-human Document from the four corpora whose essay and writer are not in
the frozen dataset (ELLIPSE, PERSUADE and PELIC capped by --pool-cap each). ICNALE is eval-only,
so its prompts are never in training. For the other corpora, writers whose prompt is in the
training split are flagged, because a Scorer may have learned that prompt as Human.

    uv run --extra deberta python scripts/compare_scorers.py artifacts/pilot-5
"""
import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.metrics import roc_auc_score  # noqa: E402

from paragraph_provenance.assessment import DecisionSettings, calibrate  # noqa: E402
from paragraph_provenance.calibration import (  # noqa: E402
    band_settings, choose_minimum_length, expected_calibration_error, fit_temperature,
    fitted_settings, tune_ai_threshold, tune_band_thresholds, writer_upper_95,
)
from paragraph_provenance.dataset import FrozenDataset, ParagraphRow  # noqa: E402
from paragraph_provenance.ellipse import read_ellipse  # noqa: E402
from paragraph_provenance.evaluation import evaluate  # noqa: E402
from paragraph_provenance.icnale import read_icnale  # noqa: E402
from paragraph_provenance.pelic import read_pelic  # noqa: E402
from paragraph_provenance.persuade import read_persuade  # noqa: E402
from paragraph_provenance.scoring import Scorer  # noqa: E402
from paragraph_provenance.text import prepare_blocks  # noqa: E402
from paragraph_provenance.tfidf import train_tfidf  # noqa: E402

READERS = {"ICNALE": read_icnale, "ELLIPSE": read_ellipse, "PERSUADE": read_persuade, "PELIC": read_pelic}
MINIMUM_WORDS = (0, 25, 50)
BANDS = ((0, 25, "1-24"), (25, 50, "25-49"), (50, 100, "50-99"), (100, 10**9, "100+"))
BAND_MINIMUM = 25
BAND_POINT = "length bands, 95% upper bound <= 1% for all and native, min 25 words"


def band(words: int) -> str:
    return next(label for low, high, label in BANDS if low <= words < high)


def writer_key(metadata) -> tuple[str, str]:
    return metadata["corpus"], metadata["writer_id"] or f"essay:{metadata['essay_id']}"


def cohort(metadata) -> str:
    if metadata["role"] == "native-control" or metadata["native_control_group"]:
        return "native"
    if metadata["role"] == "train" or metadata["corpus"] == "ICNALE" or metadata["ell_status"] == "Yes":
        return "L2"
    return "unknown"


def prompt_key(metadata) -> str | None:
    return metadata["prompt_id"] or metadata["prompt"]


def human_pool(dataset: FrozenDataset, cap: int, seed: int) -> list[dict]:
    """Held-out Known-human Paragraphs, one dict per Paragraph."""
    used_essays = {(r["metadata"]["corpus"], r["metadata"]["essay_id"]) for r in dataset.paragraphs}
    used_writers = {writer_key(r["metadata"]) for r in dataset.paragraphs}
    train_prompts = {
        (r["metadata"]["corpus"], prompt_key(r["metadata"])) for r in dataset.paragraphs_for("train")
    }
    pool = []
    for corpus, reader in READERS.items():
        documents = [
            d for d in reader() if (d.metadata["corpus"], d.metadata["essay_id"]) not in used_essays
            and writer_key(d.metadata) not in used_writers
        ]
        if corpus != "ICNALE" and len(documents) > cap:
            documents = random.Random(seed).sample(sorted(documents, key=lambda d: d.metadata["essay_id"]), cap)
        for document in documents:
            metadata = document.metadata
            writer = writer_key(metadata)
            digest = hashlib.sha256(repr(writer).encode()).digest()[0]
            for position, (block, text) in enumerate(prepare_blocks(document.text)):
                if block.not_assessed or not text.strip():
                    continue
                pool.append({
                    "text": text, "writer": writer, "corpus": corpus, "cohort": cohort(metadata),
                    "country": metadata["country"], "words": len(text.split()),
                    "half": "tune" if digest % 2 == 0 else "report",
                    "prompt_in_train": (corpus, prompt_key(metadata)) in train_prompts,
                    "prompt": prompt_key(metadata), "proficiency": metadata["proficiency"],
                    "essay_id": metadata["essay_id"], "position": position,
                })
    return pool


def p_ai(scorer: Scorer, texts: Sequence[str], temperature: float = 1.0) -> list[float]:
    return [calibrate(score.p_ai, temperature) for score in scorer.score(list(texts))]


def writer_rate(items: Sequence[tuple[tuple, bool]]) -> dict:
    """Writer-level False accusations from (writer, Paragraph accused) pairs."""
    accused: dict[tuple, bool] = defaultdict(bool)
    for writer, flagged in items:
        accused[writer] = accused[writer] or flagged
    n = len(accused)
    k = sum(accused.values())
    return {"accused": k, "writers": n, "rate": k / n if n else None,
            "upper_95": writer_upper_95(k, n) if n else None}


def recall(caught: Sequence[bool]) -> dict:
    return {"recall": sum(caught) / len(caught) if caught else None, "n": len(caught)}


def analyse(name: str, scorer: Scorer, dataset: FrozenDataset, pool: list[dict]) -> dict:
    validation = dataset.paragraphs_for("validation")
    test = dataset.paragraphs_for("test")
    raw_validation = p_ai(scorer, [r["text"] for r in validation])
    validation_is_ai = [r["source"] != "Human" for r in validation]
    temperature = fit_temperature(raw_validation, validation_is_ai)

    test_p = p_ai(scorer, [r["text"] for r in test], temperature)
    pool_p = p_ai(scorer, [item["text"] for item in pool], temperature)
    for item, p in zip(pool, pool_p, strict=True):
        item[f"p_{name}"] = p

    def auc(rows: Sequence[tuple[ParagraphRow, float]]) -> float | None:
        labels = [r["source"] != "Human" for r, _ in rows]
        return roc_auc_score(labels, [p for _, p in rows]) if len(set(labels)) == 2 else None

    paired = list(zip(test, test_p, strict=True))
    ai = [(r, p) for r, p in paired if r["source"] != "Human"]
    # AI Paragraphs from the held-out models (Opus 5.5, gpt-6-sol), never seen in training.
    unseen = [r for r in dataset.paragraphs_for("unseen-model") if r["source"] != "Human"]
    unseen_p = p_ai(scorer, [r["text"] for r in unseen], temperature) if unseen else []

    tune = [item for item in pool if item["half"] == "tune"]
    report = [item for item in pool if item["half"] == "report"]
    validation_ai = [
        (len(r["text"].split()), calibrate(p, temperature))
        for r, p in zip(validation, raw_validation, strict=True) if r["source"] != "Human"
    ]

    def measure(limit: Callable[[int], float], minimum: int) -> dict:
        """Report-half False accusations and test AI recall at a threshold per Paragraph length.

        Paragraphs under the minimum length are Inconclusive: they cannot accuse a writer, and an
        AI Paragraph under it counts as missed.
        """
        def flagged(words: int, p: float) -> bool:
            return words >= minimum and p >= limit(words)

        report_long = [i for i in report if i["words"] >= minimum]
        long_ai = [(r, flagged(len(r["text"].split()), p)) for r, p in ai]
        groups = {
            "all": report_long,
            **{f"corpus {c}": [i for i in report_long if i["corpus"] == c] for c in READERS},
            "cohort L2": [i for i in report_long if i["cohort"] == "L2"],
            "cohort native": [i for i in report_long if i["cohort"] == "native"],
            "prompt unseen in train": [i for i in report_long if not i["prompt_in_train"]],
            **{f"length {b}": [i for i in report_long if band(i["words"]) == b] for _, _, b in BANDS},
        }
        return {
            "report_false_accusations": {
                g: writer_rate([(i["writer"], flagged(i["words"], i[f"p_{name}"])) for i in items])
                for g, items in groups.items() if items
            },
            "test_ai_recall": {
                "all": recall([c for _, c in long_ai]),
                **{f"length {b}": recall([c for r, c in long_ai if band(len(r["text"].split())) == b])
                   for _, _, b in BANDS},
                "ICNALE": recall([c for r, c in long_ai if r["metadata"]["corpus"] == "ICNALE"]),
                "not ICNALE": recall([c for r, c in long_ai if r["metadata"]["corpus"] != "ICNALE"]),
                **{s: recall([c for r, c in long_ai if r["source"] == s]) for s in ("Claude", "ChatGPT")},
                "unseen models": recall([flagged(len(r["text"].split()), p)
                                         for r, p in zip(unseen, unseen_p, strict=True)]),
            },
        }

    operating = {}
    points = [(f"{bound}, min {words} words", strict, words)
              for words in MINIMUM_WORDS
              for bound, strict in (("observed rate <= 1%", False), ("95% upper bound <= 1%", True))]
    for label, strict, minimum in points:
        tune_long = [i for i in tune if i["words"] >= minimum]
        fit = tune_ai_threshold([(i["writer"], i[f"p_{name}"]) for i in tune_long], 0.01, use_upper_bound=strict)
        operating[label] = {"threshold": fit.threshold, "minimum_words": minimum, "tune_fit": asdict(fit),
                            **measure(lambda _, t=fit.threshold: t, minimum)}

    # Ticket 38: a threshold per length band, tuned for the most validation AI recall while every
    # writer and, separately, the native writers keep the 95% upper bound within 1%.
    tune_scores = [(i["writer"], i["words"], i[f"p_{name}"]) for i in tune]
    tune_groups = {"all": {i["writer"] for i in tune if i["words"] >= BAND_MINIMUM},
                   "native": {i["writer"] for i in tune if i["words"] >= BAND_MINIMUM and i["cohort"] == "native"}}
    bands_fit = tune_band_thresholds(tune_scores, validation_ai, (BAND_MINIMUM, 50, 100), 0.01,
                                     use_upper_bound=True, groups=tune_groups)
    band_decision = band_settings(temperature, bands_fit, BAND_MINIMUM)
    operating[BAND_POINT] = {
        "length_thresholds": bands_fit.thresholds, "minimum_words": BAND_MINIMUM,
        "tune_fit": asdict(bands_fit), **measure(band_decision.threshold_for, BAND_MINIMUM),
    }

    length = choose_minimum_length(
        [(i["writer"], i["words"], i[f"p_{name}"]) for i in tune], validation_ai,
    )
    return {
        "temperature": temperature,
        "validation_ece": {"raw": expected_calibration_error(raw_validation, validation_is_ai),
                           "scaled": expected_calibration_error(raw_validation, validation_is_ai, temperature)},
        "test_macro_f1_at_gate_rule": evaluate(scorer, dataset, ("test",), DecisionSettings()).macro_f1["test"],
        "test_stage1_auc": {
            "all": auc(paired),
            **{b: auc([(r, p) for r, p in paired if band(len(r["text"].split())) == b]) for _, _, b in BANDS},
            "not ICNALE": auc([(r, p) for r, p in paired if r["metadata"]["corpus"] != "ICNALE"]),
        },
        "operating_points": operating,
        "minimum_length": {"minimum_words": length.minimum_words, "threshold": length.threshold.threshold,
                           "band_recall_on_validation_ai": length.band_recall},
        "fitted_settings": asdict(fitted_settings(temperature, length)),
        "band_settings": asdict(band_decision),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--retrain", action="store_true", help="Retrain DeBERTa even if saved.")
    parser.add_argument("--pool-cap", type=int, default=1500, help="Documents per non-ICNALE corpus.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from paragraph_provenance.deberta import DebertaScorer, DebertaSettings, train_deberta

    dataset = FrozenDataset.load(args.output_dir)
    model_dir = args.output_dir / "deberta"
    if model_dir.exists() and not args.retrain:
        deberta = DebertaScorer.load(model_dir)
        record = json.loads((model_dir / "training.json").read_text(encoding="utf-8"))
        if record["dataset_hash"] != dataset.input_hash:
            raise SystemExit("Saved DeBERTa was trained on a different dataset. Use --retrain.")
    else:
        deberta = train_deberta(dataset, DebertaSettings(), model_dir)
    scorers = {"tfidf": train_tfidf(dataset), "deberta": deberta}

    pool = human_pool(dataset, args.pool_cap, args.seed)
    writers = {item["writer"] for item in pool}
    print(f"Held-out human pool: {len(pool)} Paragraphs from {len(writers)} writers", flush=True)
    results = {name: analyse(name, scorer, dataset, pool) for name, scorer in scorers.items()}
    # The main model uses the length-band operating point (ticket 38).
    DecisionSettings(**results["deberta"]["band_settings"]).save(model_dir)

    payload = {
        "dataset_hash": dataset.input_hash,
        "pool": {
            "paragraphs": len(pool), "writers": len(writers),
            "by_corpus": {c: len({i["writer"] for i in pool if i["corpus"] == c}) for c in READERS},
        },
        "results": results,
    }
    out = args.output_dir / "scorer-comparison.json"
    out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
