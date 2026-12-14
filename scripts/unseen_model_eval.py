"""Measure AI recall on models never seen in training, on a larger slice than the frozen one.

The full run's unseen-model slice kept only 22 AI Paragraphs, because Opus 5.5's adaptive thinking
used up the output bound on 20 of its 33 requests (ticket 14). Enlarging that slice inside the
frozen dataset would move triplets out of test and change the dataset hash, so this script leaves
the dataset alone. It samples test-split triplets that are not in the frozen slice, generates new
counterparts for them with the held-out models (Opus 5.5 with room to think, and gpt-6-sol), and
applies the same normalization and rejection rules as the dataset build.

Each Scorer is then read at the operating point in `scorer-comparison.json` (95% upper bound on
writer False accusations at most 1%, minimum 25 words), so recall here is comparable with the
ticket 14 table. The same triplets' training-model counterparts are scored too, as a paired
baseline. Without --submit the script only prints the cost estimate.

    uv run --extra deberta python scripts/unseen_model_eval.py artifacts/full --ledger artifacts/generation.sqlite3
"""
import argparse
import json
import os
import pickle
import random
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paragraph_provenance.assessment import DecisionSettings, calibrate, decide  # noqa: E402
from paragraph_provenance.batch_generation import BatchGenerator  # noqa: E402
from paragraph_provenance.dataset import (  # noqa: E402
    DatasetConfig, FrozenDataset, _paragraphs_and_requests, _rejection_reason,
)
from paragraph_provenance.ellipse import read_ellipse  # noqa: E402
from paragraph_provenance.generation import GeneratedText, GenerationRequest  # noqa: E402
from paragraph_provenance.generation_config import GenerationConfig  # noqa: E402
from paragraph_provenance.icnale import read_icnale  # noqa: E402
from paragraph_provenance.pelic import read_pelic  # noqa: E402
from paragraph_provenance.persuade import read_persuade  # noqa: E402
from paragraph_provenance.text import normalize  # noqa: E402

READERS = {"ICNALE": read_icnale, "ELLIPSE": read_ellipse, "PERSUADE": read_persuade, "PELIC": read_pelic}
OPERATING_POINT = "95% upper bound <= 1%, min 25 words"
BAND_POINT = "length bands (ticket 38)"
BANDS = ((0, 25, "under 25"), (25, 50, "25-49"), (50, 100, "50-99"), (100, 10**9, "100+"))
SUFFIX = "unseen-eval"


def load_env_override(path: Path) -> None:
    """Load API keys from .env over any machine-wide values, which belong to another account."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and not key.lstrip().startswith("#"):
            os.environ[key.strip()] = value.strip().strip('"').strip("'")


def band(words: int) -> str:
    return next(label for low, high, label in BANDS if low <= words < high)


def sample_triplets(dataset: FrozenDataset, count: int, seed: int) -> list[dict]:
    frozen_slice = set(dataset.test_slices.get("unseen-model", ()))
    candidates = sorted(
        (row for row in dataset.paragraphs_for("test")
         if row["source"] == "Human" and row["triplet_id"] and row["paragraph_id"] not in frozen_slice),
        key=lambda row: row["paragraph_id"],
    )
    return random.Random(seed).sample(candidates, min(count, len(candidates)))


def held_out_requests(
    generator: BatchGenerator, dataset: FrozenDataset, humans: Sequence[dict],
) -> list[GenerationRequest]:
    wanted = {row["triplet_id"] for row in humans}
    essays = {(row["metadata"]["corpus"], row["metadata"]["essay_id"]) for row in humans}
    documents = [
        document
        for corpus in sorted({corpus for corpus, _ in essays})
        for document in READERS[corpus]()
        if (document.metadata["corpus"], document.metadata["essay_id"]) in essays
    ]
    _, requests = _paragraphs_and_requests(documents, DatasetConfig(Path(".")))
    prepared = []
    for request in requests:
        if request.writing_context.context_id not in wanted:
            continue
        request = generator.assign(request, held_out=True)
        prepared.append(replace(request, request_id=f"{request.request_id}:{SUFFIX}"))
    if {r.writing_context.context_id for r in prepared} != wanted:
        raise SystemExit("Some sampled triplets could not be rebuilt from the corpora.")
    return prepared


def summarize(rows: Sequence[dict]) -> dict:
    """AI recall (an AI Verdict of either family), Verdict counts and family accuracy."""
    flagged = [r for r in rows if r["verdict"] in ("Claude", "ChatGPT")]
    return {
        "n": len(rows), "recall": round(len(flagged) / len(rows), 4),
        "verdicts": dict(Counter(r["verdict"] for r in rows)),
        "family_correct": round(sum(r["verdict"] == r["source"] for r in flagged) / len(flagged), 4)
        if flagged else None,
    }


def report(rows: list[dict]) -> dict:
    groups = {
        "all": rows,
        **{f"model {m}": [r for r in rows if r["model"] == m] for m in sorted({r["model"] for r in rows})},
        **{f"source {s}": [r for r in rows if r["source"] == s] for s in ("Claude", "ChatGPT")},
        **{f"length {b}": [r for r in rows if band(r["words"]) == b] for _, _, b in BANDS},
        "ICNALE": [r for r in rows if r["corpus"] == "ICNALE"],
        "not ICNALE": [r for r in rows if r["corpus"] != "ICNALE"],
    }
    return {group: summarize(members) for group, members in groups.items() if members}


def verdicts(scorer, items: Sequence[dict], settings: DecisionSettings, name: str) -> list[dict]:
    scores = scorer.score([i["text"] for i in items]) if items else []
    rows = []
    for item, score in zip(items, scores, strict=True):
        verdict, confidence, _ = decide(item["text"], score, settings)
        p = calibrate(score.p_ai, settings.temperature)
        item[f"{name}_p_ai"], item[f"{name}_verdict"] = p, verdict
        rows.append({**item, "verdict": verdict})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--triplets", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--generation-seed", type=int, default=42, help="The full run's GenerationConfig seed.")
    parser.add_argument("--opus-thinking-tokens", type=int, default=4096)
    parser.add_argument("--submit", action="store_true", help="Spend money: generate, then score.")
    args = parser.parse_args()

    dataset = FrozenDataset.load(args.output_dir)
    config = GenerationConfig(seed=args.generation_seed)
    if dataset.config.get("generation", {}).get("seed") != config.seed:
        raise SystemExit("--generation-seed does not match the frozen dataset's generation seed.")
    load_env_override(Path(".env"))
    generator = BatchGenerator(config, ledger_path=args.ledger,
                               extra_output_tokens={config.claude_held_out: args.opus_thinking_tokens})
    humans = sample_triplets(dataset, args.triplets, args.seed)
    requests = held_out_requests(generator, dataset, humans)
    print(f"{len(humans)} test triplets, {len(requests)} requests: "
          f"{dict(Counter(r.model for r in requests))}", flush=True)
    print(f"Reserved before submitting: US${generator.estimate_cost(requests):.4f}", flush=True)
    if not args.submit:
        return

    outcomes = generator.generate(requests)
    human_text = {row["triplet_id"]: row["text"] for row in humans}
    human_row = {row["triplet_id"]: row for row in humans}
    sign_off = DatasetConfig(Path(".")).sign_off_pattern
    generated, manifest = [], []
    for request in requests:
        outcome = outcomes[request.request_id]
        context_id = request.writing_context.context_id
        if isinstance(outcome, GeneratedText):
            text = normalize(re.sub(sign_off, "", outcome.text))
            reason = _rejection_reason(text, human_text[context_id], request.target_length, DatasetConfig(Path(".")))
        else:
            text, reason = "", f"generation_failed: {outcome.reason}"
        manifest.append({"request_id": request.request_id, "model": request.model,
                         "prompt_style": request.prompt_style, "reason": reason,
                         "cost_usd": outcome.cost_usd})
        if reason == "accepted":
            generated.append({
                "triplet_id": context_id, "source": request.source, "model": request.model,
                "corpus": human_row[context_id]["metadata"]["corpus"],
                "words": len(text.split()), "text": text,
            })

    # The same triplets' counterparts from the training models, as a paired baseline.
    sampled = set(human_text)
    seen = [
        {"triplet_id": row["triplet_id"], "source": row["source"], "model": "training models",
         "corpus": row["metadata"]["corpus"], "words": len(row["text"].split()), "text": row["text"]}
        for row in dataset.paragraphs_for("test") if row["source"] != "Human" and row["triplet_id"] in sampled
    ]

    from paragraph_provenance.deberta import DebertaScorer

    comparison = json.loads((args.output_dir / "scorer-comparison.json").read_text(encoding="utf-8"))
    with (args.output_dir / "models.pkl").open("rb") as file:
        tfidf = pickle.load(file)["scorers"]["tfidf"]
    scorers = {"tfidf": tfidf, "deberta": DebertaScorer.load(args.output_dir / "deberta")}
    results = {}
    for name, scorer in scorers.items():
        fitted = comparison["results"][name]
        point = fitted["operating_points"][OPERATING_POINT]
        # The ticket 14 operating point, with no Inconclusive band, so recall is comparable; and
        # the length-band settings of ticket 38, with the low-confidence band, as the tool runs.
        points = {
            OPERATING_POINT: DecisionSettings(ai_threshold=point["threshold"], temperature=fitted["temperature"],
                                              minimum_words=point["minimum_words"]),
        }
        if "band_settings" in fitted:
            points[BAND_POINT] = DecisionSettings(**fitted["band_settings"])
        results[name] = {
            label: {
                "settings": asdict(settings),
                "unseen models": report(verdicts(scorer, generated, settings, name)),
                "training models, same triplets": report(verdicts(scorer, seen, settings, name)),
            }
            for label, settings in points.items()
        }

    payload = {
        "dataset_hash": dataset.input_hash, "operating_point": OPERATING_POINT,
        "sample": {"triplets": len(humans), "seed": args.seed,
                   "opus_thinking_tokens": args.opus_thinking_tokens},
        "generation": {"reasons": dict(Counter(f"{m['model']}: {m['reason']}" for m in manifest)),
                       "cost_usd": sum(m["cost_usd"] or 0 for m in manifest)},
        "results": results, "manifest": manifest, "paragraphs": generated,
    }
    out = args.output_dir / "unseen-model-eval.json"
    out.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("sample", "generation", "results")}, indent=2, default=str))


if __name__ == "__main__":
    main()
