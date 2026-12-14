"""Spliced-document results by k for the full run's Scorers (ticket 12).

Builds Spliced documents from the test split's eligible essays and reports Paragraph- and
Document-level results by k with each Scorer's saved length-band settings (ticket 38). It also
builds Spliced documents from the unseen-model set of ticket 16 (`unseen-model-eval.json`): each
essay with sampled triplets gets those Paragraphs replaced by the Opus 5.5 or gpt-6-sol text, so
Stage 2 pooling is measured on models never seen in training. Several strong-disagreement
thresholds are compared, since on single-Source Documents every override is a family error.

    uv run --extra deberta python scripts/spliced_eval.py artifacts/full
"""
import argparse
import json
import pickle
import sys
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paragraph_provenance.assessment import DecisionSettings, _log_odds, decide  # noqa: E402
from paragraph_provenance.dataset import FrozenDataset  # noqa: E402
from paragraph_provenance.evaluation import evaluate_spliced  # noqa: E402
from paragraph_provenance.spliced import (  # noqa: E402
    SplicedBlock, SplicedDocument, build_spliced_documents, eligible_essays,
)

DISAGREEMENT = (0.95, 0.99, 1.0)


def unseen_documents(dataset: FrozenDataset, generated: list[dict]) -> list[SplicedDocument]:
    """Essays with their unseen-model Paragraphs swapped in, one Document per AI Source."""
    replacements: dict[tuple, dict[str, str]] = defaultdict(dict)
    for item in generated:
        corpus, essay, _ = item["triplet_id"].rsplit(":", 2)
        replacements[corpus, essay, item["source"]][item["triplet_id"]] = item["text"]
    documents = []
    for essay, rows in sorted(eligible_essays(dataset, exclude=(), allow_gaps=True).items()):
        humans = [r for r in rows if r["source"] == "Human"]
        n = sum(not r["not_assessed"] for r in humans)
        for source in ("Claude", "ChatGPT"):
            swap = replacements.get((*essay, source), {})
            if not swap:
                continue
            blocks = tuple(
                SplicedBlock(r["text"], None) if r["not_assessed"]
                else SplicedBlock(swap[r["triplet_id"]], source) if r["triplet_id"] in swap
                else SplicedBlock(r["text"], "Human")
                for r in humans
            )
            documents.append(SplicedDocument(f"{essay[0]}:{essay[1]}:{source}:unseen", essay, source,
                                             len(swap), n, blocks, humans[0]["metadata"]))
    return documents


def pooled_family(scorer, generated: list[dict], settings: DecisionSettings, seed: int,
                  sizes=(1, 2, 3, 5), draws: int = 2000) -> dict:
    """Stage 2 family accuracy for m AI-flagged unseen-model Paragraphs of one model pooled.

    Few real essays hold several unseen-model Paragraphs, so this pools random same-model groups
    to show how family accuracy grows with the number of AI-flagged Paragraphs in a Document.
    """
    scores = scorer.score([g["text"] for g in generated])
    by_source: dict[str, list[float]] = defaultdict(list)
    for item, score in zip(generated, scores, strict=True):
        if decide(item["text"], score, settings)[0] in ("Claude", "ChatGPT"):
            by_source[item["source"]].append(_log_odds(score.p_claude_given_ai))
    rng = Random(seed)
    result = {}
    for m in sizes:
        hits = total = 0
        for source, values in sorted(by_source.items()):
            for _ in range(draws):
                average = sum(rng.sample(values, m)) / m
                hits += ("Claude" if average >= 0 else "ChatGPT") == source
                total += 1
        result[f"m={m}"] = hits / total
    return result | {"flagged": {source: len(values) for source, values in by_source.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from paragraph_provenance.deberta import DebertaScorer

    dataset = FrozenDataset.load(args.output_dir)
    comparison = json.loads((args.output_dir / "scorer-comparison.json").read_text(encoding="utf-8"))
    with (args.output_dir / "models.pkl").open("rb") as file:
        tfidf = pickle.load(file)["scorers"]["tfidf"]
    scorers = {"deberta": DebertaScorer.load(args.output_dir / "deberta"), "tfidf": tfidf}

    spliced = build_spliced_documents(dataset, seed=args.seed)
    gapped = build_spliced_documents(dataset, seed=args.seed, allow_gaps=True)
    unseen_path = args.output_dir / "unseen-model-eval.json"
    generated = json.loads(unseen_path.read_text(encoding="utf-8"))["paragraphs"] if unseen_path.exists() else []
    unseen = unseen_documents(dataset, generated)
    print(f"{len(spliced)} Spliced documents from {len({d.essay for d in spliced})} test essays "
          f"({len(gapped)} from {len({d.essay for d in gapped})} with gaps allowed); "
          f"{len(unseen)} unseen-model Documents", flush=True)

    results = {}
    for name, scorer in scorers.items():
        base = DecisionSettings(**comparison["results"][name]["band_settings"])
        results[name] = {"settings": asdict(base)}
        for value in DISAGREEMENT:
            settings = replace(base, strong_disagreement=value)
            label = f"strong disagreement {value}"
            results[name][label] = {
                "test split": {k: asdict(v) for k, v in evaluate_spliced(scorer, spliced, settings).items()},
                "test split, gaps allowed": {k: asdict(v) for k, v in evaluate_spliced(scorer, gapped, settings).items()},
                **({"unseen models": {k: asdict(v) for k, v in evaluate_spliced(scorer, unseen, settings).items()
                                      if not k.startswith("k=")}} if unseen else {}),
            }
        if generated:
            results[name]["pooled family, unseen models"] = pooled_family(scorer, generated, base, args.seed)
    payload = {
        "dataset_hash": dataset.input_hash, "seed": args.seed,
        "documents": {"test split": len(spliced), "essays": len({d.essay for d in spliced}),
                      "test split, gaps allowed": len(gapped),
                      "essays, gaps allowed": len({d.essay for d in gapped}),
                      "unseen models": len(unseen)},
        "results": results,
    }
    out = args.output_dir / "spliced-eval.json"
    out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
