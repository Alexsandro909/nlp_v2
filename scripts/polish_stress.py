"""The AI-polished Stress-test set: what Verdict does "fix my grammar" text get? (ticket 16)

Samples held-out Known-human Paragraphs from the report half of the `compare_scorers.py` pool
(writers never in the dataset, nor used to tune thresholds), stratified to favour L2 writers.
Each is sent to both AI Sources with a plain "fix the grammar" request on the training-model
pool. Polished text passing the meta-text and length rules is scored, with the unpolished
originals as the baseline. Verdicts use each Scorer's saved length-band settings (ticket 38).
Without --submit the script only prints the cost estimate.

    uv run --extra deberta python scripts/polish_stress.py artifacts/full --ledger artifacts/generation.sqlite3
"""
import argparse
import difflib
import json
import pickle
import random
import statistics
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_scorers import human_pool  # noqa: E402
from unseen_model_eval import load_env_override  # noqa: E402

from paragraph_provenance.assessment import DecisionSettings  # noqa: E402
from paragraph_provenance.batch_generation import BatchGenerator  # noqa: E402
from paragraph_provenance.dataset import FrozenDataset  # noqa: E402
from paragraph_provenance.evaluation import evaluate_stress  # noqa: E402
from paragraph_provenance.generation import GeneratedText  # noqa: E402
from paragraph_provenance.generation_config import GenerationConfig  # noqa: E402
from paragraph_provenance.stress import (  # noqa: E402
    POLISH_SET, StressSource, accept_polished, polish_requests, require_held_out,
)

# Paragraphs per (corpus, cohort): 65 L2 and 35 native.
STRATA = {("ICNALE", "L2"): 25, ("ELLIPSE", "L2"): 25, ("PELIC", "L2"): 15, ("PERSUADE", "native"): 35}
WORDS = (30, 200)


def sample_sources(dataset: FrozenDataset, seed: int) -> list[StressSource]:
    pool = [i for i in human_pool(dataset, 1500, 0)
            if i["half"] == "report" and WORDS[0] <= i["words"] <= WORDS[1]]
    rng = random.Random(seed)
    sources = []
    for (corpus, cohort), count in STRATA.items():
        candidates = sorted((i for i in pool if i["corpus"] == corpus and i["cohort"] == cohort),
                            key=lambda i: (i["essay_id"], i["position"]))
        by_writer: dict = {}
        for item in rng.sample(candidates, len(candidates)):
            by_writer.setdefault(item["writer"], item)  # One Paragraph per writer.
        for item in list(by_writer.values())[:count]:
            sources.append(StressSource(f"{corpus}:{item['essay_id']}:{item['position']}", item["text"],
                                        corpus, item["essay_id"], item["writer"], cohort))
    return sources


def changed_share(original: str, polished: str) -> float:
    """Share of words not kept in place, from a word-level diff."""
    matcher = difflib.SequenceMatcher(a=original.split(), b=polished.split(), autojunk=False)
    return 1 - matcher.ratio()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--generation-seed", type=int, default=42)
    parser.add_argument("--submit", action="store_true", help="Spend money: generate, then score.")
    args = parser.parse_args()

    load_env_override(Path(".env"))
    dataset = FrozenDataset.load(args.output_dir)
    sources = sample_sources(dataset, args.seed)
    require_held_out(dataset, sources)
    config = GenerationConfig(seed=args.generation_seed)
    generator = BatchGenerator(config, ledger_path=args.ledger)
    requests = polish_requests(config, sources)
    print(f"{len(sources)} Paragraphs ({dict(Counter(s.cohort for s in sources))}), {len(requests)} requests: "
          f"{dict(Counter(r.model for r in requests))}", flush=True)
    print(f"Reserved before submitting: US${generator.estimate_cost(requests):.4f}", flush=True)
    if not args.submit:
        return

    outcomes = generator.generate(requests)
    by_context = {f"stress-{POLISH_SET}:{s.paragraph_id}": s for s in sources}
    items = [{"text": s.text, "set": "original", "cohort": s.cohort, "corpus": s.corpus,
              "paragraph_id": s.paragraph_id} for s in sources]
    manifest = []
    for request in requests:
        original = by_context[request.writing_context.context_id]
        outcome = outcomes[request.request_id]
        if isinstance(outcome, GeneratedText):
            text, reason = accept_polished(outcome.text, original.text)
        else:
            text, reason = "", f"generation_failed: {outcome.reason}"
        manifest.append({"request_id": request.request_id, "model": request.model, "source": request.source,
                         "reason": reason, "cost_usd": outcome.cost_usd})
        if reason == "accepted":
            items.append({"text": text, "set": POLISH_SET, "cohort": original.cohort, "corpus": original.corpus,
                          "paragraph_id": original.paragraph_id, "source": request.source,
                          "model": request.model, "changed_share": changed_share(original.text, text)})

    from paragraph_provenance.deberta import DebertaScorer

    comparison = json.loads((args.output_dir / "scorer-comparison.json").read_text(encoding="utf-8"))
    with (args.output_dir / "models.pkl").open("rb") as file:
        tfidf = pickle.load(file)["scorers"]["tfidf"]
    scorers = {"deberta": DebertaScorer.load(args.output_dir / "deberta"), "tfidf": tfidf}
    results = {}
    for name, scorer in scorers.items():
        settings = DecisionSettings(**comparison["results"][name]["band_settings"])
        by_family = [dict(i, set=f"{i['set']} by {i['source']}") for i in items if i["set"] == POLISH_SET]
        results[name] = {
            "settings": asdict(settings),
            **{k: asdict(v) for k, v in evaluate_stress(scorer, items, settings).items()},
            **{k: asdict(v) for k, v in evaluate_stress(scorer, by_family, settings).items() if " " in k
               and k.count(" ") == 2},
        }
    polished = [i for i in items if i["set"] == POLISH_SET]
    payload = {
        "dataset_hash": dataset.input_hash, "seed": args.seed,
        "generation": {"reasons": dict(Counter(f"{m['model']}: {m['reason']}" for m in manifest)),
                       "cost_usd": sum(m["cost_usd"] or 0 for m in manifest)},
        "changed_share_median": {
            cohort: statistics.median(i["changed_share"] for i in polished if i["cohort"] == cohort)
            for cohort in sorted({i["cohort"] for i in polished})
        },
        "results": results, "manifest": manifest, "paragraphs": items,
    }
    out = args.output_dir / "stress-polish.json"
    out.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("generation", "changed_share_median", "results")}, indent=2))


if __name__ == "__main__":
    main()
