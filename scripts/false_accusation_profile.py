"""Profile the held-out Known-human writers a Scorer falsely accuses at its operating point.

At the ticket 14 operating point DeBERTa accused 1.78% of native writers (mostly PERSUADE) and
0.53% of L2 writers. This script rescores the same held-out pool as `compare_scorers.py`, using
the temperature and threshold saved in `scorer-comparison.json`, and asks what the accused
Paragraphs share:

- accusation rates by corpus, cohort, prompt, proficiency and length band, over both pool halves;
- register features of accused Paragraphs against unaccused native ones and the test split's
  Human and AI Paragraphs, to test the "polished prose looks like AI" explanation;
- the accused Paragraphs themselves, saved for reading.

    uv run --extra deberta python scripts/false_accusation_profile.py artifacts/full
"""
import argparse
import json
import statistics
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_scorers import band, human_pool, p_ai  # noqa: E402

from paragraph_provenance.dataset import FrozenDataset  # noqa: E402
from paragraph_provenance.text import register_features  # noqa: E402

OPERATING_POINT = "95% upper bound <= 1%, min 25 words"
FEATURES = ("mean_sentence_length", "sentence_length_variance", "type_token_ratio",
            "function_word_ratio", "characters_per_word", "automated_readability_index")
EXTRA = {
    "commas_per_100_words": lambda text: 100 * text.count(",") / max(1, len(text.split())),
    "words": lambda text: len(text.split()),
}


def rates(items: Sequence[dict], key: Callable[[dict], object], threshold: float) -> dict:
    """Writer-level and Paragraph-level accusation rates per group, largest groups first."""
    writers: dict[object, dict[tuple, float]] = defaultdict(lambda: defaultdict(float))
    paragraphs: dict[object, list[bool]] = defaultdict(list)
    for item in items:
        group = key(item)
        writers[group][item["writer"]] = max(writers[group][item["writer"]], item["p"])
        paragraphs[group].append(item["p"] >= threshold)
    out = {}
    for group in sorted(writers, key=lambda g: -len(writers[g])):
        worst = writers[group].values()
        accused = sum(p >= threshold for p in worst)
        out[str(group)] = {"writers": len(worst), "accused": accused,
                           "writer_rate": round(accused / len(worst), 4),
                           "paragraph_rate": round(sum(paragraphs[group]) / len(paragraphs[group]), 4)}
    return out


def profile(texts: Sequence[str]) -> dict:
    if not texts:
        return {"n": 0}
    rows = [register_features(t) | {name: f(t) for name, f in EXTRA.items()} for t in texts]
    return {"n": len(texts)} | {name: round(statistics.median(r[name] for r in rows), 3)
                                for name in (*FEATURES, *EXTRA)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--scorer", choices=("deberta", "tfidf"), default="deberta")
    parser.add_argument("--pool-cap", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    dataset = FrozenDataset.load(args.output_dir)
    comparison = json.loads((args.output_dir / "scorer-comparison.json").read_text(encoding="utf-8"))
    if comparison["dataset_hash"] != dataset.input_hash:
        raise SystemExit("scorer-comparison.json belongs to another dataset.")
    fitted = comparison["results"][args.scorer]
    point = fitted["operating_points"][OPERATING_POINT]
    temperature, threshold, minimum = fitted["temperature"], point["threshold"], point["minimum_words"]

    if args.scorer == "deberta":
        from paragraph_provenance.deberta import DebertaScorer
        scorer = DebertaScorer.load(args.output_dir / "deberta")
    else:
        import pickle
        with (args.output_dir / "models.pkl").open("rb") as file:
            scorer = pickle.load(file)["scorers"]["tfidf"]

    pool = [i for i in human_pool(dataset, args.pool_cap, args.seed) if i["words"] >= minimum]
    for item, p in zip(pool, p_ai(scorer, [i["text"] for i in pool], temperature), strict=True):
        item["p"] = p
    test = [r for r in dataset.paragraphs_for("test") if len(r["text"].split()) >= minimum]
    test_p = p_ai(scorer, [r["text"] for r in test], temperature)

    accused = [i for i in pool if i["p"] >= threshold]
    native = [i for i in pool if i["cohort"] == "native"]
    persuade_native = [i for i in native if i["corpus"] == "PERSUADE"]
    payload = {
        "dataset_hash": dataset.input_hash, "scorer": args.scorer, "threshold": threshold,
        "temperature": temperature, "minimum_words": minimum,
        "pool": {"paragraphs": len(pool), "writers": len({i["writer"] for i in pool})},
        "rates": {
            "corpus x cohort": rates(pool, lambda i: f"{i['corpus']} {i['cohort']}", threshold),
            "length band": rates(pool, lambda i: band(i["words"]), threshold),
            "PERSUADE native, by prompt": rates(persuade_native, lambda i: i["prompt"], threshold),
            "PERSUADE native, prompt in train": rates(persuade_native, lambda i: i["prompt_in_train"], threshold),
            "PERSUADE native, length band": rates(persuade_native, lambda i: band(i["words"]), threshold),
            "PERSUADE L2, by prompt": rates([i for i in pool if i["corpus"] == "PERSUADE" and i["cohort"] == "L2"],
                                            lambda i: i["prompt"], threshold),
            "by proficiency": rates(pool, lambda i: i["proficiency"], threshold),
        },
        "register medians": {
            "accused native": profile([i["text"] for i in accused if i["cohort"] == "native"]),
            "accused L2": profile([i["text"] for i in accused if i["cohort"] == "L2"]),
            "unaccused PERSUADE native": profile([i["text"] for i in persuade_native if i["p"] < threshold]),
            "unaccused PERSUADE L2": profile([i["text"] for i in pool if i["corpus"] == "PERSUADE"
                                              and i["cohort"] == "L2" and i["p"] < threshold]),
            "test Human": profile([r["text"] for r in test if r["source"] == "Human"]),
            "test AI": profile([r["text"] for r in test if r["source"] != "Human"]),
            "test AI caught": profile([r["text"] for r, p in zip(test, test_p, strict=True)
                                       if r["source"] != "Human" and p >= threshold]),
            "test AI missed": profile([r["text"] for r, p in zip(test, test_p, strict=True)
                                       if r["source"] != "Human" and p < threshold]),
        },
        "accused paragraphs": sorted(
            ({k: i[k] for k in ("corpus", "cohort", "prompt", "proficiency", "words", "p", "half", "text")}
             | {"writer": list(i["writer"])} for i in accused),
            key=lambda i: -i["p"],
        ),
    }
    out = args.output_dir / f"false-accusations-{args.scorer}.json"
    out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "accused paragraphs"}, indent=2))
    print(f"{len(accused)} accused Paragraphs saved to {out}")


if __name__ == "__main__":
    main()
