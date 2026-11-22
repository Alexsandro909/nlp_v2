import argparse
import json
import pickle
import random
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from pathlib import Path

from .assessment import DecisionSettings
from .batch_generation import BatchGenerator
from .confounds import train_confounds
from .corpus import RAW_CORPORA, KnownHumanDocument
from .dataset import DatasetConfig, build_dataset
from .ellipse import read_ellipse
from .evaluation import evaluate
from .generation import Generator
from .generation_config import GenerationConfig
from .generation_ledger import InvalidLedger, connect
from .icnale import read_icnale
from .pelic import read_pelic
from .persuade import read_persuade
from .pilot_rules import PilotGateConfig
from .splits import EVAL_SLICES, SPLITS, EvalSet
from .text import prepare_blocks
from .tfidf import train_tfidf


_READERS = {
    "pelic": read_pelic, "ellipse": read_ellipse, "persuade": read_persuade, "icnale": read_icnale,
}
_DEFAULT_HELD_OUT_MODEL_TRIPLETS = 33


def _select_documents(
    documents: Iterable[KnownHumanDocument], target: int, seed: int,
) -> list[KnownHumanDocument]:
    """Sample whole Documents round-robin across corpus and cohort strata."""
    strata: dict[tuple[str, str, bool], list[KnownHumanDocument]] = defaultdict(list)
    for document in documents:
        metadata = document.metadata
        strata[metadata["corpus"], metadata["role"], bool(metadata["native_control_group"])].append(document)

    rng = random.Random(seed)
    active = deque()
    for key in sorted(strata):
        members = sorted(strata[key], key=lambda doc: doc.metadata["essay_id"])
        rng.shuffle(members)
        active.append(members)

    selected = []
    remaining = target
    while active and remaining:
        members = active.popleft()
        document = members.pop()
        count = sum(not block.not_assessed for block, _ in prepare_blocks(document.text))
        if 0 < count <= remaining:
            selected.append(document)
            remaining -= count
        if members:
            active.append(members)
    return selected


def main(argv: Sequence[str] | None = None, *, generator: Generator | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the pilot and report its pre-registered gate.")
    parser.add_argument("--ledger", type=Path, required=generator is None, help="Initialized shared Batch ledger.")
    parser.add_argument("--corpora-root", type=Path, default=RAW_CORPORA)
    parser.add_argument("--corpus", choices=tuple(_READERS), action="append", help="Repeat to select corpora.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/pilot"))
    # About 60% of candidates end as complete triplets after split exclusions and rejection.
    parser.add_argument("--target-triplets", type=int, default=500, help="Cap on candidates before rejection.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-set", choices=(*SPLITS, *EVAL_SLICES), action="append",
                        help="Also report metrics for this named split or slice.")
    parser.add_argument("--held-out-corpus", choices=tuple(_READERS),
                        help="Reserve this selected corpus for the unseen-corpus slice.")
    parser.add_argument("--held-out-discipline",
                        help="Reserve a labelled discipline; the built-in readers lack discipline labels.")
    parser.add_argument("--held-out-model-triplets", type=int,
                        help="Reserve this many test triplets for the held-out model pair. "
                             "Defaults to 33 with --eval-set unseen-model.")
    parser.add_argument("--candidates-per-request", type=int, default=1,
                        help="Generate this many candidates per counterpart and keep the one closest "
                             "in register to its Human Paragraph.")
    args = parser.parse_args(argv)
    if args.target_triplets < 1:
        parser.error("--target-triplets must be positive")
    if args.candidates_per_request < 1:
        parser.error("--candidates-per-request must be positive")
    roots = {name: args.corpora_root / name for name in dict.fromkeys(args.corpus or _READERS)}
    requested: tuple[EvalSet, ...] = tuple(dict.fromkeys(args.eval_set or ()))
    if args.held_out_corpus is None and "unseen-corpus" in requested:
        parser.error("--eval-set unseen-corpus requires --held-out-corpus.")
    if args.held_out_corpus is not None and args.held_out_corpus not in roots:
        parser.error("--held-out-corpus must be among the selected corpora.")
    if args.held_out_discipline is None and "unseen-discipline" in requested:
        parser.error("--eval-set unseen-discipline requires --held-out-discipline and labelled "
                     "input. The built-in readers lack discipline labels.")
    model_count = args.held_out_model_triplets
    if model_count is None:
        model_count = _DEFAULT_HELD_OUT_MODEL_TRIPLETS if "unseen-model" in requested else 0
    if model_count < 0 or (model_count == 0 and "unseen-model" in requested):
        parser.error("--held-out-model-triplets must be positive when requesting unseen-model "
                     "and cannot be negative.")
    for root in roots.values():
        if not root.is_dir():
            parser.error(f"Corpus root is not a directory: {root}")
    try:
        if generator is None:
            generator = BatchGenerator(GenerationConfig(seed=args.seed), ledger_path=args.ledger)
        elif args.ledger is not None:
            with connect(args.ledger):
                pass
    except InvalidLedger as error:
        parser.error(str(error))

    documents = (
        document
        for name, root in roots.items()
        for document in _READERS[name](root=root)
    )
    try:
        selected = _select_documents(documents, args.target_triplets, args.seed)
        if not selected:
            parser.error("No assessable Documents fit the candidate triplet limit.")
        if args.held_out_discipline is not None and not any(
            doc.metadata["discipline"] == args.held_out_discipline for doc in selected
        ):
            parser.error(f"No selected Documents have discipline {args.held_out_discipline!r}. "
                         "The built-in readers lack discipline labels.")
        held_out_corpus = None
        if args.held_out_corpus is not None:
            held_out_corpus = next(
                (doc.metadata["corpus"] for doc in selected
                 if doc.metadata["corpus"].casefold() == args.held_out_corpus), None,
            )
            if held_out_corpus is None:
                parser.error("No Documents from --held-out-corpus fit the candidate triplet limit.")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        config = DatasetConfig(
            args.output_dir, held_out_corpus=held_out_corpus,
            held_out_discipline=args.held_out_discipline, held_out_model_triplets=model_count,
            candidates_per_request=args.candidates_per_request,
        )
        dataset = build_dataset(
            (selected,), generator, config,
            required_eval_sets=tuple(dict.fromkeys(("train", "test", *requested))),
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    confounds = train_confounds(dataset)
    tfidf = train_tfidf(dataset)
    gate = PilotGateConfig()
    settings = DecisionSettings()
    sets: list[EvalSet] = [
        name for name in (*SPLITS, *dataset.test_slices)
        if dataset.paragraphs_for(name)
    ]
    eval_sets = tuple(dict.fromkeys([*sets, gate.evaluation_set, *requested]))
    report = evaluate(
        tfidf, dataset, eval_sets, settings, confounds=confounds, gate=gate,
    )
    assert report.pilot_gate is not None
    metadata = {
        "dataset_hash": dataset.input_hash,
        "decision_settings": asdict(settings),
        "gate_config": asdict(gate),
        "sampling": {"seed": args.seed, "target_candidate_triplets": args.target_triplets},
    }
    with (args.output_dir / "models.pkl").open("wb") as file:
        pickle.dump({**metadata, "scorers": {**confounds, "tfidf": tfidf}}, file)

    payload = {
        **metadata,
        "passed": all(rule.passed for rule in report.pilot_gate.values()),
        "evaluation": asdict(report),
    }
    output = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    (args.output_dir / "gate-report.json").write_text(output, encoding="utf-8")
    print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
