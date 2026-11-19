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
from .text import prepare_blocks
from .tfidf import train_tfidf


_READERS = {
    "pelic": read_pelic, "ellipse": read_ellipse, "persuade": read_persuade, "icnale": read_icnale,
}
_EVAL_SETS = ("train", "validation", "test", "eval-only", "unseen-corpus",
              "unseen-discipline", "unseen-model")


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
    parser.add_argument("--target-triplets", type=int, default=300, help="Cap on candidates before rejection.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-set", choices=_EVAL_SETS, action="append",
                        help="Also report metrics for this named split or slice.")
    args = parser.parse_args(argv)
    if args.target_triplets < 1:
        parser.error("--target-triplets must be positive")
    roots = {name: args.corpora_root / name for name in dict.fromkeys(args.corpus or _READERS)}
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
        args.output_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    dataset = build_dataset((selected,), generator, DatasetConfig(args.output_dir))

    confounds = train_confounds(dataset)
    tfidf = train_tfidf(dataset)
    gate = PilotGateConfig()
    settings = DecisionSettings()
    sets = [
        name for name in ("train", "validation", *getattr(dataset, "test_slices", {}))
        if dataset.paragraphs_for(name)
    ]
    eval_sets = tuple(dict.fromkeys([*sets, gate.evaluation_set, *(args.eval_set or ())]))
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
