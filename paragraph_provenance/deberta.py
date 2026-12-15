"""DeBERTa-v3-base Scorer (ticket 10).

Fine-tuned on single normalized Paragraphs, never their neighbours, as a three-way Human, Claude,
ChatGPT classifier. The epoch with the best validation macro-F1 is kept, as TF-IDF keeps the C
with the best validation macro-F1. Needs the optional `deberta` extra: `uv sync --extra deberta`.

Memory: at the default 512 tokens, batch 8 with 2 accumulation steps and bf16 autocast, training
peaks well inside a 12 GB laptop GPU (the measured peak is saved in `training.json`).

Transformers 5 queries the Hugging Face Hub for kernels on every `model.train()` call, which can
hit its rate limit mid-run. Once the weights are cached, train with `HF_HUB_OFFLINE=1`.
"""
import json
import platform
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from torch.nn.functional import cross_entropy, softmax
from transformers import (
    AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup,
)

from .assessment import DecisionSettings
from .dataset import FrozenDataset
from .evaluation import evaluate
from .generation import SOURCES
from .scoring import ParagraphScore, source_scores


TRAINING_FILE = "training.json"


@dataclass(frozen=True)
class DebertaSettings:
    model_name: str = "microsoft/deberta-v3-base"
    max_length: int = 512
    batch_size: int = 8
    accumulation_steps: int = 2
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    epochs: int = 8
    seed: int = 42
    bf16: bool = True
    # Smoke tests replace the pretrained encoder with a tiny, randomly initialized one of the
    # same architecture, keeping the real tokenizer. Empty means use the pretrained weights.
    config_overrides: dict[str, Any] = field(default_factory=dict)
    device: str | None = None  # None: CUDA when available, else CPU.


def _device(settings: DebertaSettings) -> torch.device:
    return torch.device(settings.device or ("cuda" if torch.cuda.is_available() else "cpu"))


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _autocast(device: torch.device, bf16: bool):
    enabled = bf16 and device.type == "cuda"
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled)


class DebertaScorer:
    def __init__(self, model, tokenizer, max_length: int, *, bf16: bool = True, batch_size: int = 32):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.bf16 = bf16
        self.batch_size = batch_size
        self.labels = tuple(model.config.id2label[i] for i in range(model.config.num_labels))

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def probabilities(self, paragraphs: Sequence[str]) -> np.ndarray:
        """Class probabilities per Paragraph, in `self.labels` order."""
        result = np.zeros((len(paragraphs), len(self.labels)))
        # Batch similar lengths together to waste less padding.
        order = sorted(range(len(paragraphs)), key=lambda i: len(paragraphs[i]))
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                chunk = order[start:start + self.batch_size]
                encoded = self.tokenizer(
                    [paragraphs[i] for i in chunk], truncation=True, max_length=self.max_length,
                    padding=True, return_tensors="pt",
                ).to(self.device)
                with _autocast(self.device, self.bf16):
                    logits = self.model(**encoded).logits
                result[chunk] = softmax(logits.float(), dim=-1).cpu().numpy()
        return result

    def score(self, paragraphs: Sequence[str]) -> Sequence[ParagraphScore]:
        if not paragraphs:
            return ()
        return source_scores(self.labels, self.probabilities(paragraphs))

    def save(self, model_dir: Path, record: dict[str, Any]) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(model_dir)
        self.tokenizer.save_pretrained(model_dir)
        text = json.dumps(record, indent=2, allow_nan=False) + "\n"
        (model_dir / TRAINING_FILE).write_text(text, encoding="utf-8")

    @classmethod
    def load(
        cls,
        model_dir: Path,
        device: str | None = None,
        *,
        dtype: str | torch.dtype | None = None,
        batch_size: int = 32,
    ) -> "DebertaScorer":
        record = json.loads((model_dir / TRAINING_FILE).read_text(encoding="utf-8"))
        settings = record["settings"]
        target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        resolved_dtype = _resolve_dtype(dtype)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, dtype=resolved_dtype,
        ).to(target)
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        return cls(
            model, tokenizer, settings["max_length"],
            bf16=settings["bf16"], batch_size=batch_size,
        )


def _resolve_dtype(dtype: str | torch.dtype | None) -> torch.dtype:
    if dtype is None:
        return torch.float32
    if isinstance(dtype, torch.dtype):
        return dtype
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    key = dtype.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported DeBERTa dtype {dtype!r}; choose float32 or bfloat16.")
    return mapping[key]


def runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda": str(torch.version.cuda),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def _build_model(settings: DebertaSettings):
    labels = {"id2label": dict(enumerate(SOURCES)), "label2id": {s: i for i, s in enumerate(SOURCES)}}
    if settings.config_overrides:
        config = AutoConfig.from_pretrained(
            settings.model_name, num_labels=len(SOURCES), **labels, **settings.config_overrides,
        )
        return AutoModelForSequenceClassification.from_config(config)
    # Transformers 5 loads checkpoints in their stored dtype (fp16 for DeBERTa-v3), and AdamW on
    # fp16 weights gives a NaN loss in the first epoch. Keep fp32 weights; bf16 autocast still applies.
    return AutoModelForSequenceClassification.from_pretrained(
        settings.model_name, num_labels=len(SOURCES), dtype=torch.float32, **labels,
    )


def train_deberta(
    dataset: FrozenDataset, settings: DebertaSettings = DebertaSettings(),
    model_dir: Path | None = None, *, log=print,
) -> DebertaScorer:
    """Fine-tune on train; keep the epoch with the best validation macro-F1."""
    train = dataset.paragraphs_for("train")
    if {row["source"] for row in train} != set(SOURCES):
        raise ValueError("Training requires Paragraphs from all three Sources.")
    has_validation = bool(dataset.paragraphs_for("validation"))

    _seed(settings.seed)
    device = _device(settings)
    tokenizer = AutoTokenizer.from_pretrained(settings.model_name)
    model = _build_model(settings).to(device)
    label_ids = model.config.label2id
    # The model input is the single Paragraph's normalized text only (spec: Trainers).
    texts = [row["text"] for row in train]
    targets = torch.tensor([label_ids[row["source"]] for row in train])

    decay = [p for n, p in model.named_parameters() if not any(k in n for k in ("bias", "LayerNorm"))]
    no_decay = [p for n, p in model.named_parameters() if any(k in n for k in ("bias", "LayerNorm"))]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": settings.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}], lr=settings.learning_rate,
    )
    steps_per_epoch = -(-len(texts) // (settings.batch_size * settings.accumulation_steps))
    total_steps = steps_per_epoch * settings.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, round(settings.warmup_ratio * total_steps), total_steps,
    )
    order_rng = torch.Generator().manual_seed(settings.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    scorer = DebertaScorer(model, tokenizer, settings.max_length, bf16=settings.bf16)
    history: list[dict[str, float]] = []
    best_f1, best_state, best_epoch = -1.0, None, 0
    started = time.monotonic()
    for epoch in range(1, settings.epochs + 1):
        model.train()
        permutation = torch.randperm(len(texts), generator=order_rng).tolist()
        total_loss, batches = 0.0, 0
        optimizer.zero_grad()
        for step, start in enumerate(range(0, len(permutation), settings.batch_size), start=1):
            chunk = permutation[start:start + settings.batch_size]
            encoded = tokenizer(
                [texts[i] for i in chunk], truncation=True, max_length=settings.max_length,
                padding=True, return_tensors="pt",
            ).to(device)
            with _autocast(device, settings.bf16):
                logits = model(**encoded).logits
            loss = cross_entropy(logits.float(), targets[chunk].to(device))
            (loss / settings.accumulation_steps).backward()
            total_loss, batches = total_loss + loss.item(), batches + 1
            if step % settings.accumulation_steps == 0 or start + settings.batch_size >= len(permutation):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
        model.eval()
        entry = {"epoch": epoch, "train_loss": total_loss / batches}
        if has_validation:
            f1 = evaluate(scorer, dataset, ("validation",), DecisionSettings()).macro_f1["validation"]
            entry["validation_macro_f1"] = f1
            if f1 > best_f1:
                best_f1, best_epoch = f1, epoch
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        history.append(entry)
        log(f"epoch {epoch}: " + ", ".join(f"{k} {v:.4f}" for k, v in entry.items() if k != "epoch"))
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = settings.epochs
    model.eval()

    if model_dir is not None:
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
        scorer.save(model_dir, {
            "dataset_hash": dataset.input_hash,
            "settings": asdict(settings),
            "runtime": runtime_versions(),
            "device": str(device),
            "peak_gpu_memory_gib": peak,
            "train_paragraphs": len(texts),
            "selected_epoch": best_epoch,
            "history": history,
            "training_seconds": time.monotonic() - started,
        })
    return scorer
