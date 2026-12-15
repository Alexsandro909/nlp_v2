"""Binoculars-style perplexity ablation Scorer (ticket 17).

Comparison Scorer for evaluation only — never part of `assess` or the reviewer app
(`ablation_only = True`). It demonstrates how a perplexity-based detector treats L2 writers next to
native writers, since low perplexity drives known detector bias against L2 English.

Method (Binoculars, Hans et al., 2024):
Given a paired base causal LM (observer) and instruction-tuned causal LM (performer) sharing one
tokenizer, each Paragraph's raw Binoculars score is:

    B(x) = ppl(performer, x) / x_ppl(observer, performer, x)

where `ppl` is the performer's mean next-token negative log-likelihood and `x_ppl` is the mean
cross-entropy H(p_observer, p_performer) over non-padding target tokens. AI-generated prose tends
to yield a lower ratio B(x) than Human prose.

A lightweight 1D logistic regression fitted on the training split maps raw Binoculars ratios to
P(AI). Because perplexity is a 1D Human-vs-AI signal and cannot distinguish Claude from ChatGPT,
`p_claude_given_ai` is fixed at 0.5.

Default models: `Qwen/Qwen2.5-0.5B` (observer) and `Qwen/Qwen2.5-0.5B-Instruct` (performer), which
share an exact tokenizer and fit comfortably in ~4 GB VRAM in bf16 on a 12 GB GPU with CPU
fallback. Needs the optional `deberta` extra (`uv sync --extra deberta`) for neural LMs.

Set `PerplexitySettings(offline_tiny=True, device="cpu")` for an explicit offline random-weights
GPT-2 pair with a local byte tokenizer so smoke tests run on CPU with zero Hugging Face Hub calls.
"""
import json
import math
import platform
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from sklearn.linear_model import LogisticRegression

from .dataset import FrozenDataset
from .scoring import ParagraphScore


ABLATION_FILE = "perplexity.json"
_EPSILON = 1e-12


@dataclass(frozen=True)
class PerplexitySettings:
    observer_model: str = "Qwen/Qwen2.5-0.5B"
    performer_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    max_length: int = 512
    batch_size: int = 4
    bf16: bool = True
    seed: int = 42
    device: str | None = None  # None: CUDA when available, else CPU.
    # Offline smoke-test mode: build a tiny randomly initialized GPT-2 observer/performer pair with
    # a local byte tokenizer so tests run on CPU with zero Hugging Face Hub downloads.
    offline_tiny: bool = False


class BinocularsBackend(Protocol):
    def binoculars_scores(self, paragraphs: Sequence[str]) -> list[float]:
        """Return one raw Binoculars ratio ppl(performer) / x_ppl(observer, performer) per text."""


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _seed_torch(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _resolve_device(device: str | None):
    import torch

    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def runtime_versions() -> dict[str, str]:
    info: dict[str, str] = {"python": platform.python_version()}
    try:
        import torch
        import transformers

        info.update({
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": str(torch.version.cuda),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        })
    except ImportError:
        pass
    return info


class _ByteTokenizer:
    """Self-contained UTF-8 byte tokenizer for offline tiny smoke tests (no Hub files)."""

    bos_token_id = 256
    pad_token_id = 257
    vocab_size = 258

    def __call__(
        self,
        texts: Sequence[str],
        *,
        truncation: bool = True,
        max_length: int = 512,
        padding: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, Any]:
        import torch

        encoded = []
        for text in texts:
            tokens = [self.bos_token_id, *text.encode("utf-8")]
            if truncation:
                tokens = tokens[:max_length]
            encoded.append(tokens)
        width = max(len(seq) for seq in encoded) if padding and encoded else 0
        input_ids = []
        attention_mask = []
        for seq in encoded:
            pad = width - len(seq)
            input_ids.append(seq + [self.pad_token_id] * pad)
            attention_mask.append([1] * len(seq) + [0] * pad)
        if return_tensors != "pt":
            return {"input_ids": input_ids, "attention_mask": attention_mask}
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


class CausalLMBinocularsBackend:
    """Computes Binoculars ratios from a paired observer and performer causal LM."""

    def __init__(
        self,
        observer,
        performer,
        tokenizer,
        *,
        max_length: int = 512,
        batch_size: int = 4,
        bf16: bool = True,
        device=None,
    ):
        self.observer = observer.eval()
        self.performer = performer.eval()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.batch_size = batch_size
        self.bf16 = bf16
        self._device = device

    @property
    def device(self):
        if self._device is not None:
            return self._device
        return next(self.performer.parameters()).device

    def binoculars_scores(self, paragraphs: Sequence[str]) -> list[float]:
        if not paragraphs:
            return []
        import torch

        device = self.device
        use_autocast = self.bf16 and device.type == "cuda"
        results = [1.0] * len(paragraphs)
        # Process longest-first so PyTorch's caching allocator reserves peak blocks upfront
        # instead of fragmenting VRAM across monotonically growing sequence lengths.
        order = sorted(range(len(paragraphs)), key=lambda i: len(paragraphs[i]), reverse=True)
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                chunk = order[start:start + self.batch_size]
                encoded = self.tokenizer(
                    [paragraphs[i] for i in chunk],
                    truncation=True,
                    max_length=self.max_length,
                    padding=True,
                    return_tensors="pt",
                )
                input_ids = encoded["input_ids"].to(device)
                attention_mask = encoded["attention_mask"].to(device)
                if input_ids.shape[1] < 2:
                    continue
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_autocast):
                    observer_logits = self.observer(
                        input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
                    ).logits[:, :-1, :]
                    performer_logits = self.performer(
                        input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
                    ).logits[:, :-1, :]
                # Compute per-item cross-entropy in fp32 so peak VRAM stays small on 12 GB GPUs.
                for batch_index, original_index in enumerate(chunk):
                    valid = attention_mask[batch_index, 1:].bool()
                    count = int(valid.sum().item())
                    if count == 0:
                        results[original_index] = 1.0
                        continue
                    obs_item = observer_logits[batch_index][valid].float()
                    perf_item = performer_logits[batch_index][valid].float()
                    targets = input_ids[batch_index, 1:][valid]
                    log_p_perf = torch.log_softmax(perf_item, dim=-1)
                    p_obs = torch.softmax(obs_item, dim=-1)
                    ppl = -log_p_perf[torch.arange(count, device=device), targets].mean().item()
                    x_ppl = -(p_obs * log_p_perf).sum(dim=-1).mean().item()
                    results[original_index] = float(ppl / max(x_ppl, _EPSILON))
                    del obs_item, perf_item, log_p_perf, p_obs
                del observer_logits, performer_logits
        return results


def _build_offline_tiny_backend(settings: PerplexitySettings) -> CausalLMBinocularsBackend:
    from transformers import GPT2Config, GPT2LMHeadModel

    device = _resolve_device(settings.device)
    tokenizer = _ByteTokenizer()
    config = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        n_positions=max(settings.max_length, 8),
        n_embd=32,
        n_layer=1,
        n_head=2,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.bos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    _seed_torch(settings.seed)
    observer = GPT2LMHeadModel(config).to(device)
    _seed_torch(settings.seed + 1)
    performer = GPT2LMHeadModel(config).to(device)
    return CausalLMBinocularsBackend(
        observer, performer, tokenizer,
        max_length=settings.max_length, batch_size=settings.batch_size,
        bf16=settings.bf16, device=device,
    )


def _build_pretrained_backend(settings: PerplexitySettings) -> CausalLMBinocularsBackend:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = _resolve_device(settings.device)
    dtype = torch.bfloat16 if (settings.bf16 and device.type == "cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(settings.observer_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    observer = AutoModelForCausalLM.from_pretrained(settings.observer_model, dtype=dtype).to(device)
    performer = AutoModelForCausalLM.from_pretrained(settings.performer_model, dtype=dtype).to(device)
    return CausalLMBinocularsBackend(
        observer, performer, tokenizer,
        max_length=settings.max_length, batch_size=settings.batch_size,
        bf16=settings.bf16, device=device,
    )


def _build_backend(settings: PerplexitySettings) -> CausalLMBinocularsBackend:
    if settings.offline_tiny:
        return _build_offline_tiny_backend(settings)
    return _build_pretrained_backend(settings)


class PerplexityScorer:
    """Ablation-only Scorer converting Binoculars perplexity ratios into ParagraphScore.

    Perplexity only separates Human vs AI (not Claude vs ChatGPT), so `p_claude_given_ai` is 0.5.
    Marked `ablation_only = True` so `assess` refuses it.
    """

    ablation_only: bool = True

    def __init__(
        self,
        backend: BinocularsBackend,
        slope: float,
        intercept: float,
        settings: PerplexitySettings = PerplexitySettings(),
    ):
        self.backend = backend
        self.slope = float(slope)
        self.intercept = float(intercept)
        self.settings = settings

    def raw_scores(self, paragraphs: Sequence[str]) -> list[float]:
        """Raw Binoculars ratios ppl(performer) / x_ppl(observer, performer) in order."""
        if not paragraphs:
            return []
        return list(self.backend.binoculars_scores(paragraphs))

    def score(self, paragraphs: Sequence[str]) -> Sequence[ParagraphScore]:
        """Return P(AI) calibrated from Binoculars ratio and fixed P(Claude | AI) = 0.5."""
        if not paragraphs:
            return ()
        return [
            ParagraphScore(_sigmoid(self.slope * ratio + self.intercept), 0.5)
            for ratio in self.raw_scores(paragraphs)
        ]

    def save(self, model_dir: Path, record: dict[str, Any]) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        if self.settings.offline_tiny and isinstance(self.backend, CausalLMBinocularsBackend):
            self.backend.observer.save_pretrained(model_dir / "observer")
            self.backend.performer.save_pretrained(model_dir / "performer")
        payload = {
            **record,
            "settings": asdict(self.settings),
            "calibration": {"slope": self.slope, "intercept": self.intercept},
        }
        (model_dir / ABLATION_FILE).write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        model_dir: Path,
        device: str | None = None,
        *,
        backend: BinocularsBackend | None = None,
    ) -> "PerplexityScorer":
        record = json.loads((model_dir / ABLATION_FILE).read_text(encoding="utf-8"))
        raw_settings = dict(record["settings"])
        if device is not None:
            raw_settings["device"] = device
        settings = PerplexitySettings(**raw_settings)
        if backend is None:
            if settings.offline_tiny:
                from transformers import GPT2LMHeadModel

                target = _resolve_device(settings.device)
                observer = GPT2LMHeadModel.from_pretrained(
                    model_dir / "observer", local_files_only=True,
                ).to(target)
                performer = GPT2LMHeadModel.from_pretrained(
                    model_dir / "performer", local_files_only=True,
                ).to(target)
                backend = CausalLMBinocularsBackend(
                    observer, performer, _ByteTokenizer(),
                    max_length=settings.max_length, batch_size=settings.batch_size,
                    bf16=settings.bf16, device=target,
                )
            else:
                backend = _build_pretrained_backend(settings)
        calibration = record["calibration"]
        return cls(backend, calibration["slope"], calibration["intercept"], settings)


def fit_perplexity_ablation(
    dataset: FrozenDataset,
    settings: PerplexitySettings = PerplexitySettings(),
    model_dir: Path | None = None,
    *,
    backend: BinocularsBackend | None = None,
    log=print,
) -> PerplexityScorer:
    """Fit 1D logistic calibration on train-split Binoculars ratios (ablation only)."""
    train = dataset.paragraphs_for("train")
    is_ai = [row["source"] != "Human" for row in train]
    if len(set(is_ai)) < 2:
        raise ValueError("Perplexity ablation fitting requires both Human and AI train Paragraphs.")

    started = time.monotonic()
    active_backend = _build_backend(settings) if backend is None else backend
    device_name = "injected"
    peak_gib = None
    if isinstance(active_backend, CausalLMBinocularsBackend):
        device = active_backend.device
        device_name = str(device)
        if device.type == "cuda":
            import torch

            torch.cuda.reset_peak_memory_stats(device)

    texts = [row["text"] for row in train]
    raw = active_backend.binoculars_scores(texts)
    features = np.asarray(raw, dtype=np.float64).reshape(-1, 1)
    # Balance Human vs AI weights so 2:1 AI:Human Matched triplets do not bias P(AI) toward AI.
    classifier = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=settings.seed,
    )
    classifier.fit(features, is_ai)
    slope = float(classifier.coef_[0, 0])
    intercept = float(classifier.intercept_[0])
    scorer = PerplexityScorer(active_backend, slope, intercept, settings)

    elapsed = time.monotonic() - started
    if isinstance(active_backend, CausalLMBinocularsBackend) and active_backend.device.type == "cuda":
        import torch

        peak_gib = torch.cuda.max_memory_allocated(active_backend.device) / 2**30
    log(f"perplexity ablation: n={len(texts)}, slope={slope:.4f}, intercept={intercept:.4f}, {elapsed:.2f}s")

    if model_dir is not None:
        scorer.save(model_dir, {
            "dataset_hash": dataset.input_hash,
            "runtime": runtime_versions(),
            "device": device_name,
            "peak_gpu_memory_gib": peak_gib,
            "train_paragraphs": len(texts),
            "fitting_seconds": elapsed,
        })
    return scorer
