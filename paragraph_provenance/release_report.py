"""Structured JSON and Markdown release report for Paragraph Provenance (ticket 15).

Produces an assessor-ready report from an `EvaluationReport` and `FrozenDataset`, optionally
enriched with matching supplementary artifact files (`gate-report.json`, `scorer-comparison.json`,
`spliced-eval.json`, `smoothing-eval.json`, `stress-polish.json`, `unseen-model-eval.json`,
`perplexity-ablation.json`). Raw corpus Paragraphs are never included in the output.
"""

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .assessment import DISCLAIMER, DecisionSettings
from .dataset import FrozenDataset
from .evaluation import EvaluationReport
from .splits import EVAL_SLICES, SPLITS

_BAND_POINT = "length bands, 95% upper bound <= 1% for all and native, min 25 words"
_UNSEEN_BAND_POINT = "length bands (ticket 38)"


@dataclass(frozen=True)
class SupplementaryArtifacts:
    """Aggregate-only metrics auto-discovered from sibling artifact JSONs (never raw Paragraphs)."""
    gate_report: dict[str, Any] | None = None
    scorer_comparison: dict[str, Any] | None = None
    spliced_eval: dict[str, Any] | None = None
    smoothing_eval: dict[str, Any] | None = None
    stress_polish: dict[str, Any] | None = None
    unseen_model_eval: dict[str, Any] | None = None
    perplexity_ablation: dict[str, Any] | None = None
    loaded_files: tuple[str, ...] = ()
    skipped_mismatched_files: tuple[str, ...] = ()


def _sanitize_gate_report(payload: dict[str, Any]) -> dict[str, Any]:
    evaluation = payload.get("evaluation", {})
    return {
        "passed": payload.get("passed"),
        "decision_settings": payload.get("decision_settings"),
        "gate_config": payload.get("gate_config"),
        "pilot_gate": evaluation.get("pilot_gate"),
        "macro_f1": evaluation.get("macro_f1"),
        "confound_macro_f1": evaluation.get("confound_macro_f1"),
        "margin_over_best_confound": evaluation.get("margin_over_best_confound"),
        "inconclusive_rate": evaluation.get("inconclusive_rate"),
    }


def _sanitize_stress_polish(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed": payload.get("seed"),
        "generation": payload.get("generation"),
        "changed_share_median": payload.get("changed_share_median"),
        "results": payload.get("results"),
    }


def _sanitize_unseen_model_eval(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "operating_point": payload.get("operating_point"),
        "sample": payload.get("sample"),
        "generation": payload.get("generation"),
        "results": payload.get("results"),
    }


def _sanitize_scorer_comparison(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "pool": payload.get("pool"),
        "results": payload.get("results"),
    }


def _sanitize_spliced_eval(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed": payload.get("seed"),
        "documents": payload.get("documents"),
        "results": payload.get("results"),
    }


def _sanitize_smoothing_eval(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "train_split": payload.get("train_split"),
        "seed": payload.get("seed"),
        "max_stay": payload.get("max_stay"),
        "allow_gaps": payload.get("allow_gaps"),
        "eval_sets": payload.get("eval_sets"),
        "documents": payload.get("documents"),
        "results": payload.get("results"),
    }


def _sanitize_perplexity_ablation(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "main_scorer": payload.get("main_scorer"),
        "decision_settings": payload.get("decision_settings"),
        "perplexity_settings": payload.get("perplexity_settings"),
        "eval_sets": payload.get("eval_sets"),
        "confound_macro_f1": payload.get("confound_macro_f1"),
        "ablation_comparisons": payload.get("ablation_comparisons"),
    }


_ARTIFACT_LOADERS = (
    ("gate_report", "gate-report.json", _sanitize_gate_report),
    ("scorer_comparison", "scorer-comparison.json", _sanitize_scorer_comparison),
    ("spliced_eval", "spliced-eval.json", _sanitize_spliced_eval),
    ("smoothing_eval", "smoothing-eval.json", _sanitize_smoothing_eval),
    ("stress_polish", "stress-polish.json", _sanitize_stress_polish),
    ("unseen_model_eval", "unseen-model-eval.json", _sanitize_unseen_model_eval),
    ("perplexity_ablation", "perplexity-ablation.json", _sanitize_perplexity_ablation),
)


def load_supplementary_artifacts(output_dir: Path, dataset_hash: str) -> SupplementaryArtifacts:
    """Auto-discover matching supplementary artifact JSONs without retaining any raw corpus text."""
    fields: dict[str, Any] = {}
    loaded: list[str] = []
    skipped: list[str] = []
    for field_name, filename, sanitizer in _ARTIFACT_LOADERS:
        path = output_dir / filename
        if not path.is_file():
            fields[field_name] = None
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("dataset_hash") != dataset_hash:
            fields[field_name] = None
            skipped.append(filename)
            continue
        fields[field_name] = sanitizer(payload)
        loaded.append(filename)
    return SupplementaryArtifacts(
        **fields,
        loaded_files=tuple(loaded),
        skipped_mismatched_files=tuple(skipped),
    )


def _dataset_summary(dataset: FrozenDataset) -> dict[str, Any]:
    split_counts = {split: len(dataset.paragraphs_for(split)) for split in SPLITS}
    slice_counts = {name: len(dataset.paragraphs_for(name)) for name in EVAL_SLICES}
    corpora = sorted({row["metadata"]["corpus"] for row in dataset.paragraphs if not row["not_assessed"]})
    sources = dict(Counter(row["source"] for row in dataset.paragraphs if not row["not_assessed"]))
    available_slices = [name for name in EVAL_SLICES if slice_counts[name] > 0]
    absent_slices = [name for name in EVAL_SLICES if slice_counts[name] == 0]
    return {
        "input_hash": dataset.input_hash,
        "corpora": corpora,
        "assessed_paragraphs": sum(sources.values()),
        "source_counts": sources,
        "split_paragraph_counts": split_counts,
        "test_slice_counts": slice_counts,
        "available_slices": available_slices,
        "absent_slices": absent_slices,
    }


def _select_model_entry(results: Mapping[str, Any] | None, model_name: str) -> dict[str, Any] | None:
    if not results:
        return None
    if model_name in results:
        return results[model_name]
    for candidate in ("deberta", "tfidf"):
        if candidate in results:
            return results[candidate]
    first_key = next(iter(results), None)
    return results[first_key] if first_key is not None else None


def build_release_report(
    report: EvaluationReport,
    dataset: FrozenDataset,
    *,
    model_name: str,
    decision_settings: DecisionSettings,
    gate_rule_report: EvaluationReport | None = None,
    model_metadata: Mapping[str, Any] | None = None,
    supplementary: SupplementaryArtifacts | None = None,
    command: str | None = None,
) -> dict[str, Any]:
    """Build a strict-JSON-serializable release evaluation payload with zero raw corpus text."""
    if report.release_criterion is None:
        raise ValueError("EvaluationReport must include release_criterion to build a release report.")

    supp = supplementary or SupplementaryArtifacts()

    full_run_gate: dict[str, Any] | None = None
    if report.pilot_gate is not None:
        full_run_gate = {
            "passed": all(rule.passed for rule in report.pilot_gate.values()),
            "rules": {key: asdict(rule) for key, rule in report.pilot_gate.items()},
        }
    elif supp.gate_report is not None and supp.gate_report.get("pilot_gate"):
        full_run_gate = {
            "passed": supp.gate_report.get("passed"),
            "rules": supp.gate_report.get("pilot_gate"),
            "tfidf_macro_f1": supp.gate_report.get("macro_f1"),
            "confound_macro_f1": supp.gate_report.get("confound_macro_f1"),
            "margin_over_best_confound": supp.gate_report.get("margin_over_best_confound"),
        }

    gate_rule_confounds: dict[str, dict[str, float]] = {}
    if gate_rule_report is not None and gate_rule_report.confound_macro_f1:
        gate_rule_confounds = {k: dict(v) for k, v in gate_rule_report.confound_macro_f1.items()}
    elif supp.gate_report is not None and supp.gate_report.get("confound_macro_f1"):
        gate_rule_confounds = supp.gate_report["confound_macro_f1"]
    elif report.confound_macro_f1:
        gate_rule_confounds = {k: dict(v) for k, v in report.confound_macro_f1.items()}

    pilot_gate_disclosure = {
        "adr": "docs/adr/0005-pilot-gate-recorded-as-failed-on-rule-i.md",
        "pilot_verdict": "FAIL",
        "failed_rule": "i",
        "rule_i_threshold": 0.45,
        "pilot_5_register_readability_f1": 0.515,
        "pilot_6_register_readability_f1": 0.560,
        "thresholds_moved": False,
        "scaling_decision": (
            "The developer accepted the failed pre-registered pilot gate (ADR-0005) and scaled to the "
            "full dataset with DeBERTa as the main model, requiring every full-run result to disclose "
            "the rule (i) register/readability shortcut and held-out False-accusation results."
        ),
        "gate_rule_confound_macro_f1": gate_rule_confounds,
        "full_run_gate": full_run_gate,
    }

    evaluation_section: dict[str, Any] = {
        "eval_sets": list(report.macro_f1),
        "macro_f1": dict(report.macro_f1),
        "confound_macro_f1": {k: dict(v) for k, v in report.confound_macro_f1.items()},
        "margin_over_best_confound": dict(report.margin_over_best_confound),
        "inconclusive_rate": dict(report.inconclusive_rate),
        "false_accusations": {
            split: {
                dim: {group: asdict(rate) for group, rate in groups.items()}
                for dim, groups in breakdown.items()
            }
            for split, breakdown in report.false_accusations.items()
        },
    }
    if gate_rule_report is not None:
        evaluation_section["gate_rule_05"] = {
            "macro_f1": dict(gate_rule_report.macro_f1),
            "confound_macro_f1": {k: dict(v) for k, v in gate_rule_report.confound_macro_f1.items()},
            "margin_over_best_confound": dict(gate_rule_report.margin_over_best_confound),
            "inconclusive_rate": dict(gate_rule_report.inconclusive_rate),
        }

    spliced_section: dict[str, Any] = {}
    if report.spliced is not None:
        spliced_section["live"] = {k: asdict(v) for k, v in report.spliced.items()}
    if supp.spliced_eval is not None:
        spliced_section["artifact"] = {
            "documents": supp.spliced_eval.get("documents"),
            "model_results": _select_model_entry(supp.spliced_eval.get("results"), model_name),
        }

    smoothing_section: dict[str, Any] = {}
    if report.smoothing_comparison is not None:
        smoothing_section["live"] = asdict(report.smoothing_comparison)
    if supp.smoothing_eval is not None:
        smoothing_section["artifact"] = {
            "train_split": supp.smoothing_eval.get("train_split"),
            "documents": supp.smoothing_eval.get("documents"),
            "model_results": _select_model_entry(supp.smoothing_eval.get("results"), model_name),
        }

    stress_section: dict[str, Any] = {}
    if report.stress is not None:
        stress_section["live_polish"] = {k: asdict(v) for k, v in report.stress.items()}
    if supp.stress_polish is not None:
        stress_section["polish_artifact"] = {
            "changed_share_median": supp.stress_polish.get("changed_share_median"),
            "generation": supp.stress_polish.get("generation"),
            "model_results": _select_model_entry(supp.stress_polish.get("results"), model_name),
        }
    if supp.unseen_model_eval is not None:
        stress_section["unseen_model_artifact"] = {
            "operating_point": supp.unseen_model_eval.get("operating_point"),
            "sample": supp.unseen_model_eval.get("sample"),
            "generation": supp.unseen_model_eval.get("generation"),
            "model_results": _select_model_entry(supp.unseen_model_eval.get("results"), model_name),
        }

    ablation_section: dict[str, Any] = {}
    if report.ablation_comparisons:
        ablation_section["live"] = {
            split: asdict(comp) for split, comp in report.ablation_comparisons.items()
        }
    if supp.perplexity_ablation is not None:
        ablation_section["artifact"] = supp.perplexity_ablation

    held_out_pool: dict[str, Any] | None = None
    if supp.scorer_comparison is not None:
        model_comp = _select_model_entry(supp.scorer_comparison.get("results"), model_name)
        if model_comp is not None:
            operating_points = model_comp.get("operating_points", {})
            chosen = operating_points.get(_BAND_POINT)
            chosen_label = _BAND_POINT
            if chosen is None and operating_points:
                chosen_label, chosen = next(iter(operating_points.items()))
            held_out_pool = {
                "pool": supp.scorer_comparison.get("pool"),
                "operating_point": chosen_label,
                "validation_ece": model_comp.get("validation_ece"),
                "test_stage1_auc": model_comp.get("test_stage1_auc"),
                "report_false_accusations": (chosen or {}).get("report_false_accusations"),
                "test_ai_recall": (chosen or {}).get("test_ai_recall"),
            }

    return {
        "schema_version": "1.0",
        "disclaimer": DISCLAIMER,
        "model": {
            "name": model_name,
            "decision_settings": asdict(decision_settings),
            "training_metadata": dict(model_metadata) if model_metadata else None,
        },
        "dataset": _dataset_summary(dataset),
        "release_criterion": asdict(report.release_criterion),
        "pilot_gate_disclosure": pilot_gate_disclosure,
        "evaluation": evaluation_section,
        "held_out_pool": held_out_pool,
        "spliced": spliced_section or None,
        "smoothing": smoothing_section or None,
        "stress": stress_section or None,
        "ablation": ablation_section or None,
        "reproducibility": {
            "dataset_hash": dataset.input_hash,
            "command": command,
            "supplementary_files_loaded": list(supp.loaded_files),
            "supplementary_files_skipped": list(supp.skipped_mismatched_files),
            "redistributes_corpus_text": False,
        },
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.2f}%"


def _f3(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _f4(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _rate_row(label: str, rate: Mapping[str, Any]) -> str:
    return (
        f"| {label} | {rate['writer_accused']}/{rate['writer_trials']} | "
        f"{_pct(rate['writer_rate'])} | {_pct(rate['writer_upper_95'])} | "
        f"{rate['paragraph_accused']}/{rate['paragraph_trials']} |"
    )


def _render_spliced_table(rows: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = [
        "Note: `Docs Flagged` is the Document-level False-accusation rate on `k=0` / `none` "
        "(pure-Human Documents), and Document-level AI detection on slices containing AI Paragraphs.",
        "",
        "| Slice | Documents | Paragraph macro-F1 | AI recall | Inconclusive | Docs Flagged (95% upper) | Stage 2 family | Own family |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, item in rows.items():
        docs_flagged = f"{item['documents_flagged']}/{item['documents']} ({_pct(item['documents_flagged_upper_95'])})"
        lines.append(
            f"| `{key}` | {item['documents']} | {_f3(item['paragraph_macro_f1'])} | "
            f"{_pct(item['ai_recall'])} | {_pct(item['inconclusive_rate'])} | {docs_flagged} | "
            f"{_pct(item['document_family_correct'])} | {_pct(item['own_family_correct'])} |"
        )
    return lines


def render_release_report(payload: Mapping[str, Any]) -> str:
    """Render an assessor-facing Markdown report from `build_release_report` output."""
    rc = payload["release_criterion"]
    iso = rc["icnale_isolation"]
    overall = rc["icnale_overall"]
    dataset = payload["dataset"]
    model = payload["model"]
    disclosure = payload["pilot_gate_disclosure"]
    evaluation = payload["evaluation"]

    verdict_label = "PASS" if rc["passed"] else "FAIL"
    lines: list[str] = [
        "# Paragraph Provenance — ICNALE Release Evaluation Report",
        "",
        f"> **Release Criterion Verdict: {verdict_label}**",
        ">",
        f"> **Disclaimer:** {payload['disclaimer']}",
        "",
        "## 1. Executive Summary",
        "",
    ]

    if overall is not None:
        icnale_l2 = rc.get("icnale_l2")
        pool_icnale = (
            ((payload.get("held_out_pool") or {}).get("report_false_accusations") or {}).get("corpus ICNALE")
        )
        l2_clause = ""
        if icnale_l2 is not None:
            l2_clause = (
                f" Within the frozen `{rc['evaluation_set']}` slice alone, the Asian L2 subset is "
                f"{icnale_l2['writer_accused']}/{icnale_l2['writer_trials']} writers "
                f"(observed rate {_pct(icnale_l2['writer_rate'])}, 95% upper bound {_pct(icnale_l2['writer_upper_95'])})"
            )
            if pool_icnale is not None:
                l2_clause += (
                    f"; across the full held-out ICNALE report half (`scorer-comparison.json`), "
                    f"False accusations are {pool_icnale['accused']}/{pool_icnale['writers']} writers "
                    f"(95% upper bound **{_pct(pool_icnale['upper_95'])}**)"
                )
            l2_clause += "."
        lines.append(
            f"- **ICNALE Release Criterion (`{rc['evaluation_set']}`):** **{verdict_label}** — "
            f"{overall['writer_accused']}/{overall['writer_trials']} independent writers falsely accused "
            f"(observed rate {_pct(overall['writer_rate'])}, exact one-sided 95% Clopper–Pearson upper bound "
            f"**{_pct(overall['writer_upper_95'])}**; criterion requires ≥ {rc['min_writers']} independent writers, "
            f"95% upper bound ≤ {_pct(rc['max_upper_95'])}, and strict ICNALE isolation).{l2_clause}"
        )
    else:
        lines.append(
            f"- **ICNALE Release Criterion:** **{verdict_label}** — no ICNALE Human Paragraphs were found "
            "in the evaluated splits."
        )
    if rc.get("reasons"):
        for reason in rc["reasons"]:
            lines.append(f"  - Failure reason: {reason}")
    lines.extend([
        f"- **ICNALE Isolation:** **{'CONFIRMED' if iso['isolated'] else 'FAILED'}** "
        f"({iso['train_paragraphs']} train, {iso['validation_paragraphs']} validation, "
        f"{iso['test_paragraphs']} test, {iso['eval_only_paragraphs']} `eval-only` Paragraphs).",
        f"- **Pre-Registered Pilot Gate (ADR-0005):** **FAIL** on rule (i) — the register/readability "
        f"Confound baseline reached **0.515** macro-F1 in pilot 5 and **0.560** in pilot 6 against the "
        f"≤ 0.45 cap. Thresholds were not moved; scaling to the full run was an explicit decision "
        f"accepting the failed gate (see Section 3 for the rule (i) confound baseline measured on this run).",
        f"- **Main Model:** `{model['name']}` (dataset hash `{dataset['input_hash'][:16]}…`).",
        "",
        "## 2. Project Context: The v1 Lesson and Data Design",
        "",
        "### The v1 Lesson (ADR-0001)",
        "",
        "A prior attempt (v1) trained on forum Q&A as Human text and assistant answers as AI text. "
        "It reached ~96% validation accuracy (95.9% even after length matching, when the word-count "
        "baseline dropped to 49.9% chance), because it learned **register** (casual forum prose vs "
        "polished assistant prose) rather than Source. Every real human who wrote fresh prose for v1 "
        "was flagged as AI.",
        "",
        "### Data Design (v2)",
        "",
        "- **Pre-November-2022 Known-human text:** Human Paragraphs come exclusively from dated student "
        "corpora collected before November 2022 (PELIC, ELLIPSE, PERSUADE 2.0, and evaluation-only ICNALE), "
        "with PERSUADE non-ELL as the main native control (ADR-0004) and free corpora only (ADR-0003).",
        "- **Matched triplets:** Every training example pairs a Human Paragraph with Claude and ChatGPT "
        "counterparts generated from the same Writing context (assignment prompt plus preceding Paragraphs) "
        "at matched word length and sentence shape across five Prompt styles (including an L2 persona).",
        "- **Symmetric preprocessing and rejection rules:** One segmenter marks non-prose blocks "
        "(headings, references, bullets, block quotes) as Not assessed; one normalizer removes anonymization "
        "tokens and markdown/typography cues identically across every Source. Outputs with meta-text, "
        "> ±30% length drift, or high n-gram overlap are rejected.",
        "- **Grouped splits and two-stage Verdicts (ADR-0002):** Splits are grouped by essay, Matched triplet, "
        "writer, and prompt so no context crosses splits; ICNALE is locked to `eval-only`. Stage 1 calibrates "
        "per-Paragraph P(AI) with an Inconclusive abstention band tuned to cap writer-level False accusations "
        "at ≤ 1%; Stage 2 pools AI-flagged Paragraphs across a Document to assign the AI family.",
        "",
        f"Frozen dataset (`{dataset['input_hash']}`): {dataset['assessed_paragraphs']} assessed Paragraphs "
        f"across corpora {', '.join(dataset['corpora']) or 'none'} "
        f"(train={dataset['split_paragraph_counts'].get('train', 0)}, "
        f"validation={dataset['split_paragraph_counts'].get('validation', 0)}, "
        f"test={dataset['split_paragraph_counts'].get('test', 0)}; "
        f"slices: {', '.join(f'`{k}`={v}' for k, v in dataset['test_slice_counts'].items() if v > 0) or 'none'}).",
        "",
        "## 3. Pre-Registered Pilot Gate Result (ADR-0005 Disclosure)",
        "",
        f"Per `{disclosure['adr']}`, the pre-registered pilot gate verdict is recorded as "
        f"**{disclosure['pilot_verdict']}** on rule (**{disclosure['failed_rule']}**): "
        f"the register/readability Confound baseline scored **{disclosure['pilot_5_register_readability_f1']:.3f}** "
        f"in pilot 5 and **{disclosure['pilot_6_register_readability_f1']:.3f}** in pilot 6, exceeding the "
        f"pre-registered ≤ {disclosure['rule_i_threshold']:.2f} macro-F1 limit. "
        f"Thresholds were not moved. {disclosure['scaling_decision']}",
        "",
    ])

    gate_confounds = disclosure.get("gate_rule_confound_macro_f1") or {}
    if gate_confounds:
        lines.extend([
            "### Confound Baselines at the Gate Rule (Uncalibrated 0.5 Threshold)",
            "",
            "| Split / Slice | Length | Register / Readability | Topic | Best Confound |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for split, scores in gate_confounds.items():
            best = max(scores.values()) if scores else None
            lines.append(
                f"| `{split}` | {_f3(scores.get('length'))} | "
                f"{_f3(scores.get('register_readability'))} | "
                f"{_f3(scores.get('topic'))} | {_f3(best)} |"
            )
        lines.append("")

    full_gate = disclosure.get("full_run_gate")
    if full_gate and full_gate.get("rules"):
        lines.extend([
            f"### Full-Run Gate Check (`gate-report.json` / live gate: "
            f"**{'PASS' if full_gate.get('passed') else 'FAIL'}**)",
            "",
            "| Rule | Result | Key Measurement |",
            "| --- | --- | --- |",
        ])
        for rule_id, rule in full_gate["rules"].items():
            status = "PASS" if rule["passed"] else "FAIL"
            measured = rule.get("measured", {})
            if rule_id == "i":
                reg = (measured.get("confound_macro_f1") or {}).get("register_readability")
                summary = f"register_readability={_f3(reg)} (cap ≤ {measured.get('maximum', 0.45)})"
            elif rule_id == "ii":
                summary = (
                    f"TF-IDF={_f3(measured.get('tfidf_macro_f1'))}, "
                    f"margin={_f3(measured.get('margin'))} (min ≥ {measured.get('minimum_margin', 0.15)})"
                )
            elif rule_id == "iii":
                artifacts = measured.get("artifact_tokens") or []
                summary = f"{len(artifacts)} artifact tokens in top {measured.get('features_examined', '?')} features"
            elif rule_id == "iv":
                summary = (
                    f"native={_pct(measured.get('native_writer_rate'))}, "
                    f"L2={_pct(measured.get('l2_writer_rate'))}, "
                    f"ratio={_f3(measured.get('ratio'))} ({measured.get('status', 'n/a')}, cap ≤ {measured.get('maximum_ratio', 2.0)}×)"
                )
            else:
                summary = json.dumps(measured, sort_keys=True)
            lines.append(f"| ({rule_id}) | **{status}** | {summary} |")
        lines.append("")

    # Section 4: ICNALE Isolation
    lines.extend([
        "## 4. ICNALE Isolation Verification",
        "",
        "| Split / Slice | ICNALE Paragraphs |",
        "| --- | ---: |",
        f"| `train` | {iso['train_paragraphs']} |",
        f"| `validation` | {iso['validation_paragraphs']} |",
        f"| `test` | {iso['test_paragraphs']} |",
        f"| `eval-only` | {iso['eval_only_paragraphs']} |",
        "",
        (
            "Confirmed: **0 train and 0 validation** ICNALE Paragraphs appear in the frozen dataset; "
            "ICNALE is used strictly for evaluation."
            if iso["isolated"]
            else f"**WARNING — Isolation Failed:** found {iso['train_paragraphs']} train and "
                 f"{iso['validation_paragraphs']} validation ICNALE Paragraphs."
        ),
        "",
        "## 5. ICNALE & Native-Control False-Accusation Rates",
        "",
        "Independence is counted **by writer** (a writer is falsely accused if any of their Human "
        "Paragraphs receives a Claude or ChatGPT Verdict), with exact one-sided 95% Clopper–Pearson "
        "upper bounds.",
        "",
        f"### Release Criterion Summary (`{rc['evaluation_set']}` — **{verdict_label}**)",
        "",
        "| Cohort / Group | Writers Accused | Writer Rate | 95% Upper Bound | Paragraphs Accused |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    if overall is not None:
        lines.append(_rate_row("ICNALE (all writers)", overall))
    if rc.get("icnale_l2") is not None:
        lines.append(_rate_row("ICNALE Asian L2 writers", rc["icnale_l2"]))
    for group, rate in sorted(rc.get("native_controls", {}).items()):
        if group == "non-ELL":
            lines.append(_rate_row("PERSUADE non-ELL control (`non-ELL`, ADR-0004)", rate))
        else:
            lines.append(_rate_row(f"ICNALE native control (`{group}`)", rate))
    lines.append("")
    if overall is not None and rc.get("icnale_l2") is not None:
        icnale_l2 = rc["icnale_l2"]
        pool_icnale = (
            ((payload.get("held_out_pool") or {}).get("report_false_accusations") or {}).get("corpus ICNALE")
        )
        note = (
            f"Note on ICNALE writer counts: on the frozen `{rc['evaluation_set']}` slice, all ICNALE "
            f"writers total {overall['writer_accused']}/{overall['writer_trials']} "
            f"(95% upper bound {_pct(overall['writer_upper_95'])}), while the Asian L2 subset alone "
            f"(excluding ICNALE `ENS` controls) is {icnale_l2['writer_accused']}/{icnale_l2['writer_trials']} "
            f"(95% upper bound {_pct(icnale_l2['writer_upper_95'])}"
            + (
                f", above 1.00% solely because {icnale_l2['writer_trials']} < 300 writers"
                if icnale_l2["writer_accused"] == 0 and icnale_l2["writer_trials"] < rc["min_writers"]
                else ""
            )
            + ")."
        )
        if pool_icnale is not None:
            note += (
                f" On the full held-out ICNALE report half (`scorer-comparison.json`, below), "
                f"False accusations are {pool_icnale['accused']}/{pool_icnale['writers']} "
                f"(95% upper bound {_pct(pool_icnale['upper_95'])})."
            )
        lines.extend([note, ""])

    if rc.get("icnale_by_country"):
        lines.extend([
            "### ICNALE Per-Country Breakdown (and ICNALE ENS Native Controls)",
            "",
            "| Country / Group | Writers Accused | Writer Rate | 95% Upper Bound | Paragraphs Accused |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for country, rate in sorted(rc["icnale_by_country"].items()):
            lines.append(_rate_row(f"`{country}`", rate))
        lines.append("")

    # Corpus & Length-bin breakdowns on held-out splits
    fa_by_split = evaluation.get("false_accusations", {})
    for target_split in ("eval-only", "test"):
        breakdown = fa_by_split.get(target_split)
        if not breakdown:
            continue
        lines.extend([
            f"### False-Accusation Breakdown by Corpus and Length Bin (`{target_split}`)",
            "",
            "| Dimension / Group | Writers Accused | Writer Rate | 95% Upper Bound | Paragraphs Accused |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for dim in ("corpus", "cohort", "length_bin"):
            for group, rate in sorted(breakdown.get(dim, {}).items()):
                lines.append(_rate_row(f"{dim}: `{group}`", rate))
        lines.append("")

    # Held-out human pool FA rates (from scorer-comparison.json, fulfilling ADR-0005)
    pool = payload.get("held_out_pool")
    if pool and pool.get("report_false_accusations"):
        pool_info = pool.get("pool") or {}
        lines.extend([
            "### Held-Out Human Pool False-Accusation Results (ADR-0005)",
            "",
            f"Report half of the held-out Known-human pool ({pool_info.get('writers', '?')} total pool "
            f"writers, {pool_info.get('paragraphs', '?')} Paragraphs; operating point: "
            f"`{pool.get('operating_point')}`).",
            "",
            "| Group | Writers Accused | Writer Rate | 95% Upper Bound |",
            "| --- | ---: | ---: | ---: |",
        ])
        for group, stats in pool["report_false_accusations"].items():
            lines.append(
                f"| `{group}` | {stats['accused']}/{stats['writers']} | "
                f"{_pct(stats['rate'])} | {_pct(stats['upper_95'])} |"
            )
        lines.append("")

    # Section 6: Macro-F1, Confound Margins & Inconclusive Rates
    lines.extend([
        "## 6. Classification Performance: Macro-F1, Confound Margins, and Inconclusive Rates",
        "",
        "### Operating-Point Evaluation (Saved Decision Settings; Confounds at Uncalibrated 0.5 Rule)",
        "",
        "| Split / Slice | Macro-F1 | Best Confound (0.5) | Margin | Inconclusive Rate |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for split in evaluation.get("eval_sets", []):
        f1 = evaluation["macro_f1"].get(split)
        conf_map = evaluation.get("confound_macro_f1", {}).get(split)
        best_conf = max(conf_map.values()) if conf_map else None
        margin = evaluation.get("margin_over_best_confound", {}).get(split)
        inc = evaluation.get("inconclusive_rate", {}).get(split)
        lines.append(
            f"| `{split}` | {_f3(f1)} | {_f3(best_conf)} | {_f3(margin)} | {_pct(inc)} |"
        )
    lines.append("")

    gate_eval = evaluation.get("gate_rule_05")
    if gate_eval:
        lines.extend([
            "### Uncalibrated 0.5 Gate-Rule Evaluation (Confound Comparison Without Abstention)",
            "",
            "| Split / Slice | Main Macro-F1 | Best Confound (0.5) | Margin over Confound | Inconclusive Rate |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for split, f1 in gate_eval.get("macro_f1", {}).items():
            conf_map = gate_eval.get("confound_macro_f1", {}).get(split)
            best_conf = max(conf_map.values()) if conf_map else None
            margin = gate_eval.get("margin_over_best_confound", {}).get(split)
            inc = gate_eval.get("inconclusive_rate", {}).get(split)
            lines.append(
                f"| `{split}` | {_f3(f1)} | {_f3(best_conf)} | {_f3(margin)} | {_pct(inc)} |"
            )
        lines.append("")

    absent_slices = dataset.get("absent_slices") or []
    if absent_slices:
        lines.append(
            "Held-out slices not present in this frozen dataset: "
            + ", ".join(f"`{name}`" for name in absent_slices)
            + "."
        )
        lines.append("")

    # Section 7: Document-Level Spliced Documents & Smoothing
    spliced = payload.get("spliced")
    smoothing = payload.get("smoothing")
    if spliced or smoothing:
        lines.extend([
            "## 7. Document-Level Spliced-Document and Smoothing Results",
            "",
        ])
        if spliced and spliced.get("live"):
            lines.extend(["### Spliced Documents (Live Evaluation)", ""])
            lines.extend(_render_spliced_table(spliced["live"]))
            lines.append("")
        if spliced and (spliced.get("artifact") or {}).get("model_results"):
            art = spliced["artifact"]
            model_res = art["model_results"]
            sd_key = "strong disagreement 0.99"
            if sd_key not in model_res:
                sd_key = next((k for k in model_res if k.startswith("strong disagreement")), "")
            if sd_key and sd_key in model_res:
                for sub_name in ("test split", "test split, gaps allowed", "unseen models"):
                    sub = model_res[sd_key].get(sub_name)
                    if sub:
                        lines.extend([
                            f"### Spliced Documents — `{sub_name}` (`{sd_key}`)",
                            "",
                        ])
                        lines.extend(_render_spliced_table(sub))
                        lines.append("")
            pooled = model_res.get("pooled family, unseen models")
            if pooled:
                lines.append(
                    "Pooled Stage 2 family accuracy on unseen models: "
                    + ", ".join(f"`{k}`={_pct(v)}" for k, v in pooled.items() if k.startswith("m="))
                    + "."
                )
                lines.append("")

        if smoothing and smoothing.get("live"):
            live_sm = smoothing["live"]
            lines.extend([
                "### Neighbour-Score Smoothing Comparison (Live Evaluation)",
                "",
                "| Split | Macro-F1 (Without) | Macro-F1 (With) | Inconclusive (Without) | Inconclusive (With) |",
                "| --- | ---: | ---: | ---: | ---: |",
            ])
            for split in live_sm.get("macro_f1_without_smoothing", {}):
                lines.append(
                    f"| `{split}` | {_f3(live_sm['macro_f1_without_smoothing'].get(split))} | "
                    f"{_f3(live_sm['macro_f1_with_smoothing'].get(split))} | "
                    f"{_pct(live_sm['inconclusive_rate_without_smoothing'].get(split))} | "
                    f"{_pct(live_sm['inconclusive_rate_with_smoothing'].get(split))} |"
                )
            lines.append("")

        if smoothing and (smoothing.get("artifact") or {}).get("model_results"):
            sm_art = smoothing["artifact"]["model_results"]
            stay = (sm_art.get("smoothing") or {}).get("stay_probability")
            lines.extend([
                f"### Neighbour-Score Smoothing Comparison (`smoothing-eval.json`, fitted `stay_probability={_f4(stay)}`)",
                "",
                "| Split | Macro-F1 (Without) | Macro-F1 (With) | Inconclusive (Without) | Inconclusive (With) | Overall Writer FA (Without → With) |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ])
            mf1_wo = (sm_art.get("macro_f1") or {}).get("without_smoothing", {})
            mf1_w = (sm_art.get("macro_f1") or {}).get("with_smoothing", {})
            inc_wo = (sm_art.get("inconclusive_rate") or {}).get("without_smoothing", {})
            inc_w = (sm_art.get("inconclusive_rate") or {}).get("with_smoothing", {})
            fa_wo = (sm_art.get("false_accusations") or {}).get("without_smoothing", {})
            fa_w = (sm_art.get("false_accusations") or {}).get("with_smoothing", {})
            for split in mf1_wo:
                r_wo = (fa_wo.get(split) or {}).get("overall", {}).get("all")
                r_w = (fa_w.get(split) or {}).get("overall", {}).get("all")
                fa_cell = (
                    f"{r_wo['writer_accused']}/{r_wo['writer_trials']} → {r_w['writer_accused']}/{r_w['writer_trials']}"
                    if r_wo and r_w else "n/a"
                )
                lines.append(
                    f"| `{split}` | {_f3(mf1_wo.get(split))} | {_f3(mf1_w.get(split))} | "
                    f"{_pct(inc_wo.get(split))} | {_pct(inc_w.get(split))} | {fa_cell} |"
                )
            lines.append("")
            sp_wo = (sm_art.get("spliced") or {}).get("without_smoothing", {})
            sp_w = (sm_art.get("spliced") or {}).get("with_smoothing", {})
            if sp_wo and sp_w:
                lines.extend([
                    "Note: `Docs Flagged` is Document-level False accusations on `none`, and Document-level AI detection on `some` and `all`.",
                    "",
                    "| Spliced Mix | AI Recall (Without → With) | Docs Flagged (Without → With) | Paragraph Macro-F1 (Without → With) |",
                    "| --- | ---: | ---: | ---: |",
                ])
                for mix in ("none", "some", "all"):
                    if mix in sp_wo and mix in sp_w:
                        lines.append(
                            f"| `{mix}` | {_pct(sp_wo[mix]['ai_recall'])} → {_pct(sp_w[mix]['ai_recall'])} | "
                            f"{sp_wo[mix]['documents_flagged']}/{sp_wo[mix]['documents']} → "
                            f"{sp_w[mix]['documents_flagged']}/{sp_w[mix]['documents']} | "
                            f"{_f3(sp_wo[mix]['paragraph_macro_f1'])} → {_f3(sp_w[mix]['paragraph_macro_f1'])} |"
                        )
                lines.append("")

    # Section 8: Stress Tests & Perplexity Ablation
    stress = payload.get("stress")
    ablation = payload.get("ablation")
    if stress or ablation:
        lines.extend([
            "## 8. Stress Tests and Perplexity Ablation",
            "",
        ])
        if stress and (stress.get("unseen_model_artifact") or {}).get("model_results"):
            unseen_res = stress["unseen_model_artifact"]["model_results"]
            point_key = _UNSEEN_BAND_POINT if _UNSEEN_BAND_POINT in unseen_res else next(iter(unseen_res))
            point_data = unseen_res[point_key]
            unseen_groups = point_data.get("unseen models", {})
            seen_groups = point_data.get("training models, same triplets", {})
            lines.extend([
                f"### Stress Test: Unseen AI Models (`unseen-model-eval.json`, `{point_key}`)",
                "",
                "| Group | Unseen Recall (n) | Unseen Family Acc | Paired Training Recall (n) |",
                "| --- | ---: | ---: | ---: |",
            ])
            for group, u_stats in unseen_groups.items():
                s_stats = seen_groups.get(group)
                paired = f"{_pct(s_stats['recall'])} ({s_stats['n']})" if s_stats else "n/a"
                lines.append(
                    f"| `{group}` | {_pct(u_stats['recall'])} ({u_stats['n']}) | "
                    f"{_pct(u_stats.get('family_correct'))} | {paired} |"
                )
            lines.append("")

        polish_rows = None
        polish_title = None
        if stress and stress.get("live_polish"):
            polish_rows = stress["live_polish"]
            polish_title = "### Stress Test: AI-Polished Human Prose (Live Evaluation)"
        elif stress and (stress.get("polish_artifact") or {}).get("model_results"):
            polish_rows = {
                k: v for k, v in stress["polish_artifact"]["model_results"].items()
                if k != "settings" and isinstance(v, Mapping)
            }
            polish_title = "### Stress Test: AI-Polished Human Prose (`stress-polish.json`)"
        if polish_rows and polish_title:
            lines.extend([
                polish_title,
                "",
                "| Group | Paragraphs | AI-Flagged Share | Inconclusive Share | Verdict Counts |",
                "| --- | ---: | ---: | ---: | --- |",
            ])
            for group, item in polish_rows.items():
                verdicts_str = ", ".join(f"{k}={v}" for k, v in sorted(item.get("verdicts", {}).items()))
                lines.append(
                    f"| `{group}` | {item['paragraphs']} | {_pct(item['ai_share'])} | "
                    f"{_pct(item['inconclusive_share'])} | {verdicts_str} |"
                )
            lines.append("")

        ablation_map = None
        ablation_source = None
        ablation_main_label = model["name"]
        if ablation and ablation.get("live"):
            ablation_map = ablation["live"]
            ablation_source = "Live Evaluation"
        elif ablation and (ablation.get("artifact") or {}).get("ablation_comparisons"):
            ablation_map = ablation["artifact"]["ablation_comparisons"]
            ablation_source = "`perplexity-ablation.json`"
            ablation_main_label = ablation["artifact"].get("main_scorer") or model["name"]
        if ablation_map:
            lines.extend([
                f"### Perplexity Ablation Comparison ({ablation_source})",
                "",
                "Perplexity is an evaluation-only ablation (excluded from `assess` and the reviewer app) "
                "showing how perplexity-based detectors treat L2 writers compared to the main model "
                "(control cohort combines PERSUADE `non-ELL` per ADR-0004 and ICNALE `ENS`).",
                "",
                "| Split | Scorer | Macro-F1 | Confound Margin | Non-ELL / Control FA | L2 Writer FA | L2 / Control Ratio |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ])
            for split, comp in ablation_map.items():
                entries = [(ablation_main_label, comp["main"])] + list(comp.get("ablations", {}).items())
                for scorer_label, summary in entries:
                    gap = summary.get("false_accusation_gap") or {}
                    ratio = gap.get("l2_to_native_ratio")
                    ratio_str = f"{ratio:.2f}×" if ratio is not None else gap.get("status", "n/a")
                    lines.append(
                        f"| `{split}` | `{scorer_label}` | {_f3(summary.get('macro_f1'))} | "
                        f"{_f3(summary.get('margin_over_best_confound'))} | "
                        f"{_pct(gap.get('native_writer_rate'))} | "
                        f"{_pct(gap.get('l2_writer_rate'))} | {ratio_str} |"
                    )
            lines.append("")

    # Section 9: Reproducibility & Settings
    repro = payload["reproducibility"]
    ds_settings = model["decision_settings"]
    lines.extend([
        "## 9. Reproducibility and Governance",
        "",
        f"- **Frozen dataset hash:** `{repro['dataset_hash']}`",
        f"- **Main Scorer:** `{model['name']}`",
        f"- **Decision settings:** `temperature={ds_settings['temperature']}`, "
        f"`minimum_words={ds_settings['minimum_words']}`, "
        f"`human_threshold={ds_settings['human_threshold']}`, "
        f"`ai_threshold={ds_settings['ai_threshold']}`, "
        f"`length_thresholds={ds_settings['length_thresholds']}`, "
        f"`strong_disagreement={ds_settings['strong_disagreement']}`, "
        f"`smoothing={ds_settings['smoothing']}`",
    ])
    if repro.get("command"):
        lines.append(f"- **Command:** `{repro['command']}`")
    if repro.get("supplementary_files_loaded"):
        lines.append(
            "- **Supplementary artifacts loaded:** "
            + ", ".join(f"`{f}`" for f in repro["supplementary_files_loaded"])
        )
    if repro.get("supplementary_files_skipped"):
        lines.append(
            "- **Supplementary artifacts skipped (dataset hash mismatch):** "
            + ", ".join(f"`{f}`" for f in repro["supplementary_files_skipped"])
        )
    lines.append(
        "- **Corpus redistribution:** None. This report contains only aggregate statistics and "
        "reproducibility metadata; zero raw corpus Paragraphs are redistributed (ADR-0003)."
    )
    lines.append("")
    return "\n".join(lines)
