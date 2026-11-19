"""Run the synthetic live check with API keys and GENERATION_LEDGER_PATH set."""

import os
from collections import Counter
from dataclasses import replace

from paragraph_provenance.batch_generation import BatchGenerator
from paragraph_provenance.generation import AI_SOURCES, GeneratedText, GenerationRequest, WritingContext
from paragraph_provenance.generation_config import GenerationConfig


def main() -> None:
    if not os.environ.get("GENERATION_LEDGER_PATH"):
        raise SystemExit("Set GENERATION_LEDGER_PATH to the shared spend ledger.")
    generator = BatchGenerator(GenerationConfig(seed=7))
    requests = []
    for source in AI_SOURCES:
        for index in range(10):
            context_id = f"batch-verification-v1:{index}:0"
            context = WritingContext(
                context_id, "Explain one way a public library can serve its neighbourhood.",
                ("Our local library used to be quiet after school. A new study group changed that.",),
            )
            request = GenerationRequest(context, 55, source, "", "plain", 0.7, f"{context_id}:{source}")
            requests.append(generator.assign(request))

    print("Model counts", dict(Counter(request.model for request in requests)), flush=True)
    print("Verification estimate USD", generator.estimate_cost(requests), flush=True)
    outcomes = generator.generate(requests)
    success = True
    for source in AI_SOURCES:
        selected = [outcomes[request.request_id] for request in requests if request.source == source]
        succeeded = sum(isinstance(outcome, GeneratedText) for outcome in selected)
        spend = sum(outcome.cost_usd or 0 for outcome in selected)
        print(f"{source} {succeeded}/{len(selected)} succeeded, recorded USD {spend:.9f}", flush=True)
        for outcome in selected:
            if not isinstance(outcome, GeneratedText):
                print(f"{source} failure: {outcome.reason}", flush=True)
        success &= succeeded == len(selected)

    # Deliberately send temperature on one Claude 5.5 request to check the documented rejection.
    model = "claude-haiku-5-5"
    config = GenerationConfig()
    probe_generator = BatchGenerator(
        replace(config, models={**config.models, model: replace(config.models[model], temperature=True)})
    )
    probe_id = "batch-temperature-probe-v1:0:0:Claude"
    probe = GenerationRequest(
        WritingContext(probe_id, "Describe a small garden.", ()), 25,
        "Claude", model, "plain", 0.7, probe_id,
    )
    outcome = probe_generator.generate([probe])[probe_id]
    reason = outcome.reason if not isinstance(outcome, GeneratedText) else "accepted"
    print(f"Claude temperature probe: {reason}, recorded USD {outcome.cost_usd}", flush=True)
    if not success or reason != "temperature rejected":
        raise SystemExit("Live verification did not meet acceptance.")


if __name__ == "__main__":
    main()
