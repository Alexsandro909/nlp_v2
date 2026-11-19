from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from types import SimpleNamespace

from paragraph_provenance.generation import GeneratedText, GenerationFailure, GenerationRequest
from paragraph_provenance.scoring import ParagraphScore


class ScriptedGenerator:
    def __init__(
        self,
        outputs: Mapping[str, GeneratedText | GenerationFailure],
        *,
        estimated_cost_usd: float = 0.0,
    ):
        self.outputs = dict(outputs)
        self.requests: dict[str, GenerationRequest] = {}
        self.estimated_cost_usd = estimated_cost_usd

    def estimate_cost(self, requests: Sequence[GenerationRequest]) -> float:
        return self.estimated_cost_usd if requests else 0.0

    def generate(
        self, requests: Sequence[GenerationRequest]
    ) -> Mapping[str, GeneratedText | GenerationFailure]:
        self.requests.update((request.request_id, request) for request in requests)
        return {request.request_id: self.outputs[request.request_id] for request in requests}


class StubScorer:
    def __init__(self, scores: Mapping[str, ParagraphScore]):
        self.scores = scores

    def score(self, paragraphs: Sequence[str]) -> Sequence[ParagraphScore]:
        return [self.scores[text] for text in paragraphs]


class ClaudeBatchStub:
    def __init__(self, *, input_tokens=100):
        self.batches = []
        self.input_tokens = input_tokens
        self.interrupt_create = False
        self.interrupt_poll = False
        self.messages = SimpleNamespace(batches=self)

    def create(self, *, requests):
        self.batches.append(requests)
        if self.interrupt_create:
            self.interrupt_create = False
            raise ConnectionError("Synthetic lost create response")
        return SimpleNamespace(id=str(len(self.batches)))

    def retrieve(self, batch_id):
        if self.interrupt_poll:
            self.interrupt_poll = False
            raise ConnectionError("Synthetic polling interruption")
        return SimpleNamespace(
            processing_status="ended", ended_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )

    def results(self, batch_id):
        for request in self.batches[int(batch_id) - 1]:
            message = {
                "type": "succeeded",
                "message": {
                    "content": [{"type": "text", "text": "The library lends gardening tools."}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": self.input_tokens, "output_tokens": 20},
                },
            }
            yield SimpleNamespace(
                custom_id=request["custom_id"],
                result=SimpleNamespace(model_dump=lambda *, mode: message),
            )
