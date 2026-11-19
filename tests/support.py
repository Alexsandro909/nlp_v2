from collections.abc import Mapping, Sequence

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
