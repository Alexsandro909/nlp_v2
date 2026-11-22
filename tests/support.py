import json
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
        # Candidate 0 is keyed "context:source"; candidate k > 0 is "context:source:k", falling
        # back to the candidate 0 output when not scripted.
        by_context = {}
        for request in requests:
            key = f"{request.writing_context.context_id}:{request.source}"
            by_context[f"{key}:{request.candidate}" if request.candidate else key] = request
        self.requests.update(by_context)
        return {request.request_id: self.outputs.get(key, self.outputs[key.rsplit(":", 1)[0]])
                if request.candidate else self.outputs[key]
                for key, request in by_context.items()}


class StubScorer:
    def __init__(self, scores: Mapping[str, ParagraphScore]):
        self.scores = scores

    def score(self, paragraphs: Sequence[str]) -> Sequence[ParagraphScore]:
        return [self.scores[text] for text in paragraphs]


class ClaudeBatchStub:
    def __init__(self, *, input_tokens=100, text="The library lends gardening tools."):
        self.batches = []
        self.input_tokens = input_tokens
        self.text = text
        self.interrupt_create = False
        self.interrupt_poll = False
        self.refuse_connection = False
        self.stop_reason = "end_turn"
        self.messages = SimpleNamespace(batches=self)

    def create(self, *, requests):
        if self.refuse_connection:
            raise ConnectionRefusedError("Synthetic refused connection")
        self.batches.append(requests)
        if self.interrupt_create:
            self.interrupt_create = False
            raise ConnectionError("Synthetic lost create response")
        return SimpleNamespace(id=str(len(self.batches)))

    def retrieve(self, batch_id):
        if self.interrupt_poll:
            self.interrupt_poll -= 1
            raise ConnectionError("Synthetic polling interruption")
        return SimpleNamespace(
            id=batch_id, processing_status="ended",
            created_at=datetime.now(timezone.utc),
            ended_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            request_counts=SimpleNamespace(
                processing=0, succeeded=len(self.batches[int(batch_id) - 1]),
                errored=0, canceled=0, expired=0,
            ),
        )

    def list(self):
        return [self.retrieve(str(index)) for index in range(1, len(self.batches) + 1)]

    def results(self, batch_id):
        for request in self.batches[int(batch_id) - 1]:
            message = {
                "type": "succeeded",
                "message": {
                    "content": [{"type": "text", "text": self.text}],
                    "stop_reason": self.stop_reason,
                    "usage": {"input_tokens": self.input_tokens, "output_tokens": 20},
                },
            }
            yield SimpleNamespace(
                custom_id=request["custom_id"],
                result=SimpleNamespace(model_dump=lambda *, mode: message),
            )


class OpenAIBatchStub:
    def __init__(self):
        self.batches = SimpleNamespace(create=self.create_batch, retrieve=self.jobs_get, list=self.list_jobs,
                                       cancel=self.cancel_batch)
        self.files = SimpleNamespace(create=self.create_file, content=self.file_content)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create_completion))
        self.hold = False  # Leave new batches in progress until cancelled.
        self.finish_before_cancel = 0
        self.poll_outage = False
        self.planned = {}
        self.direct = []
        self.jobs = {}
        self.contents = {}
        self.sent = []
        self.lose_response = False
        self.skip_last = False
        self.unknown_missing_cost = False

    def create_file(self, *, file, purpose):
        assert purpose == "batch"
        name, data = file
        self.contents[name] = data.decode("utf-8")
        return SimpleNamespace(id=name)

    def file_content(self, file_id):
        return SimpleNamespace(text=self.contents[file_id])

    def create_batch(self, *, input_file_id, endpoint, completion_window, metadata):
        assert endpoint == "/v1/chat/completions" and completion_window == "24h"
        requests = [json.loads(line) for line in self.contents[input_file_id].splitlines()]
        self.sent.extend(requests)
        job_id = f"batch_{len(self.jobs) + 1}"
        output_id = f"{job_id}_output"
        processed = requests[:-1] if self.skip_last else requests
        lines = [json.dumps({"custom_id": request["custom_id"],
                             "response": {"status_code": 200, "body": self.body()}})
                 for request in processed]
        if self.hold:
            self.planned[job_id] = lines
            lines = []
        self.contents[output_id] = "\n".join(lines)
        job = SimpleNamespace(
            id=job_id, status="in_progress" if self.hold else "expired" if self.skip_last else "completed",
            metadata=metadata, endpoint=endpoint, input_file_id=input_file_id,
            output_file_id=output_id, error_file_id=None,
            request_counts=SimpleNamespace(
                total=len(requests), completed=len(requests) if self.unknown_missing_cost else len(processed),
                failed=0,
            ),
            completed_at=1_800_000_000, cancelled_at=None, expired_at=None, failed_at=None,
        )
        self.jobs[job_id] = job
        if self.lose_response:
            raise ConnectionError("Synthetic lost create response")
        return job

    @staticmethod
    def body():
        return {
            "usage": {
                "prompt_tokens": 120, "completion_tokens": 30,
                "prompt_tokens_details": {"cached_tokens": 20, "cache_write_tokens": 40},
            },
            "choices": [{"finish_reason": "stop", "message": {
                "content": "Library workshops teach neighbours to repair broken appliances, "
                           "which saves money and gives them a reason to meet regularly.",
            }}],
        }

    def jobs_get(self, batch_id):
        job = self.jobs[batch_id]
        if self.poll_outage and job.status == "in_progress":
            raise ConnectionError("Synthetic polling interruption")
        return job

    def cancel_batch(self, batch_id):
        job = self.jobs[batch_id]
        kept = self.planned.pop(batch_id, [])[:self.finish_before_cancel]
        self.contents[job.output_file_id] = "\n".join(kept)
        job.status, job.cancelled_at, job.completed_at = "cancelled", 1_800_000_100, None
        job.request_counts.completed = len(kept)
        return job

    def create_completion(self, **body):
        self.direct.append(body)
        return SimpleNamespace(model_dump=lambda *, mode: self.body())

    def list_jobs(self):
        return list(self.jobs.values())
