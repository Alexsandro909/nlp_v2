import json
import socket
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from .generation import AISource

type Payload = dict[str, Any]
type Result = tuple[str, str, int | None]  # text, failure reason, nanodollars


@dataclass(frozen=True)
class BatchResults:
    rows: Mapping[str, Payload]
    date: str
    missing_uncharged: bool = False


class SubmissionRejected(Exception):
    """The provider definitively rejected creation of the batch."""


def rejection_reason(message: str, code: str) -> str:
    if "temperature" in message.lower():
        return "temperature rejected"
    return code


def submit(source: AISource, client: Any, lines: Sequence[Payload], reference: str) -> str:
    import httpx2
    from anthropic import APIStatusError as AnthropicStatusError
    from openai import APIStatusError as OpenAIStatusError

    if source == "ChatGPT":
        data = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
        try:
            uploaded = client.files.create(
                file=(f"{reference}.jsonl", data.encode("utf-8")), purpose="batch",
            )
        except Exception:
            raise SubmissionRejected("OpenAI input upload failed before batch creation") from None
    try:
        if source == "Claude":
            return client.messages.batches.create(requests=lines).id
        return client.batches.create(
            input_file_id=uploaded.id, endpoint="/v1/chat/completions",
            completion_window="24h", metadata={"generation_job": reference},
        ).id
    except (AnthropicStatusError, OpenAIStatusError) as exc:
        if exc.status_code in (400, 401, 403, 404, 413, 422, 429):
            raise SubmissionRejected(
                rejection_reason(exc.message, f"HTTP {exc.status_code}")
            ) from None
        raise
    except Exception as exc:
        cause: BaseException | None = exc
        while cause is not None:
            if isinstance(cause, (httpx2.ConnectError, httpx2.ConnectTimeout, ConnectionRefusedError, socket.gaierror)):
                raise SubmissionRejected("Connection failed before batch creation") from None
            cause = cause.__cause__
        raise


def results(
    source: AISource, client: Any, batch_id: str, expected: set[str],
) -> BatchResults | None:
    if source == "Claude":
        job = client.messages.batches.retrieve(batch_id)
        if job.processing_status != "ended":
            return None
        rows = {
            item.custom_id: item.result.model_dump(mode="json")
            for item in client.messages.batches.results(batch_id)
        }
        date = job.ended_at or datetime.now(timezone.utc)
        counts = job.request_counts
        all_billable_present = (
            set(rows) <= expected and _request_count(source, job) == len(expected)
            and sum(row["type"] == "succeeded" for row in rows.values()) == counts.succeeded
        )
        return BatchResults(rows, date.isoformat(), missing_uncharged=all_billable_present)
    job = client.batches.retrieve(batch_id)
    if job.status not in {"completed", "failed", "expired", "cancelled"}:
        return None
    output = _openai_file(client, job.output_file_id)
    errors = _openai_file(client, job.error_file_id)
    rows = {row["custom_id"]: row for row in (*output, *errors)}
    timestamp = job.completed_at or job.expired_at or job.cancelled_at or job.failed_at
    date = datetime.fromtimestamp(timestamp, timezone.utc) if timestamp else datetime.now(timezone.utc)
    counts = job.request_counts
    billable_present = (
        job.status in {"expired", "cancelled"} and counts is not None
        and set(rows) <= expected and counts.total == len(expected)
        and counts.completed == len(output)
    )
    return BatchResults(rows, date.isoformat(), missing_uncharged=job.status == "failed" or billable_present)


def cancel(source: AISource, client: Any, batch_id: str) -> None:
    if source == "Claude":
        client.messages.batches.cancel(batch_id)
    else:
        client.batches.cancel(batch_id)


class DirectRequestError(Exception):
    """A direct request may succeed if tried again (connection, rate limit or server error)."""


def send_direct(client: Any, line: Payload) -> Payload:
    """Send one stored OpenAI batch line to the regular API and shape the reply like a batch row."""
    from openai import APIStatusError

    try:
        response = client.chat.completions.create(**line["body"])
    except APIStatusError as exc:
        if exc.status_code == 429 or exc.status_code >= 500:
            raise DirectRequestError(f"HTTP {exc.status_code}") from None
        body = {"error": {"message": exc.message, "code": None}}
        return {"custom_id": line["custom_id"], "response": {"status_code": exc.status_code, "body": body}}
    except Exception as exc:
        raise DirectRequestError(type(exc).__name__) from None
    body = response.model_dump(mode="json")
    return {"custom_id": line["custom_id"], "response": {"status_code": 200, "body": body}}


def default_client(source: AISource) -> Any:
    # Retrying a create after a lost response can create a second paid batch.
    if source == "Claude":
        from anthropic import Anthropic

        return Anthropic(max_retries=0)
    from openai import OpenAI

    return OpenAI(max_retries=0)


def _openai_file(client: Any, file_id: str | None) -> list[Payload]:
    if not file_id:
        return []
    return [json.loads(line) for line in client.files.content(file_id).text.splitlines() if line.strip()]


def _request_count(source: AISource, job: Any) -> int | None:
    counts = job.request_counts
    if source == "ChatGPT":
        return None if counts is None else counts.total
    return counts.processing + counts.succeeded + counts.errored + counts.canceled + counts.expired


def validate_submission(
    source: AISource, client: Any, batch_id: str, reference: str,
    expected: set[str], started_at: int | None,
) -> None:
    if source == "Claude":
        job = client.messages.batches.retrieve(batch_id)
        if started_at is not None and job.created_at.timestamp() < started_at - 60:
            raise ValueError("Claude batch predates this submission.")
        if job.processing_status != "ended":
            raise ValueError("Claude request IDs are available once the remote batch ends.")
        ids = [row.custom_id for row in client.messages.batches.results(batch_id)]
    else:
        job = client.batches.retrieve(batch_id)
        if (job.metadata or {}).get("generation_job") != reference:
            raise ValueError("OpenAI batch has different generation_job metadata.")
        if job.endpoint != "/v1/chat/completions":
            raise ValueError("OpenAI batch uses a different endpoint.")
        ids = [row["custom_id"] for row in _openai_file(client, job.input_file_id)]
    count = _request_count(source, job)
    if (count is not None and count != len(expected)) or len(ids) != len(expected) or set(ids) != expected:
        raise ValueError("Remote batch request count or IDs do not match the reservation.")


def find_submission(
    source: AISource, client: Any, reference: str, expected: set[str], started_at: int | None,
) -> str | None:
    if source == "ChatGPT":
        for job in client.batches.list():
            if (job.metadata or {}).get("generation_job") == reference:
                return job.id
        return None
    for job in client.messages.batches.list():
        if started_at is not None and job.created_at.timestamp() < started_at - 60:
            continue
        count = _request_count(source, job)
        if job.processing_status != "ended":
            if count is None or count <= len(expected):
                raise ValueError("A possible Claude batch is still processing. Check again once it ends.")
            continue
        if count != len(expected):
            continue
        ids = {row.custom_id for row in client.messages.batches.results(job.id)}
        if expected & ids:
            return job.id
        if len(ids) != len(expected):
            raise ValueError("A possible Claude batch has incomplete result IDs. Keep its reservation.")
    return None


def read_result(source: AISource, row: Payload, rates: list[int]) -> Result:
    input_rate, output_rate, cached_rate = rates
    if source == "Claude":
        status = row["type"]
        if status != "succeeded":
            error = row.get("error", {}).get("error", {})
            return "", rejection_reason(error.get("message", ""), status), 0
        message = row["message"]
        usage = message["usage"]
        cost = (usage["input_tokens"] * input_rate + usage["output_tokens"] * output_rate
                + (usage.get("cache_read_input_tokens") or 0) * cached_rate)
        # These requests do not opt into cache writes.
        text = "".join(block["text"] for block in message["content"] if block["type"] == "text")
        if message["stop_reason"] == "max_tokens":
            return text, "output reached token limit", cost
        reason = "" if text.strip() and message["stop_reason"] != "refusal" else "no usable text"
        return text, reason, cost

    response = row.get("response") or {}
    body = response.get("body") or {}
    usage = body.get("usage")
    error = row.get("error") or body.get("error") or {}
    if usage is None:
        status = response.get("status_code", 0)
        cost = 0 if 400 <= status < 500 or error.get("code") in {
            "batch_expired", "batch_cancelled",
        } else None
        return "", rejection_reason(error.get("message", ""), "request failed"), cost
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens") or 0
    writes = details.get("cache_write_tokens") or 0
    cost = ((usage["prompt_tokens"] - cached) * input_rate
            + (writes * input_rate + 3) // 4 + cached * cached_rate
            + usage["completion_tokens"] * output_rate)
    choices = body.get("choices") or []
    text = choices[0]["message"].get("content") if choices else None
    if choices and choices[0].get("finish_reason") == "length":
        return text or "", "output reached token limit", cost
    return text or "", "" if text and text.strip() else "no usable text", cost
