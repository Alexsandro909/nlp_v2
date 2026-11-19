import json
from collections.abc import Mapping, Sequence
from typing import Any

from anthropic import Anthropic, APIStatusError as AnthropicStatusError
from openai import OpenAI, APIStatusError as OpenAIStatusError

from .generation import AISource

type Payload = dict[str, Any]
type Result = tuple[str, str, int | None]  # text, failure reason, nanodollars


class SubmissionRejected(Exception):
    """The provider definitively rejected creation of the batch."""


def rejection_reason(message: str, code: str) -> str:
    if "temperature" in message.lower():
        return "temperature rejected"
    return code


def submit(source: AISource, client: Any, lines: Sequence[Payload], reference: str) -> str:
    try:
        if source == "Claude":
            return client.messages.batches.create(requests=lines).id
        data = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
        uploaded = client.files.create(
            file=(f"{reference}.jsonl", data.encode("utf-8")), purpose="batch",
        )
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


def results(
    source: AISource, client: Any, batch_id: str,
) -> Mapping[str, Payload] | None:
    if source == "Claude":
        if client.messages.batches.retrieve(batch_id).processing_status != "ended":
            return None
        return {
            item.custom_id: item.result.model_dump(mode="json")
            for item in client.messages.batches.results(batch_id)
        }
    job = client.batches.retrieve(batch_id)
    if job.status not in {"completed", "failed", "expired", "cancelled"}:
        return None
    rows = {}
    for file_id in (job.output_file_id, job.error_file_id):
        if file_id:
            for line in client.files.content(file_id).text.splitlines():
                row = json.loads(line)
                rows[row["custom_id"]] = row
    if job.status == "failed":
        # OpenAI's failed status means validation failed prior to processing.
        rows[""] = {"validation_failed": True}
    return rows


def default_client(source: AISource) -> Anthropic | OpenAI:
    # Retrying a create after a lost response can create a second paid batch.
    if source == "Claude":
        return Anthropic(max_retries=0)
    return OpenAI(max_retries=0)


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
    return text or "", "" if text and text.strip() else "no usable text", cost
