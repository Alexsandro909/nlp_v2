import hashlib
import json
import os
import sqlite3
import sys
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple, cast

from . import batch_providers as providers
from .generation import AISource, GeneratedText, GenerationFailure, GenerationRequest
from .generation_config import GenerationConfig
from .generation_ledger import InvalidLedger, NANODOLLARS, SPEND_CAP, connect

MISSING_RESULT = "provider returned no result"
# Batch is half the standard price, so a direct request costs twice the stored Batch rates.
DIRECT_PRICE_MULTIPLIER = 2
type Outcome = GeneratedText | GenerationFailure


class SpendCapExceeded(RuntimeError):
    pass


class SubmissionUncertain(RuntimeError):
    def __init__(self, job_id: str):
        self.job_id = job_id
        super().__init__(f"Batch {job_id} is awaiting provider submission reconciliation.")


class StoredSettings(NamedTuple):
    request: dict[str, Any]
    line: providers.Payload
    rates: list[int]

    @classmethod
    def load(cls, stored: str) -> "StoredSettings":
        return cls(*json.loads(stored))


@dataclass(frozen=True)
class Prepared:
    request: GenerationRequest
    line: providers.Payload
    rates: tuple[int, int, int]
    reserve: int

    @property
    def settings(self) -> str:
        return json.dumps([asdict(self.request), self.line, self.rates], sort_keys=True)


class BatchGenerator:
    def __init__(
        self,
        config: GenerationConfig | None = None,
        *,
        ledger_path: Path | None = None,
        init_ledger: bool = False,
        clients: Mapping[AISource, Any] | None = None,
        poll_seconds: float = 30,
        poll_attempts: int = 10,
        extra_output_tokens: Mapping[str, int] | None = None,
    ):
        self.config = config or GenerationConfig()
        # Room for a model's thinking on top of the length-based output bound, by model ID. Opus 5.5's
        # adaptive thinking used up the bound on 20 of 33 held-out requests in the full run (ticket 14).
        # It stays out of the config snapshot, so it never changes a frozen dataset's hash.
        self.extra_output_tokens = dict(extra_output_tokens or {})
        configured_path = os.environ.get("GENERATION_LEDGER_PATH")
        if ledger_path is None and not configured_path:
            raise ValueError("Pass ledger_path or set GENERATION_LEDGER_PATH.")
        self.ledger_path = (ledger_path or Path(configured_path or "")).resolve()
        with connect(self.ledger_path, initialize=init_ledger):
            pass
        self.clients = {} if clients is None else dict(clients)
        self.use_default_clients = clients is None
        self.poll_seconds = poll_seconds
        self.poll_attempts = poll_attempts

    def assign(self, request: GenerationRequest, *, held_out: bool = False) -> GenerationRequest:
        return self.config.assign(request, held_out=held_out)

    def prepare_requests(self, requests: Sequence[GenerationRequest]) -> Sequence[GenerationRequest]:
        return [request if request.base_request_id != request.request_id else self.assign(request)
                for request in requests]

    def fingerprint(self) -> dict[str, Any]:
        return self.config.snapshot()

    @property
    def held_out_models(self) -> tuple[str, str]:
        return self.config.claude_held_out, self.config.chatgpt_held_out

    def request_fingerprint(self, request: GenerationRequest) -> providers.Payload:
        return {key: value for key, value in self._prepare(request).line.items() if key != "custom_id"}

    def _ledger_requests(
        self, db: sqlite3.Connection, requests: Sequence[GenerationRequest],
    ) -> list[GenerationRequest]:
        """Resume a pre-hash ledger entry when its request and payload still match."""
        resolved = []
        for request in requests:
            legacy_id = request.base_request_id
            if legacy_id != request.request_id and not db.execute(
                "SELECT 1 FROM attempts WHERE request_id = ? LIMIT 1", (request.request_id,),
            ).fetchone():
                existing = db.execute(
                    "SELECT settings FROM attempts WHERE request_id = ? ORDER BY rowid DESC LIMIT 1",
                    (legacy_id,),
                ).fetchone()
                if existing:
                    legacy = replace(request, request_id=legacy_id)
                    stored = StoredSettings.load(existing["settings"])
                    current = StoredSettings.load(self._prepare(legacy).settings)
                    if stored.request == current.request and stored.line == current.line:
                        request = legacy
            resolved.append(request)
        return resolved

    def _prepare(self, request: GenerationRequest) -> Prepared:
        model = self.config.models[request.model]
        if model.source != request.source:
            raise ValueError("The request model does not belong to its AI Source.")
        if not model.temperature:
            request = replace(request, temperature="provider-default")
        prompt = self.config.prompt(request)
        # Bound text input by UTF-8 byte count plus room for the message wrapper.
        # Stay below the lowest long-context surcharge threshold.
        input_bound = len(prompt.encode("utf-8")) + 512
        if input_bound > 90_000 or request.target_length < 1:
            raise ValueError("Generation requires a positive target length and short-context input.")
        output_bound = min(128_000, max(256, request.target_length * 4 + 64)
                           + self.extra_output_tokens.get(request.model, 0))
        custom_id = hashlib.sha256(request.request_id.encode("utf-8")).hexdigest()[:60]
        body: providers.Payload = {
            "model": request.model, "messages": [{"role": "user", "content": prompt}],
        }
        if request.temperature != "provider-default":
            body["temperature"] = request.temperature
        if request.source == "Claude":
            body.update(
                max_tokens=output_bound, thinking={"type": model.thinking},
                output_config={"effort": model.effort},
            )
            line = {"custom_id": custom_id, "params": body}
        else:
            body.update(max_completion_tokens=output_bound, reasoning_effort=model.effort)
            line = {"custom_id": custom_id, "method": "POST",
                    "url": "/v1/chat/completions", "body": body}
        # Allow for OpenAI cache-write premiums in the upper-bound reservation.
        input_rate = model.input_rate
        if request.source == "ChatGPT":
            input_rate = (input_rate * 5 + 3) // 4
        reserve = input_bound * input_rate + output_bound * model.output_rate
        return Prepared(request, line, (model.input_rate, model.output_rate, model.cached_rate), reserve)

    def _plan(self, db: sqlite3.Connection, requests: Sequence[GenerationRequest]):
        pending: dict[tuple[AISource, str], list[Prepared]] = {}
        jobs: dict[str, None] = {}
        complete: dict[str, Outcome] = {}
        seen = set()
        for request in requests:
            entry = self._prepare(request)
            if request.request_id in seen:
                raise ValueError("Duplicate generation request ID.")
            seen.add(request.request_id)
            existing = db.execute("""
                SELECT * FROM attempts WHERE request_id = ? ORDER BY rowid DESC LIMIT 1
            """, (request.request_id,)).fetchone()
            if existing:
                stored = StoredSettings.load(existing["settings"])
                current = StoredSettings.load(entry.settings)
                if stored.request != current.request or stored.line != current.line:
                    raise ValueError(f"Generation settings changed for {request.request_id!r}.")
                if existing["outcome"] is None:
                    jobs[existing["job"]] = None
                    continue
                if not existing["retryable"]:
                    complete[request.request_id] = _outcome(existing["outcome"], retryable=False)
                    continue
            # OpenAI Batch requires a single model per input file.
            model = request.model if request.source == "ChatGPT" else ""
            pending.setdefault((request.source, model), []).append(entry)
        return pending, jobs, complete

    def estimate_cost(self, requests: Sequence[GenerationRequest]) -> float:
        with connect(self.ledger_path) as db, db:
            db.execute("BEGIN")
            pending, _, _ = self._plan(db, self._ledger_requests(db, requests))
            return sum(entry.reserve for entries in pending.values() for entry in entries) / NANODOLLARS

    def generate(self, requests: Sequence[GenerationRequest]) -> Mapping[str, Outcome]:
        if not requests:
            return {}
        with connect(self.ledger_path) as db:
            self._refresh_missing(db, self._ledger_requests(db, requests))
            with db:
                db.execute("BEGIN IMMEDIATE")
                ledger_requests = self._ledger_requests(db, requests)
                pending, jobs, complete = self._plan(db, ledger_requests)
                estimate = sum(entry.reserve for entries in pending.values() for entry in entries)
                total = db.execute("SELECT COALESCE(SUM(charge), 0) FROM attempts").fetchone()[0]
                if estimate:
                    print(f"Generation estimate {estimate / NANODOLLARS:.6f} USD "
                          f"({total / NANODOLLARS:.6f} already spent or reserved).", file=sys.stderr, flush=True)
                if estimate and total + estimate > SPEND_CAP:
                    raise SpendCapExceeded("Generation would exceed the cumulative US$20 cap.")
                for (source, _), entries in pending.items():
                    for chunk in _batch_chunks(entries):
                        job = uuid.uuid4().hex
                        db.execute("INSERT INTO jobs VALUES (?, ?, NULL, 'reserved')", (job, source))
                        db.executemany("""
                            INSERT INTO attempts (job, request_id, settings, charge) VALUES (?, ?, ?, ?)
                        """, [(job, item.request.request_id, item.settings, item.reserve) for item in chunk])
                        jobs[job] = None

            for job in jobs:
                complete.update(self._finish(db, job))
        return {request.request_id: complete[stored.request_id]
                for request, stored in zip(requests, ledger_requests, strict=True)}

    def _refresh_missing(self, db: sqlite3.Connection, requests: Sequence[GenerationRequest]) -> None:
        unresolved: dict[str, list[sqlite3.Row]] = {}
        for request in requests:
            for row in db.execute("""
                SELECT * FROM attempts WHERE request_id = ?
                  AND retryable = 1 AND charge > 0 AND json_extract(outcome, '$.reason') = ?
            """, (request.request_id, MISSING_RESULT)):
                unresolved.setdefault(row["job"], []).append(row)
        for job_id, entries in unresolved.items():
            job = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            source = cast(AISource, job["source"])
            expected = _custom_ids(db.execute("SELECT * FROM attempts WHERE job = ?", (job_id,)).fetchall())
            try:
                batch = providers.results(source, self._client(source), job["remote_id"], expected)
                if batch is None or not batch.rows.keys() <= expected:
                    continue
                settled = []
                for entry in entries:
                    item = StoredSettings.load(entry["settings"])
                    row = batch.rows.get(item.line["custom_id"])
                    result = providers.read_result(source, row, item.rates) if row is not None else (
                        "", MISSING_RESULT, 0 if batch.missing_uncharged else None,
                    )
                    if result[2] is not None:
                        settled.append((entry, result))
            except Exception:
                # If the provider can no longer show the historical result, keep the reservation.
                continue
            self._record(db, job_id, settled, date=batch.date, refresh=True)

    def resume_submission(self, job_id: str, provider_batch_id: str) -> None:
        """Validate and attach or correct a provider batch ID before outcomes are recorded."""
        if not provider_batch_id.strip():
            raise ValueError("A provider batch ID is required.")
        with connect(self.ledger_path) as db, db:
            db.execute("BEGIN IMMEDIATE")
            job, entries = self._unresolved(db, job_id)
            source = cast(AISource, job["source"])
            duplicate = db.execute("SELECT 1 FROM jobs WHERE source = ? AND remote_id = ? AND id <> ?",
                                   (source, provider_batch_id, job_id)).fetchone()
            if duplicate:
                raise ValueError("Provider batch is already attached to another reservation.")
            providers.validate_submission(
                source, self._client(source), provider_batch_id, job_id, _custom_ids(entries),
                _started_at(db, job_id),
            )
            db.execute("UPDATE jobs SET remote_id = ?, state = 'submitted' WHERE id = ?",
                       (provider_batch_id, job_id))

    def abandon_submission(self, job_id: str) -> None:
        """Release an unresolved submission only after checking the provider for it."""
        with connect(self.ledger_path) as db, db:
            db.execute("BEGIN IMMEDIATE")
            job, entries = self._unresolved(db, job_id)
            source = cast(AISource, job["source"])
            matched = providers.find_submission(
                source, self._client(source), job_id, _custom_ids(entries),
                _started_at(db, job_id),
            )
            if matched:
                raise ValueError(f"Remote batch {matched} may match. Use resume_submission to validate it.")
            self._record(db, job_id, [(entry, ("", "submission abandoned", 0)) for entry in entries])

    def complete_directly(self, job_id: str, *, workers: int = 8) -> None:
        """Cancel a slow OpenAI batch and send its unfinished requests through the regular API.

        Results the batch already produced are kept at the Batch price. The rest are sent
        unchanged under the same request IDs and recorded at the standard price.
        """
        with connect(self.ledger_path) as db:
            job, entries = self._unresolved(db, job_id)
            source = cast(AISource, job["source"])
            if source != "ChatGPT" or job["state"] != "submitted":
                raise ValueError("Only a submitted OpenAI batch can be completed directly.")
            remote_id = job["remote_id"]
            client = self._client(source)
            settings = [StoredSettings.load(entry["settings"]) for entry in entries]
            expected = {item.line["custom_id"] for item in settings}
            try:
                providers.cancel(source, client, remote_id)
            except Exception as error:
                # A batch that already ended cannot be cancelled; its results are read below.
                print(f"Cancelling batch {remote_id} failed ({type(error).__name__}); "
                      "waiting for it to end.", file=sys.stderr, flush=True)
            batch = self._poll(source, client, remote_id, expected)
            if not batch.rows.keys() <= expected:
                raise ValueError("Batch results contain unexpected request IDs.")
            outcomes, resend = [], []
            for entry, item in zip(entries, settings, strict=True):
                row = batch.rows.get(item.line["custom_id"])
                if row is None and not batch.missing_uncharged:
                    raise ValueError("The batch may have charged for results it did not return. "
                                     "Rerun the pilot to read them later.")
                result = None if row is None else providers.read_result(source, row, item.rates)
                if result is None or (result[1] and result[2] == 0):
                    resend.append((entry, item))
                else:
                    outcomes.append((entry, result))
            print(f"Batch {remote_id} kept {len(outcomes)} results; sending {len(resend)} "
                  "requests directly.", file=sys.stderr, flush=True)
            with ThreadPoolExecutor(workers) as pool:
                direct = list(pool.map(lambda pair: self._direct(client, pair[1]), resend))
            outcomes.extend((entry, result) for (entry, _), result in zip(resend, direct, strict=True))
            with db:
                db.execute("BEGIN IMMEDIATE")
                current = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if current["state"] != "submitted" or current["remote_id"] != remote_id:
                    raise RuntimeError("The batch changed while it was completed directly.")
                self._record(db, job_id, outcomes)
        failed = sum(bool(reason) for _, (_, reason, _) in outcomes)
        cost = sum(result[2] or 0 for _, result in outcomes) / NANODOLLARS
        print(f"Recorded {len(outcomes)} outcomes ({failed} failures), {cost:.6f} USD.",
              file=sys.stderr, flush=True)

    def _direct(self, client: Any, item: StoredSettings, attempts: int = 5) -> providers.Result:
        rates = [rate * DIRECT_PRICE_MULTIPLIER for rate in item.rates]
        for attempt in range(attempts):
            try:
                return providers.read_result("ChatGPT", providers.send_direct(client, item.line), rates)
            except providers.DirectRequestError as error:
                reason = f"direct request failed ({error})"
                time.sleep(min(self.poll_seconds, 2 ** attempt))
        # A lost reply is rare and costs a fraction of a cent; the request can be generated again.
        return "", reason, 0

    @staticmethod
    def _unresolved(db: sqlite3.Connection, job_id: str) -> tuple[sqlite3.Row, list[sqlite3.Row]]:
        job = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if job is None or job["state"] not in ("submitting", "submitted"):
            raise ValueError("The local batch has no unread submission to reconcile.")
        entries = db.execute("SELECT * FROM attempts WHERE job = ?", (job_id,)).fetchall()
        return job, entries

    def _client(self, source: AISource) -> Any:
        if source not in self.clients and self.use_default_clients:
            self.clients[source] = providers.default_client(source)
        return self.clients[source]

    def _finish(self, db: sqlite3.Connection, job_id: str) -> dict[str, Outcome]:
        job = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if job["state"] == "submitting":
            raise SubmissionUncertain(job_id)
        if job["state"] != "finished":
            self._collect(db, job)
        return {
            row["request_id"]: _outcome(row["outcome"], retryable=bool(row["retryable"]))
            for row in db.execute("SELECT request_id, outcome, retryable FROM attempts WHERE job = ?", (job_id,))
        }

    def _collect(self, db: sqlite3.Connection, job: sqlite3.Row) -> None:
        job_id = job["id"]
        source = cast(AISource, job["source"])
        client = self._client(source)
        entries = db.execute("SELECT * FROM attempts WHERE job = ?", (job_id,)).fetchall()
        settings = [StoredSettings.load(entry["settings"]) for entry in entries]
        remote_id = job["remote_id"]
        if job["state"] == "reserved":
            remote_id = self._submit(db, job_id, source, client, entries, settings)
            if remote_id is None:
                self._finish(db, job_id)
                return

        expected = {item.line["custom_id"] for item in settings}
        try:
            batch = self._poll(source, client, remote_id, expected)
            if not batch.rows.keys() <= expected:
                raise ValueError("Batch results contain unexpected request IDs.")
            outcomes = []
            for entry, item in zip(entries, settings, strict=True):
                row = batch.rows.get(item.line["custom_id"])
                if row is None:
                    cost = 0 if batch.missing_uncharged else None
                    result = "", MISSING_RESULT, cost
                else:
                    result = providers.read_result(source, row, item.rates)
                outcomes.append((entry, result))
        except Exception:
            raise RuntimeError(f"Could not read results for batch {job_id}. Rerun to resume.") from None
        with db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if current["state"] == "finished":
                return
            if current["remote_id"] != remote_id:
                raise RuntimeError("Provider batch attachment changed. Rerun to resume.")
            self._record(db, job_id, outcomes, date=batch.date)

    def _poll(self, source: AISource, client: Any, remote_id: str, expected: set[str]) -> providers.BatchResults:
        # Clients never retry, so a lost create cannot pay twice. Reading results is safe to retry.
        failures = 0
        while True:
            try:
                batch = providers.results(source, client, remote_id, expected)
                failures = 0
            except Exception as error:
                failures += 1
                if failures >= self.poll_attempts:
                    raise
                print(f"Reading batch {remote_id} failed ({type(error).__name__}); retrying.", file=sys.stderr)
                batch = None
            if batch is not None:
                return batch
            time.sleep(self.poll_seconds)

    def _submit(
        self, db: sqlite3.Connection, job_id: str, source: AISource, client: Any,
        entries: Sequence[sqlite3.Row], settings: Sequence[StoredSettings],
    ) -> str | None:
        with db:
            claimed = db.execute("""
                UPDATE jobs SET state = 'submitting' WHERE id = ? AND state = 'reserved'
            """, (job_id,)).rowcount
            if not claimed:
                return None
            db.execute("INSERT INTO submission_starts VALUES (?, ?)", (job_id, int(time.time())))
        # The durable marker survives a crash. Hold the write lock across create so
        # recovery cannot release the reservation while that create is in flight.
        with db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT state FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if current["state"] != "submitting":
                return None
            try:
                remote_id = providers.submit(source, client, [item.line for item in settings], job_id)
            except providers.SubmissionRejected as exc:
                self._record(db, job_id, [(entry, ("", str(exc), 0)) for entry in entries])
                return None
            except Exception:
                raise SubmissionUncertain(job_id) from None
            db.execute("UPDATE jobs SET remote_id = ?, state = 'submitted' WHERE id = ?",
                       (remote_id, job_id))
        print(f"{source} batch submitted ({len(entries)} requests).", file=sys.stderr, flush=True)
        return remote_id

    @staticmethod
    def _record(
        db: sqlite3.Connection, job_id: str, outcomes: Sequence[tuple[sqlite3.Row, providers.Result]],
        *, date: str | None = None, refresh: bool = False,
    ) -> None:
        date = date or datetime.now(timezone.utc).isoformat()
        with db:
            for entry, (text, reason, cost) in outcomes:
                amount = None if cost is None else cost / NANODOLLARS
                outcome = GenerationFailure(reason, date, amount) if reason else GeneratedText(text, date, amount)
                record = asdict(outcome)
                record.pop("retryable", None)  # The attempts.retryable column is authoritative.
                if reason and text:
                    record["raw_text"] = text
                db.execute("""
                    UPDATE attempts SET charge = ?, outcome = ?, retryable = ?
                    WHERE job = ? AND request_id = ? AND (
                        outcome IS NULL OR (
                            ? AND retryable = 1 AND charge > 0
                            AND json_extract(outcome, '$.reason') = ?
                        )
                    )
                """, (entry["charge"] if cost is None else cost, json.dumps(record),
                      bool(reason and (cost == 0 or reason == MISSING_RESULT)), job_id, entry["request_id"],
                      refresh, MISSING_RESULT))
            if not refresh:
                db.execute("UPDATE jobs SET state = 'finished' WHERE id = ?", (job_id,))


def _custom_ids(entries: Sequence[sqlite3.Row]) -> set[str]:
    return {StoredSettings.load(entry["settings"]).line["custom_id"] for entry in entries}


def _started_at(db: sqlite3.Connection, job_id: str) -> int | None:
    row = db.execute("SELECT started_at FROM submission_starts WHERE job = ?", (job_id,)).fetchone()
    return row["started_at"] if row else None


def _outcome(stored: str, *, retryable: bool) -> Outcome:
    fields = json.loads(stored)
    fields.pop("raw_text", None)
    fields.pop("retryable", None)
    return GeneratedText(**fields) if "text" in fields else GenerationFailure(**fields, retryable=retryable)


def _batch_chunks(entries: Sequence[Prepared]) -> Iterator[list[Prepared]]:
    chunk: list[Prepared] = []
    size = 0
    for entry in entries:
        # The ASCII serialization also bounds the UTF-8 JSONL sent to OpenAI.
        line_size = len(json.dumps(entry.line)) + 2
        if len(chunk) == 50_000 or size + line_size > 190_000_000:
            yield chunk
            chunk, size = [], 0
        chunk.append(entry)
        size += line_size
    if chunk:
        yield chunk


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Initialize or reconcile the generation spend ledger.")
    parser.add_argument("--ledger", type=Path, help="Shared ledger path (or set GENERATION_LEDGER_PATH).")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--init-ledger", action="store_true")
    action.add_argument("--abandon-submission", metavar="LOCAL_JOB_ID")
    action.add_argument("--resume-submission", nargs=2, metavar=("LOCAL_JOB_ID", "PROVIDER_BATCH_ID"))
    action.add_argument("--complete-directly", metavar="LOCAL_JOB_ID",
                        help="Cancel a slow OpenAI batch and send its unfinished requests directly.")
    args = parser.parse_args()
    try:
        generator = BatchGenerator(ledger_path=args.ledger, init_ledger=args.init_ledger)
        if args.abandon_submission:
            generator.abandon_submission(args.abandon_submission)
        elif args.resume_submission:
            generator.resume_submission(*args.resume_submission)
        elif args.complete_directly:
            generator.complete_directly(args.complete_directly)
    except (InvalidLedger, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    except Exception:
        parser.exit(1, "Ledger operation failed. Retry after checking provider access and ledger availability.\n")


if __name__ == "__main__":
    main()
