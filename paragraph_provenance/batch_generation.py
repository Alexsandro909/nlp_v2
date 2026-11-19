import hashlib
import json
import os
import sqlite3
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple, cast

from . import batch_providers as providers
from .generation import AISource, GeneratedText, GenerationFailure, GenerationRequest
from .generation_config import GenerationConfig

NANODOLLARS = 1_000_000_000
SPEND_CAP = 20 * NANODOLLARS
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
        clients: Mapping[AISource, Any] | None = None,
        poll_seconds: float = 30,
    ):
        self.config = config or GenerationConfig()
        configured_path = os.environ.get("GENERATION_LEDGER_PATH")
        self.ledger_path = ledger_path or (Path(configured_path) if configured_path else _default_ledger())
        self.clients = {} if clients is None else dict(clients)
        self.use_default_clients = clients is None
        self.poll_seconds = poll_seconds

    def assign(self, request: GenerationRequest, *, held_out: bool = False) -> GenerationRequest:
        return self.config.assign(request, held_out=held_out)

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
        output_bound = min(128_000, max(256, request.target_length * 4 + 64))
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

    def _connect(self) -> sqlite3.Connection:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.ledger_path, timeout=30)
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, source TEXT NOT NULL, remote_id TEXT, state TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS attempts (
                job TEXT NOT NULL, request_id TEXT NOT NULL, settings TEXT NOT NULL,
                charge INTEGER NOT NULL, outcome TEXT, retryable INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (job, request_id)
            );
            CREATE INDEX IF NOT EXISTS attempts_by_request ON attempts (request_id);
            CREATE VIEW IF NOT EXISTS generation_manifest AS
                SELECT attempts.request_id, jobs.source,
                       json_extract(settings, '$[0]') AS request,
                       json_extract(settings, '$[1]') AS provider_payload,
                       jobs.remote_id AS provider_batch_id, jobs.state,
                       outcome, charge / 1000000000.0 AS charged_or_reserved_usd
                FROM attempts JOIN jobs ON jobs.id = attempts.job;
        """)
        return db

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
                    complete[request.request_id] = _outcome(existing["outcome"])
                    continue
            # OpenAI Batch requires a single model per input file.
            model = request.model if request.source == "ChatGPT" else ""
            pending.setdefault((request.source, model), []).append(entry)
        return pending, jobs, complete

    def estimate_cost(self, requests: Sequence[GenerationRequest]) -> float:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN")
            pending, _, _ = self._plan(db, requests)
            return sum(entry.reserve for entries in pending.values() for entry in entries) / NANODOLLARS

    def generate(self, requests: Sequence[GenerationRequest]) -> Mapping[str, Outcome]:
        if not requests:
            return {}
        with closing(self._connect()) as db:
            with db:
                db.execute("BEGIN IMMEDIATE")
                pending, jobs, complete = self._plan(db, requests)
                estimate = sum(entry.reserve for entries in pending.values() for entry in entries)
                total = db.execute("SELECT COALESCE(SUM(charge), 0) FROM attempts").fetchone()[0]
                if estimate:
                    print(f"Generation estimate {estimate / NANODOLLARS:.6f} USD "
                          f"({total / NANODOLLARS:.6f} already spent or reserved).", flush=True)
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
        return {request.request_id: complete[request.request_id] for request in requests}

    def resume_submission(self, job_id: str, provider_batch_id: str) -> None:
        """Attach a provider batch ID after matching a lost create response."""
        if not provider_batch_id.strip():
            raise ValueError("A provider batch ID is required.")
        with closing(self._connect()) as db, db:
            changed = db.execute("""
                UPDATE jobs SET remote_id = ?, state = 'submitted'
                WHERE id = ? AND state = 'submitting'
            """, (provider_batch_id, job_id)).rowcount
            if not changed:
                raise ValueError("The local batch is not awaiting reconciliation.")

    def _finish(self, db: sqlite3.Connection, job_id: str) -> dict[str, Outcome]:
        job = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if job["state"] == "submitting":
            raise SubmissionUncertain(job_id)
        if job["state"] != "finished":
            self._collect(db, job)
        return {
            row["request_id"]: _outcome(row["outcome"])
            for row in db.execute("SELECT request_id, outcome FROM attempts WHERE job = ?", (job_id,))
        }

    def _collect(self, db: sqlite3.Connection, job: sqlite3.Row) -> None:
        job_id = job["id"]
        source = cast(AISource, job["source"])
        if source not in self.clients and self.use_default_clients:
            self.clients[source] = providers.default_client(source)
        client = self.clients[source]
        entries = db.execute("SELECT * FROM attempts WHERE job = ?", (job_id,)).fetchall()
        settings = [StoredSettings.load(entry["settings"]) for entry in entries]
        remote_id = job["remote_id"]
        if job["state"] == "reserved":
            with db:
                claimed = db.execute("""
                    UPDATE jobs SET state = 'submitting' WHERE id = ? AND state = 'reserved'
                """, (job_id,)).rowcount
            if not claimed:
                self._finish(db, job_id)
                return
            try:
                remote_id = providers.submit(source, client, [item.line for item in settings], job_id)
            except providers.SubmissionRejected as exc:
                self._record(db, job_id, [(entry, ("", str(exc), 0)) for entry in entries])
                return
            except Exception:
                raise SubmissionUncertain(job_id) from None
            with db:
                db.execute("UPDATE jobs SET remote_id = ?, state = 'submitted' WHERE id = ?",
                           (remote_id, job_id))
            print(f"{source} batch submitted ({len(entries)} requests).", flush=True)

        try:
            batch = providers.results(source, client, remote_id)
            while batch is None:
                time.sleep(self.poll_seconds)
                batch = providers.results(source, client, remote_id)
            outcomes = []
            for entry, item in zip(entries, settings, strict=True):
                row = batch.rows.get(item.line["custom_id"])
                if row is None:
                    cost = 0 if batch.validation_failed else None
                    result = "", "provider returned no result", cost
                else:
                    result = providers.read_result(source, row, item.rates)
                outcomes.append((entry, result))
        except Exception:
            raise RuntimeError(f"Could not read results for batch {job_id}. Rerun to resume.") from None
        self._record(db, job_id, outcomes, date=batch.date)

    @staticmethod
    def _record(
        db: sqlite3.Connection, job_id: str, outcomes: Sequence[tuple[sqlite3.Row, providers.Result]],
        *, date: str | None = None,
    ) -> None:
        date = date or datetime.now(timezone.utc).isoformat()
        with db:
            for entry, (text, reason, cost) in outcomes:
                amount = None if cost is None else cost / NANODOLLARS
                outcome = GenerationFailure(reason, date, amount) if reason else GeneratedText(text, date, amount)
                record = asdict(outcome)
                if reason and text:
                    record["raw_text"] = text
                db.execute("""
                    UPDATE attempts SET charge = ?, outcome = ?, retryable = ?
                    WHERE job = ? AND request_id = ? AND outcome IS NULL
                """, (entry["charge"] if cost is None else cost, json.dumps(record),
                      bool(reason and cost == 0), job_id, entry["request_id"]))
            db.execute("UPDATE jobs SET state = 'finished' WHERE id = ?", (job_id,))


def _outcome(stored: str) -> Outcome:
    fields = json.loads(stored)
    fields.pop("raw_text", None)
    return GeneratedText(**fields) if "text" in fields else GenerationFailure(**fields)


def _default_ledger() -> Path:
    root = Path(__file__).resolve().parents[1]
    git_marker = root / ".git"
    if git_marker.is_file():
        git_dir = root / git_marker.read_text(encoding="utf-8").strip().removeprefix("gitdir: ")
        common_marker = git_dir / "commondir"
        if common_marker.is_file():
            common_dir = (git_dir / common_marker.read_text(encoding="utf-8").strip()).resolve()
            if common_dir.name == ".git":
                root = common_dir.parent
    return root / "artifacts" / "generation.sqlite3"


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
