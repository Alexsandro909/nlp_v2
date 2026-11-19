import sqlite3
from collections.abc import Generator
from contextlib import closing, contextmanager
from pathlib import Path

NANODOLLARS = 1_000_000_000
SPEND_CAP = 20 * NANODOLLARS
SCHEMA_VERSION = 1

SCHEMA = (
    """CREATE TABLE jobs (
        id TEXT PRIMARY KEY, source TEXT NOT NULL, remote_id TEXT, state TEXT NOT NULL
    )""",
    """CREATE TABLE attempts (
        job TEXT NOT NULL, request_id TEXT NOT NULL, settings TEXT NOT NULL,
        charge INTEGER NOT NULL, outcome TEXT, retryable INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (job, request_id)
    )""",
    "CREATE INDEX attempts_by_request ON attempts (request_id)",
    """CREATE VIEW generation_manifest AS
        SELECT attempts.request_id, jobs.source,
               json_extract(settings, '$[0]') AS request,
               json_extract(settings, '$[1]') AS provider_payload,
               jobs.remote_id AS provider_batch_id, jobs.state,
               outcome, charge / 1000000000.0 AS charged_or_reserved_usd
        FROM attempts JOIN jobs ON jobs.id = attempts.job""",
)

LEGACY_COLUMNS = {
    "jobs": ("id", "source", "remote_id", "state"),
    "attempts": ("job", "request_id", "settings", "charge", "outcome", "retryable"),
}


class InvalidLedger(RuntimeError):
    pass


@contextmanager
def connect(path: Path, *, initialize: bool = False) -> Generator[sqlite3.Connection]:
    if initialize:
        path.parent.mkdir(parents=True, exist_ok=True)
    uri = path.resolve().as_uri() + ("?mode=rwc" if initialize else "?mode=rw")
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=30)) as db:
            db.row_factory = sqlite3.Row
            try:
                with db:
                    db.execute("BEGIN IMMEDIATE" if initialize else "BEGIN")
                    if initialize:
                        _initialize(db)
                    _validate(db)
            except sqlite3.DatabaseError as exc:
                raise InvalidLedger("Invalid or uninitialized generation ledger.") from exc
            yield db
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN:
            raise InvalidLedger(f"Cannot open generation ledger at {path}.") from exc
        raise


def _initialize(db: sqlite3.Connection) -> None:
    objects = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'")}
    if "ledger_identity" in objects:
        return
    if not objects:
        for statement in SCHEMA:
            db.execute(statement)
    elif not {"jobs", "attempts", "attempts_by_request"} <= objects <= {
        "jobs", "attempts", "attempts_by_request", "generation_manifest",
    }:
        raise InvalidLedger("File is neither a new ledger nor a recognized pre-sentinel ledger.")
    else:
        _validate_tables(db)
        if "generation_manifest" not in objects:
            db.execute(SCHEMA[-1])
        db.execute("""
            UPDATE attempts SET retryable = 1
            WHERE json_extract(outcome, '$.reason') = 'provider returned no result'
        """)
    db.execute("""CREATE TABLE ledger_identity (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1), schema_version INTEGER NOT NULL,
        cap_nanodollars INTEGER NOT NULL
    )""")
    db.execute("INSERT INTO ledger_identity VALUES (1, ?, ?)", (SCHEMA_VERSION, SPEND_CAP))
    db.execute("CREATE TABLE submission_starts (job TEXT PRIMARY KEY, started_at INTEGER NOT NULL)")


def _validate_tables(db: sqlite3.Connection) -> None:
    for table, expected in LEGACY_COLUMNS.items():
        actual = tuple(row["name"] for row in db.execute(f"PRAGMA table_info({table})"))
        if actual != expected:
            raise InvalidLedger(f"Invalid generation ledger table {table}.")


def _validate(db: sqlite3.Connection) -> None:
    identity = [tuple(row) for row in db.execute("SELECT * FROM ledger_identity")]
    if identity != [(1, SCHEMA_VERSION, SPEND_CAP)]:
        raise InvalidLedger("Generation ledger schema or spend cap does not match.")
    _validate_tables(db)
    db.execute("SELECT job, started_at FROM submission_starts LIMIT 0")
    db.execute("SELECT * FROM generation_manifest LIMIT 0")
