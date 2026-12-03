#!/usr/bin/env python3
"""Execute model-generated SQL against a SQLite database inside a read-only sandbox.

Model output is treated as untrusted input. Five layers are applied:

1. ``file:...?mode=ro`` URI plus ``PRAGMA query_only=ON`` — the file handle is
   opened read-only by the VFS, so a write fails before it reaches the page cache.
2. A SQLite authorizer allow-list — only SELECT / READ / recursive CTE actions,
   reviewed functions and read-only PRAGMAs. Everything else (DML, DDL, temp
   tables, ATTACH/DETACH, transactions, PRAGMA writes, unknown functions) is
   denied. Extension loading is disabled at the connection level.
3. A sqlglot pre-check — exactly one statement, and it must be a query. This
   rejects ``SELECT 1; DROP TABLE users`` before SQLite sees it.
4. A progress handler — aborts on a wall-clock deadline or a VDBE instruction
   budget, so recursive CTEs and cartesian products cannot pin a core. Result
   streams are capped by row count and byte size.
5. An optional child process — CPU, address-space, file-size and fd limits,
   killed when the wall-clock budget expires. Every query opens a fresh
   connection, so an interrupted query cannot poison the next sample.

Layers 1-4 constrain *the statement*; layer 5 constrains *the process running
it*. Without layer 5, a sandbox bug, an unbounded sort or a driver crash takes
the whole evaluation down with it.

Known limits (keep these in mind when reporting results):
- No seccomp, user namespace or network namespace. The child runs with the same
  uid and can still open sockets if it contained code to do so. SQL alone
  cannot initiate network I/O because extension loading is disabled and no
  side-effecting functions are registered.
- ``PRAGMA hard_heap_limit`` only works on some SQLite builds; RLIMIT_AS is the
  authoritative memory cap.
- Truncated results are flagged (``truncated``); an evaluator that needs exact
  row sets must raise ``--max-rows`` / ``--max-bytes`` rather than ignore the flag.
- If sqlglot is unavailable the pre-check is skipped; layers 1, 2 and 4 still
  apply, and sqlite3 itself refuses most multi-statement strings.

Usage:
    python scripts/run_sql_executor.py \
        --db /home/featurize/data/spider/database/cinema/cinema.sqlite \
        --sql 'SELECT COUNT(*) FROM film'

Exit codes: 0 ok, 2 policy/invalid parse, 3 timeout, 4 budget, 5 SQL error,
6 worker crash, 7 database file changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

try:
    import sqlglot
    from sqlglot import exp
except ImportError:  # pragma: no cover - sqlglot is pinned in requirements-local.txt
    sqlglot = None
    exp = None


MB = 1024 * 1024

# Authorizer action codes (SQLite documentation, "authorizer action codes").
# Do not derive these from `dir(sqlite3)`: error codes reuse the same integers.
AUTHORIZER_ACTIONS = {
    1: "CREATE_INDEX",
    2: "CREATE_TABLE",
    3: "CREATE_TEMP_INDEX",
    4: "CREATE_TEMP_TABLE",
    5: "CREATE_TEMP_TRIGGER",
    6: "CREATE_TEMP_VIEW",
    7: "CREATE_TRIGGER",
    8: "CREATE_VIEW",
    9: "DELETE",
    10: "DROP_INDEX",
    11: "DROP_TABLE",
    12: "DROP_TEMP_INDEX",
    13: "DROP_TEMP_TABLE",
    14: "DROP_TEMP_TRIGGER",
    15: "DROP_TEMP_VIEW",
    16: "DROP_TRIGGER",
    17: "DROP_VIEW",
    18: "INSERT",
    19: "PRAGMA",
    20: "READ",
    21: "SELECT",
    22: "TRANSACTION",
    23: "UPDATE",
    24: "ATTACH",
    25: "DETACH",
    26: "ALTER_TABLE",
    27: "REINDEX",
    28: "ANALYZE",
    29: "CREATE_VTABLE",
    30: "DROP_VTABLE",
    31: "FUNCTION",
    32: "SAVEPOINT",
    33: "RECURSIVE",
}

_SELECT = getattr(sqlite3, "SQLITE_SELECT", 21)
_READ = getattr(sqlite3, "SQLITE_READ", 20)
_FUNCTION = getattr(sqlite3, "SQLITE_FUNCTION", 31)
_PRAGMA = getattr(sqlite3, "SQLITE_PRAGMA", 19)
_RECURSIVE = getattr(sqlite3, "SQLITE_RECURSIVE", 33)

READ_ONLY_PRAGMAS = frozenset(
    {
        "table_info",
        "table_xinfo",
        "index_list",
        "index_info",
        "index_xinfo",
        "foreign_key_list",
        "database_list",
        "collation_list",
    }
)

# Reviewed functions. Spider/BIRD gold queries use aggregates and simple scalar
# functions; anything not listed here is denied by the authorizer (SQLITE_DENY,
# not SQLITE_IGNORE, so a blocked call fails loudly instead of returning NULL).
DEFAULT_ALLOWED_FUNCTIONS = frozenset(
    {
        # aggregates
        "avg", "count", "group_concat", "max", "min", "string_agg", "sum", "total",
        # string / general scalar
        "abs", "char", "coalesce", "format", "glob", "hex", "ifnull", "iif",
        "instr", "length", "like", "lower", "ltrim", "nullif", "printf", "quote",
        "replace", "round", "rtrim", "sign", "substr", "substring", "trim",
        "typeof", "unicode", "upper",
        # date / time
        "date", "datetime", "julianday", "strftime", "time", "timediff", "unixepoch",
        # math
        "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "ceil",
        "ceiling", "cos", "cosh", "degrees", "exp", "floor", "ln", "log",
        "log10", "log2", "mod", "pi", "pow", "power", "radians", "sin", "sinh",
        "sqrt", "tan", "tanh", "trunc",
        # window functions
        "cume_dist", "dense_rank", "first_value", "lag", "last_value", "lead",
        "nth_value", "ntile", "percent_rank", "rank", "row_number",
        # json1
        "json", "json_array", "json_array_length", "json_error_position",
        "json_extract", "json_group_array", "json_group_object", "json_insert",
        "json_object", "json_patch", "json_quote", "json_remove", "json_replace",
        "json_set", "json_type", "json_valid",
        # read-only introspection helpers
        "changes", "last_insert_rowid", "sqlite_source_id", "sqlite_version",
        "total_changes", "likelihood", "likely", "unlikely",
    }
)


@dataclass(frozen=True)
class SandboxPolicy:
    """Budgets applied to a single SQL statement."""

    timeout_s: float = 10.0
    max_instructions: int = 100_000_000
    max_rows: int = 1_000
    max_bytes: int = 4 * MB
    memory_mb: int = 512
    progress_step: int = 500
    kill_grace_s: float = 1.0
    allowed_functions: frozenset[str] = DEFAULT_ALLOWED_FUNCTIONS

    def __post_init__(self) -> None:
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if self.max_instructions <= 0 or self.max_rows <= 0 or self.max_bytes <= 0:
            raise ValueError("instruction, row and byte budgets must be positive")
        if self.progress_step <= 0:
            raise ValueError("progress_step must be positive")


def _blank_result(**overrides) -> dict:
    result = {
        "ok": False,
        "error": None,
        "error_message": None,
        "denial": None,
        "columns": [],
        "rows": [],
        "row_count": 0,
        "truncated": False,
        "elapsed_ms": 0.0,
        "instructions": 0,
        "db_before": None,
        "db_after": None,
        "db_unchanged": None,
        "worker_pid": None,
        "max_rss_kb": None,
        "mode": "in-process",
        "guards": {},
    }
    result.update(overrides)
    return result


# ---------------------------------------------------------------------------
# Database fingerprinting
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def db_fingerprint(db_path: str | Path) -> dict[str, str]:
    """Hash the database file and any rollback/WAL sidecars that exist."""
    path = Path(db_path).expanduser()
    fingerprint: dict[str, str] = {}
    if not path.exists():
        return fingerprint
    fingerprint[path.name] = _sha256(path)
    for suffix in ("-journal", "-wal", "-shm"):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.exists():
            fingerprint[sidecar.name] = _sha256(sidecar)
    return fingerprint


# ---------------------------------------------------------------------------
# Connection hardening
# ---------------------------------------------------------------------------


def _make_authorizer(policy: SandboxPolicy, denials: list[tuple]):
    allowed = frozenset(name.lower() for name in policy.allowed_functions)

    def authorizer(action, arg1, arg2, dbname, source):
        if action in (_SELECT, _READ, _RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == _FUNCTION:
            name = (arg2 or "").lower()
            if name and name in allowed and name != "load_extension":
                return sqlite3.SQLITE_OK
            denials.append(("FUNCTION", name, arg1))
            return sqlite3.SQLITE_DENY
        if action == _PRAGMA:
            # Only name-level introspection pragmas. `PRAGMA x=value` writes are
            # rejected because their names never appear in this set.
            if (arg1 or "").lower() in READ_ONLY_PRAGMAS:
                return sqlite3.SQLITE_OK
            denials.append(("PRAGMA", arg1, arg2))
            return sqlite3.SQLITE_DENY
        denials.append((AUTHORIZER_ACTIONS.get(action, f"action_{action}"), arg1, arg2))
        return sqlite3.SQLITE_DENY

    return authorizer


def _set_config(conn: sqlite3.Connection, name: str, value: bool) -> None:
    constant = getattr(sqlite3, name, None)
    if constant is None or not hasattr(conn, "setconfig"):
        return
    try:
        conn.setconfig(constant, value)
    except (sqlite3.NotSupportedError, sqlite3.ProgrammingError):
        pass


def _apply_limits(conn: sqlite3.Connection) -> None:
    # A single cell cannot exceed 2 MiB; this also bounds printf/group_concat.
    for constant, value in (
        ("SQLITE_LIMIT_LENGTH", 2 * MB),
        ("SQLITE_LIMIT_SQL_LENGTH", 100_000),
        ("SQLITE_LIMIT_COLUMN", 200),
        ("SQLITE_LIMIT_EXPR_DEPTH", 100),
    ):
        code = getattr(sqlite3, constant, None)
        if code is None:
            continue
        try:
            conn.setlimit(code, value)
        except (sqlite3.NotSupportedError, sqlite3.ProgrammingError):
            pass


def _open_guarded_connection(
    db_path: str | Path, policy: SandboxPolicy, denials: list[tuple]
) -> sqlite3.Connection:
    path = Path(db_path).expanduser().resolve()
    uri = f"file:{quote(str(path), safe='/')}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0, isolation_level=None)
    try:
        # Connection-scoped settings. Executed before the authorizer is installed
        # because they are our own configuration, not model output.
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA mmap_size=0")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA cache_size=-8000")
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.enable_load_extension(False)
        _set_config(conn, "SQLITE_DBCONFIG_DEFENSIVE", True)
        _set_config(conn, "SQLITE_DBCONFIG_TRUSTED_SCHEMA", False)
        _set_config(conn, "SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION", False)
        _apply_limits(conn)
        conn.set_authorizer(_make_authorizer(policy, denials))
    except BaseException:
        conn.close()
        raise
    return conn


# ---------------------------------------------------------------------------
# Statement pre-check
# ---------------------------------------------------------------------------


def _is_query(statement) -> bool:
    if exp is None:  # pragma: no cover
        return True
    if isinstance(statement, exp.Query):
        return True
    return isinstance(statement, getattr(exp, "Values", ()))


def _precheck(sql: str) -> tuple[str, str] | None:
    """Return (error, message) when the statement must be refused before execution."""
    if not isinstance(sql, str) or not sql.strip():
        return "invalid_sql", "empty SQL"
    if sqlglot is None:  # pragma: no cover
        return None
    try:
        parsed = sqlglot.parse(sql, read="sqlite")
    except Exception as exc:  # sqlglot raises ParseError for malformed input
        return "invalid_sql", f"parse error: {exc}"
    # A trailing semicolon followed by a comment yields an empty Semicolon node;
    # drop empty nodes so a legitimate single query is not counted as two.
    statements = [
        statement
        for statement in parsed
        if statement is not None and not isinstance(statement, exp.Semicolon)
    ]
    if len(statements) != 1:
        return "policy_denied", f"expected exactly one statement, parsed {len(statements)}"
    statement = statements[0]
    if not _is_query(statement):
        return "policy_denied", f"only query statements are allowed, got {statement.key.upper()}"
    return None


def _strip_trailing_semicolons(sql: str) -> str:
    """Drop empty trailing statements; sqlite3 rejects ``SELECT 1;;``."""
    text = sql.strip()
    while text.endswith(";"):
        text = text[:-1].rstrip()
    return text


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def _row_size(row) -> int:
    return len(json.dumps(row, ensure_ascii=False, default=str).encode("utf-8"))


def _execute_inline(db_path: str | Path, sql: str, policy: SandboxPolicy) -> dict:
    started = time.perf_counter()
    result = _blank_result(
        mode="in-process",
        guards={
            "readonly_uri": True,
            "query_only": True,
            "authorizer": True,
            "progress_handler": True,
            "preparse": sqlglot is not None,
            "rlimits": False,
            "subprocess": False,
        },
    )

    refusal = _precheck(sql)
    if refusal is not None:
        error, message = refusal
        result.update(error=error, error_message=message, denial=("PRE-PARSE", message))
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return result

    denials: list[tuple] = []
    try:
        conn = _open_guarded_connection(db_path, policy, denials)
    except sqlite3.Error as exc:
        result.update(error="sql_error", error_message=f"cannot open database: {exc}")
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return result

    state = {"instructions": 0, "abort": None}
    deadline = time.monotonic() + policy.timeout_s

    def handler() -> int:
        state["instructions"] += policy.progress_step
        if state["instructions"] > policy.max_instructions:
            state["abort"] = "budget_exceeded"
            return 1
        if time.monotonic() >= deadline:
            state["abort"] = "timeout"
            return 1
        return 0

    try:
        conn.set_progress_handler(handler, policy.progress_step)
        cursor = conn.execute(_strip_trailing_semicolons(sql))
        result["columns"] = [description[0] for description in (cursor.description or [])]
        rows: list[list] = []
        truncated = False
        size = 0
        while True:
            batch = cursor.fetchmany(64)
            if not batch:
                break
            for row in batch:
                if len(rows) >= policy.max_rows:
                    truncated = True
                    break
                encoded = _row_size(row)
                if size + encoded > policy.max_bytes:
                    truncated = True
                    break
                rows.append(list(row))
                size += encoded
            if truncated:
                break
        if not truncated and len(rows) >= policy.max_rows:
            truncated = cursor.fetchmany(1) != []
        result.update(rows=rows, row_count=len(rows), truncated=truncated)
    except sqlite3.Error as exc:
        message = str(exc)
        if state["abort"] is not None:
            error = state["abort"]
        elif denials or "not authorized" in message.lower():
            error = "policy_denied"
        else:
            error = "sql_error"
        if denials:
            result["denial"] = denials[-1]
        result.update(error=error, error_message=message)
    finally:
        try:
            conn.set_progress_handler(None, 0)
        except sqlite3.Error:
            pass
        conn.close()

    result["instructions"] = state["instructions"]
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return result


def _max_rss_kb() -> int | None:
    try:
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:  # pragma: no cover
        return None


def _apply_resource_limits(policy: SandboxPolicy) -> None:
    """Cap CPU, address space, file size and descriptors for the worker."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import resource
    except ImportError:  # pragma: no cover
        return

    size_limit = policy.memory_mb * MB
    try:
        with open("/proc/self/statm") as handle:
            virtual_pages = int(handle.read().split()[0])
        page_size = os.sysconf("SC_PAGE_SIZE")
        size_limit += virtual_pages * page_size
    except (OSError, ValueError, IndexError):
        pass

    cpu_limit = int(math.ceil(policy.timeout_s)) + 2
    limits = (
        (resource.RLIMIT_AS, size_limit),
        (resource.RLIMIT_CPU, cpu_limit),
        (resource.RLIMIT_FSIZE, 8 * MB),
        (resource.RLIMIT_NOFILE, 64),
        (resource.RLIMIT_CORE, 0),
    )
    for resource_id, value in limits:
        try:
            resource.setrlimit(resource_id, (value, value))
        except (OSError, ValueError):
            pass


def _worker_main(connection, db_path: str, sql: str, policy: SandboxPolicy) -> None:
    payload: dict
    try:
        _apply_resource_limits(policy)
        os.umask(0o077)
        payload = _execute_inline(db_path, sql, policy)
        payload["worker_pid"] = os.getpid()
        payload["max_rss_kb"] = _max_rss_kb()
        payload["guards"] = {
            **payload.get("guards", {}),
            "rlimits": sys.platform.startswith("linux"),
            "subprocess": True,
        }
    except BaseException as exc:  # the worker must never die silently
        payload = _blank_result(
            error="worker_error",
            error_message=f"{type(exc).__name__}: {exc}",
            worker_pid=os.getpid(),
        )
    try:
        connection.send(payload)
    except (BrokenPipeError, EOFError):  # pragma: no cover
        pass
    finally:
        connection.close()


def _cleanup_process(process: mp.Process, grace_s: float) -> int | None:
    exitcode = process.exitcode
    if process.is_alive():
        process.terminate()
        process.join(grace_s)
    if process.is_alive():
        process.kill()
        process.join(grace_s)
    exitcode = process.exitcode if exitcode is None else exitcode
    try:
        process.close()
    except ValueError:  # pragma: no cover
        pass
    return exitcode


def _execute_in_subprocess(db_path: str | Path, sql: str, policy: SandboxPolicy) -> dict:
    started = time.perf_counter()
    try:
        context = mp.get_context("fork")
    except ValueError:  # pragma: no cover - non-POSIX platforms
        context = mp.get_context("spawn")

    parent_conn, child_conn = context.Pipe(duplex=False)
    process = context.Process(
        target=_worker_main,
        args=(child_conn, str(Path(db_path).expanduser().resolve()), sql, policy),
        daemon=True,
    )
    process.start()
    child_conn.close()

    payload = None
    wall_deadline = started + policy.timeout_s + policy.kill_grace_s
    while True:
        remaining = wall_deadline - time.perf_counter()
        if remaining <= 0:
            break
        if parent_conn.poll(min(0.02, remaining)):
            try:
                payload = parent_conn.recv()
            except EOFError:
                payload = None
            break
        if not process.is_alive():
            if parent_conn.poll(0.05):
                try:
                    payload = parent_conn.recv()
                except EOFError:
                    payload = None
            break

    if payload is None:
        elapsed_s = time.perf_counter() - started
        exitcode = process.exitcode
        payload = _blank_result(mode="subprocess")
        if elapsed_s >= policy.timeout_s:
            payload.update(
                error="timeout",
                error_message=f"worker did not return within {policy.timeout_s:g}s",
            )
        else:
            payload.update(
                error="worker_error",
                error_message=f"worker exited early (exitcode={exitcode})",
            )
        payload["guards"] = {"readonly_uri": True, "subprocess": True, "rlimits": True}

    exitcode = _cleanup_process(process, policy.kill_grace_s)
    parent_conn.close()
    payload["mode"] = "subprocess"
    payload["worker_exitcode"] = exitcode
    payload["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return payload


def execute_sql(
    db_path: str | Path,
    sql: str,
    policy: SandboxPolicy | None = None,
    *,
    use_subprocess: bool = True,
    verify_db: bool = True,
) -> dict:
    """Execute one read-only query and return a structured result.

    The result is a plain dict so it can cross a process boundary or be written
    to JSON. On success ``ok`` is True and ``rows`` holds the fetched rows.
    """
    policy = policy or SandboxPolicy()
    before = db_fingerprint(db_path) if verify_db else None

    if use_subprocess:
        result = _execute_in_subprocess(db_path, sql, policy)
    else:
        result = _execute_inline(db_path, sql, policy)

    if verify_db:
        after = db_fingerprint(db_path)
        result["db_before"] = before
        result["db_after"] = after
        if before:
            result["db_unchanged"] = before == after
            if before != after:
                result.update(
                    error="db_modified",
                    error_message="database file changed during execution",
                )
        else:
            # Nothing to compare against: the database file does not exist.
            result["db_unchanged"] = None
    result["ok"] = result["error"] is None
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

EXIT_CODES = {
    "policy_denied": 2,
    "invalid_sql": 2,
    "timeout": 3,
    "budget_exceeded": 4,
    "sql_error": 5,
    "worker_error": 6,
    "db_modified": 7,
}


def _format_cell(value) -> str:
    if value is None:
        return "NULL"
    text = str(value)
    return text if len(text) <= 80 else text[:77] + "..."


def _print_result(result: dict, max_display_rows: int = 20) -> None:
    if result["error"]:
        denial = result.get("denial")
        suffix = f" denial={denial}" if denial else ""
        print(f"{result['error']}: {result['error_message']}{suffix}")
        return
    columns = result["columns"]
    if columns:
        print(" | ".join(columns))
        print("-+-".join("-" * len(column) for column in columns))
    for row in result["rows"][:max_display_rows]:
        print(" | ".join(_format_cell(value) for value in row))
    if len(result["rows"]) > max_display_rows:
        print(f"... {len(result['rows']) - max_display_rows} more rows (use --json)")


def _print_summary(result: dict) -> None:
    print(
        "rows={rows} truncated={truncated} elapsed={elapsed}ms "
        "instructions={instructions} db_unchanged={unchanged} mode={mode}".format(
            rows=result["row_count"],
            truncated=result["truncated"],
            elapsed=result["elapsed_ms"],
            instructions=result["instructions"],
            unchanged=result["db_unchanged"],
            mode=result["mode"],
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute model-generated SQL in a read-only SQLite sandbox.",
        epilog="Exit codes: 0 ok, 2 policy/parse, 3 timeout, 4 budget, 5 SQL error, "
        "6 worker crash, 7 database changed.",
    )
    parser.add_argument("--db", required=True, type=Path, help="path to the SQLite database")
    parser.add_argument("--sql", required=True, help="single read-only SQL query")
    parser.add_argument("--timeout", type=float, default=10.0, help="wall-clock budget (s)")
    parser.add_argument(
        "--max-instructions", type=int, default=100_000_000, help="VDBE instruction budget"
    )
    parser.add_argument("--max-rows", type=int, default=1_000, help="result row cap")
    parser.add_argument("--max-bytes", type=int, default=4 * MB, help="result byte cap")
    parser.add_argument("--memory-mb", type=int, default=512, help="worker address-space budget")
    parser.add_argument("--progress-step", type=int, default=500, help="VDBE ops per check")
    parser.add_argument(
        "--allow-function",
        action="append",
        default=[],
        help="extra function name to allow (repeatable)",
    )
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument(
        "--inline",
        action="store_true",
        help="run in the current process (no rlimits, no kill boundary)",
    )
    parser.add_argument(
        "--no-checksum",
        action="store_true",
        help="skip hashing the database before/after (faster for bulk runs)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    allowed = DEFAULT_ALLOWED_FUNCTIONS | frozenset(
        name.lower() for name in args.allow_function
    )
    policy = SandboxPolicy(
        timeout_s=args.timeout,
        max_instructions=args.max_instructions,
        max_rows=args.max_rows,
        max_bytes=args.max_bytes,
        memory_mb=args.memory_mb,
        progress_step=args.progress_step,
        allowed_functions=allowed,
    )

    result = execute_sql(
        args.db,
        args.sql,
        policy,
        use_subprocess=not args.inline,
        verify_db=not args.no_checksum,
    )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        _print_result(result)
        _print_summary(result)

    return EXIT_CODES.get(result["error"], 1) if result["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
