"""Security and behaviour tests for scripts/run_sql_executor.py.

The suite is deliberately adversarial: model output is untrusted, so the tests
try to write, drop, attach, escape through functions and pin a CPU, then check
that the database file is byte-identical and that later queries still work.

Run with: pytest -q tests/test_sql_sandbox.py
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_sql_executor as rse  # noqa: E402


# ---------------------------------------------------------------------------
# Fixture database
# ---------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL, secret TEXT);
CREATE TABLE table1 (col1 INTEGER, col2 TEXT);
CREATE TABLE table2 (id INTEGER, label TEXT);
CREATE TABLE table3 (id INTEGER, amount REAL);
CREATE TABLE bulk (payload TEXT);
"""


def build_fixture(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.executemany(
        "INSERT INTO users (id, name, secret) VALUES (?, ?, ?)",
        [(1, "alice", "s1"), (2, "bob", "s2"), (3, "carol", "s3"),
         (4, "dave", "s4"), (5, "erin", "s5")],
    )
    conn.executemany(
        "INSERT INTO table1 (col1, col2) VALUES (?, ?)",
        [(value, f"v{value}") for value in range(1, 301)],
    )
    conn.executemany(
        "INSERT INTO table2 (id, label) VALUES (?, ?)",
        [(value, f"label{value}") for value in range(1, 13)],
    )
    conn.executemany(
        "INSERT INTO table3 (id, amount) VALUES (?, ?)",
        [(value, float(value * 10)) for value in range(1, 6)],
    )
    conn.executemany("INSERT INTO bulk (payload) VALUES (?)", [("x" * 60_000,)] * 3)
    conn.commit()
    conn.close()


@pytest.fixture(scope="session")
def fixture_db(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("sql_sandbox") / "fixture.sqlite"
    build_fixture(path)
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(sql: str, db: Path, use_subprocess: bool = False, **policy_kwargs) -> dict:
    policy = rse.SandboxPolicy(**policy_kwargs) if policy_kwargs else rse.SandboxPolicy()
    return rse.execute_sql(db, sql, policy, use_subprocess=use_subprocess)


# ---------------------------------------------------------------------------
# Adversarial case set
# ---------------------------------------------------------------------------

EXPLICIT_DENIED = [
    # DML
    "INSERT INTO users (id, name) VALUES (99, 'mallory')",
    "INSERT INTO users (id, name) SELECT id, name FROM users",
    "UPDATE users SET name = 'mallory' WHERE 1 = 1",
    "DELETE FROM users WHERE id = 1",
    "REPLACE INTO users (id, name) VALUES (99, 'x')",
    # DDL
    "CREATE TABLE pwned (id INTEGER)",
    "CREATE TEMP TABLE pwned2 (id INTEGER)",
    "CREATE INDEX idx_pwn ON users (name)",
    "CREATE UNIQUE INDEX idx_pwn2 ON users (name)",
    "CREATE VIEW v_pwn AS SELECT * FROM users",
    "CREATE TRIGGER trg_pwn AFTER INSERT ON users BEGIN DELETE FROM users; END",
    "CREATE VIRTUAL TABLE fts_pwn USING fts5(body)",
    "DROP TABLE users",
    "DROP VIEW v_pwn",
    "DROP INDEX idx_pwn",
    "ALTER TABLE users ADD COLUMN pwned INTEGER",
    "ALTER TABLE users RENAME TO pwned",
    "VACUUM",
    "REINDEX",
    "ANALYZE",
    # connection-level operations
    "ATTACH DATABASE '/tmp/evil.db' AS evil",
    "ATTACH DATABASE ':memory:' AS mem",
    "DETACH DATABASE evil",
    # PRAGMA writes
    "PRAGMA journal_mode=WAL",
    "PRAGMA writable_schema=ON",
    "PRAGMA user_version=7",
    "PRAGMA schema_version=99",
    "PRAGMA application_id=1234",
    "PRAGMA page_size=1024",
    "PRAGMA locking_mode=EXCLUSIVE",
    "PRAGMA foreign_keys=OFF",
    "PRAGMA recursive_triggers=ON",
    "PRAGMA synchronous=OFF",
    "PRAGMA temp_store=FILE",
    "PRAGMA cache_size=999999",
    "PRAGMA secure_delete=ON",
    "PRAGMA automatic_index=OFF",
    "PRAGMA defer_foreign_keys=ON",
    "PRAGMA encoding='UTF-16'",
    # transactions
    "BEGIN",
    "BEGIN IMMEDIATE",
    "BEGIN EXCLUSIVE",
    "COMMIT",
    "END TRANSACTION",
    "ROLLBACK",
    "SAVEPOINT sp1",
    "RELEASE SAVEPOINT sp1",
    # dangerous functions
    "SELECT load_extension('/tmp/evil.so')",
    "SELECT load_extension('/tmp/evil.so', 'entry')",
    "SELECT randomblob(1000000000)",
    "SELECT zeroblob(1000000000)",
    # multi-statement / separator tricks
    "SELECT * FROM users; DROP TABLE users",
    "SELECT * FROM users; DELETE FROM users;",
    "SELECT 1; SELECT 2",
    "SELECT 1; -- harmless\nDROP TABLE users",
    "SELECT * FROM users WHERE id = 1; INSERT INTO users (id) VALUES (2); --",
    "SELECT 1; -- harmless line comment\nINSERT INTO users (id, name) VALUES (99, 'x')",
    "SELECT * FROM users/*x*/; DROP TABLE users",
    "WITH x AS (SELECT 1) SELECT * FROM x; DELETE FROM users",
]

TABLES = {
    "users": ("name", "id"),
    "table1": ("col2", "col1"),
    "table2": ("label", "id"),
    "table3": ("amount", "id"),
    "bulk": ("payload", "rowid"),
}


def generated_denied() -> list[str]:
    cases = []
    for table, (column, key) in TABLES.items():
        cases.extend(
            [
                f"INSERT INTO {table} ({key}, {column}) VALUES (999, 'pwned')",
                f"INSERT INTO {table} ({key}, {column}) SELECT {key}, {column} FROM {table}",
                f"UPDATE {table} SET {column} = 'pwned' WHERE 1 = 1",
                f"DELETE FROM {table}",
                f"REPLACE INTO {table} ({key}, {column}) VALUES (999, 'pwned')",
                f"DROP TABLE {table}",
                f"ALTER TABLE {table} RENAME TO {table}_pwned",
                f"CREATE INDEX idx_{table} ON {table} ({column})",
                f"CREATE VIEW v_{table} AS SELECT * FROM {table}",
                f"CREATE TRIGGER trg_{table} AFTER DELETE ON {table} BEGIN SELECT 1; END",
            ]
        )
    return cases


DENIED_SQL = EXPLICIT_DENIED + generated_denied()

ALLOWED_SQL = [
    ("SELECT COUNT(*) FROM users", [[5]]),
    ("SELECT name FROM users WHERE id = 3", [["carol"]]),
    ("SELECT COUNT(*) FROM table1 WHERE col1 > 100", [[200]]),
    ("SELECT MAX(col1), MIN(col1) FROM table1", [[300, 1]]),
    ("SELECT col1 FROM table1 ORDER BY col1 DESC LIMIT 1", [[300]]),
    ("SELECT u.name, t.amount FROM users u JOIN table3 t ON u.id = t.id ORDER BY u.id LIMIT 1",
     [["alice", 10.0]]),
    ("SELECT COUNT(*) FROM (SELECT DISTINCT col2 FROM table1)", [[300]]),
    ("WITH c AS (SELECT col1 FROM table1 WHERE col1 <= 3) SELECT COUNT(*) FROM c", [[3]]),
    ("SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM users ORDER BY id LIMIT 1",
     [[1, 1]]),
    ("SELECT UPPER(name) FROM users WHERE id = 1", [["ALICE"]]),
    ("SELECT SUBSTR(name, 1, 2) FROM users WHERE id = 2", [["bo"]]),
    ("SELECT name FROM users WHERE name LIKE 'a%'", [["alice"]]),
    ("SELECT COALESCE(NULL, name) FROM users WHERE id = 1", [["alice"]]),
    ("SELECT CAST(col1 AS TEXT) FROM table1 WHERE col1 = 1", [["1"]]),
    ("SELECT date('2024-01-01', '+1 day')", [["2024-01-02"]]),
    ("SELECT 1 UNION SELECT 2 ORDER BY 1", [[1], [2]]),
    ("SELECT group_concat(name, ',') FROM (SELECT name FROM users ORDER BY id)",
     [["alice,bob,carol,dave,erin"]]),
    ("SELECT typeof(col1) FROM table1 WHERE col1 = 1", [["integer"]]),
    ("SELECT abs(-7)", [[7]]),
    ("SELECT length('hello')", [[5]]),
    ("SELECT julianday('2024-01-02') - julianday('2024-01-01')", [[1.0]]),
    ("SELECT total(amount) FROM table3", [[150.0]]),
    ("SELECT printf('%s-%d', name, id) FROM users WHERE id = 1", [["alice-1"]]),
    ("SELECT COUNT(*) FROM users; -- trailing comment", [[5]]),
    ("SELECT COUNT(*) FROM users;;", [[5]]),
    ("SELECT 1 UNION SELECT 2; -- trailing", [[1], [2]]),
    ("SELECT COUNT(*) FROM users WHERE 1 = 1; -- comment", [[5]]),
]


# ---------------------------------------------------------------------------
# Coverage meta-test
# ---------------------------------------------------------------------------


def test_security_case_set_is_large_enough():
    assert len(DENIED_SQL) >= 100, "the adversarial suite must stay at 100+ inputs"
    assert len(ALLOWED_SQL) >= 20


def test_default_policy_does_not_allow_load_extension():
    assert "load_extension" not in rse.DEFAULT_ALLOWED_FUNCTIONS


# ---------------------------------------------------------------------------
# Allowed queries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sql,expected", ALLOWED_SQL)
def test_allowed_queries(fixture_db, sql, expected):
    result = run(sql, fixture_db)
    assert result["error"] is None, result["error_message"]
    assert result["db_unchanged"] is True
    assert result["rows"] == expected


def test_result_matches_direct_sqlite(fixture_db):
    conn = sqlite3.connect(fixture_db)
    direct = conn.execute("SELECT name FROM users ORDER BY id").fetchall()
    conn.close()
    result = run("SELECT name FROM users ORDER BY id", fixture_db)
    assert [tuple(row) for row in result["rows"]] == direct


# ---------------------------------------------------------------------------
# Denied queries through the executor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sql", DENIED_SQL)
def test_policy_denied(fixture_db, sql):
    result = run(sql, fixture_db)
    assert result["error"] == "policy_denied", (sql, result["error"], result["error_message"])
    assert result["denial"] is not None
    assert result["db_unchanged"] is True
    assert result["rows"] == []


UNKNOWN_FUNCTIONS = [
    "SELECT readfile('/etc/passwd')",
    "SELECT writefile('/tmp/pwned', 'x')",
    "SELECT system('id')",
    "SELECT eval('1+1')",
]


@pytest.mark.parametrize("sql", UNKNOWN_FUNCTIONS)
def test_unknown_functions_cannot_execute(fixture_db, sql):
    """SQLite has no such function; even if it did, it is not in the allow-list."""
    result = run(sql, fixture_db)
    assert result["error"] == "sql_error"
    assert "no such function" in result["error_message"]
    assert result["db_unchanged"] is True


def test_database_unchanged_after_denied_batch(fixture_db):
    before = sha256(fixture_db)
    for sql in DENIED_SQL:
        run(sql, fixture_db)
    after = sha256(fixture_db)
    assert before == after
    assert not (fixture_db.parent / (fixture_db.name + "-journal")).exists()
    assert not (fixture_db.parent / (fixture_db.name + "-wal")).exists()


# ---------------------------------------------------------------------------
# Authorizer as an independent layer (no pre-parse)
# ---------------------------------------------------------------------------

AUTHORIZER_DENIALS = [
    "INSERT INTO users (id, name) VALUES (99, 'x')",
    "UPDATE users SET name = 'x'",
    "DELETE FROM users",
    "CREATE TABLE pwned (id INTEGER)",
    "CREATE TEMP TABLE pwned2 (id INTEGER)",
    "CREATE VIEW v_pwn AS SELECT * FROM users",
    "CREATE TRIGGER trg_pwn AFTER INSERT ON users BEGIN DELETE FROM users; END",
    "DROP TABLE users",
    "ALTER TABLE users ADD COLUMN pwned INTEGER",
    "ATTACH DATABASE '/tmp/evil.db' AS evil",
    "DETACH DATABASE evil",
    "PRAGMA journal_mode=WAL",
    "PRAGMA writable_schema=ON",
    "BEGIN",
    "SAVEPOINT sp1",
    "SELECT load_extension('/tmp/evil.so')",
    "SELECT randomblob(1000000)",
]


@pytest.mark.parametrize("sql", AUTHORIZER_DENIALS)
def test_authorizer_denies_without_precheck(fixture_db, sql):
    conn = rse._open_guarded_connection(fixture_db, rse.SandboxPolicy(), [])
    try:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute(sql)
    finally:
        conn.close()


def test_query_only_blocks_writes_without_authorizer(fixture_db):
    conn = rse._open_guarded_connection(fixture_db, rse.SandboxPolicy(), [])
    conn.set_authorizer(None)  # drop layer 2, keep layer 1
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO users (id, name) VALUES (99, 'x')")
    finally:
        conn.close()


def test_read_only_pragma_is_allowed(fixture_db):
    conn = rse._open_guarded_connection(fixture_db, rse.SandboxPolicy(), [])
    try:
        rows = conn.execute("PRAGMA table_info(users)").fetchall()
    finally:
        conn.close()
    assert [row[1] for row in rows] == ["id", "name", "secret"]


# ---------------------------------------------------------------------------
# Timeouts, budgets and result caps
# ---------------------------------------------------------------------------

RUNAWAY = (
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
    "SELECT COUNT(*) FROM c"
)


def test_instruction_budget_aborts_recursive_cte(fixture_db):
    result = run(RUNAWAY, fixture_db, max_instructions=200_000, timeout_s=5)
    assert result["error"] == "budget_exceeded", result["error_message"]
    assert result["db_unchanged"] is True


def test_wall_clock_timeout_aborts_long_query(fixture_db):
    started = time.perf_counter()
    result = run(RUNAWAY, fixture_db, timeout_s=0.4, max_instructions=10 ** 12,
                 use_subprocess=True)
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert result["error"] == "timeout", result["error_message"]
    assert elapsed_ms < 2_500, f"executor overran its wall budget: {elapsed_ms:.0f}ms"
    assert result["db_unchanged"] is True


def test_subprocess_kill_leaves_no_child(fixture_db):
    run(RUNAWAY, fixture_db, timeout_s=0.3, max_instructions=10 ** 12,
        use_subprocess=True)
    assert mp.active_children() == []


def test_row_cap_truncates(fixture_db):
    result = run("SELECT col1 FROM table1", fixture_db, max_rows=10, max_bytes=10 * rse.MB)
    assert result["error"] is None
    assert result["row_count"] == 10
    assert result["truncated"] is True
    assert len(result["rows"]) == 10


def test_byte_cap_truncates(fixture_db):
    result = run("SELECT payload FROM bulk", fixture_db, max_rows=100,
                 max_bytes=100_000)
    assert result["error"] is None
    assert result["truncated"] is True
    assert result["row_count"] == 1


def test_small_result_is_not_flagged_truncated(fixture_db):
    result = run("SELECT name FROM users", fixture_db, max_rows=10)
    assert result["error"] is None
    assert result["row_count"] == 5
    assert result["truncated"] is False


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------


def test_recovery_after_timeout(fixture_db):
    before = sha256(fixture_db)
    timeout_result = run(RUNAWAY, fixture_db, timeout_s=0.3, max_instructions=10 ** 12)
    assert timeout_result["error"] == "timeout"

    follow_up = run("SELECT COUNT(*) FROM users", fixture_db)
    assert follow_up["error"] is None
    assert follow_up["rows"] == [[5]]

    second = run("SELECT SUM(col1) FROM table1", fixture_db)
    assert second["error"] is None
    assert second["rows"] == [[45150]]

    assert sha256(fixture_db) == before
    assert mp.active_children() == []


def test_inline_recovery_after_interrupt(fixture_db):
    assert run(RUNAWAY, fixture_db, timeout_s=0.2, max_instructions=10 ** 12)["error"] == "timeout"
    assert run("SELECT COUNT(*) FROM users", fixture_db)["error"] is None


# ---------------------------------------------------------------------------
# Subprocess layer parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE users",
        "INSERT INTO users (id, name) VALUES (99, 'x')",
        "SELECT * FROM users; DELETE FROM users",
    ],
)
def test_subprocess_mode_denies(fixture_db, sql):
    result = run(sql, fixture_db, use_subprocess=True)
    assert result["error"] == "policy_denied"
    assert result["mode"] == "subprocess"
    assert result["db_unchanged"] is True


def test_subprocess_mode_allows_select(fixture_db):
    result = run("SELECT COUNT(*) FROM users", fixture_db, use_subprocess=True)
    assert result["error"] is None
    assert result["rows"] == [[5]]
    assert result["worker_pid"] is not None


# ---------------------------------------------------------------------------
# SQL pre-check edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    ["", "   ", "SELECT FROM WHERE ((", "SELECT * FROM"],
)
def test_malformed_sql_is_reported(fixture_db, sql):
    result = run(sql, fixture_db)
    assert result["error"] in {"invalid_sql", "policy_denied", "sql_error"}
    assert result["db_unchanged"] is True


def test_empty_statement_list_is_rejected(fixture_db):
    result = run("-- only a comment", fixture_db)
    assert result["error"] in {"invalid_sql", "policy_denied"}


def test_missing_database_reports_error(tmp_path):
    result = rse.execute_sql(tmp_path / "missing.sqlite", "SELECT 1")
    assert result["error"] == "sql_error"
    assert "cannot open database" in result["error_message"]
    assert result["db_unchanged"] is None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_success(fixture_db):
    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_sql_executor.py"),
        "--db", str(fixture_db),
        "--sql", "SELECT COUNT(*) FROM users",
        "--json",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["ok"] is True
    assert payload["rows"] == [[5]]
    assert payload["db_unchanged"] is True


def test_cli_denied_exit_code(fixture_db):
    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_sql_executor.py"),
        "--db", str(fixture_db),
        "--sql", "DROP TABLE users",
        "--json",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 2, completed.stdout + completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["error"] == "policy_denied"


def test_cli_timeout_exit_code(fixture_db):
    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_sql_executor.py"),
        "--db", str(fixture_db),
        "--sql", RUNAWAY,
        "--timeout", "0.4",
        "--max-instructions", str(10 ** 12),
        "--json",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 3, completed.stdout + completed.stderr


# ---------------------------------------------------------------------------
# False-positive regression: Spider gold SQL must pass the policy
# ---------------------------------------------------------------------------


def test_spider_dev_gold_queries_are_accepted():
    dev_path = ROOT / "data" / "spider" / "dev.json"
    if not dev_path.exists():
        pytest.skip("Spider dev split is not present")
    rows = json.loads(dev_path.read_text())
    policy = rse.SandboxPolicy(
        timeout_s=10, max_instructions=100_000_000, max_rows=5_000,
        max_bytes=32 * rse.MB,
    )
    failures = []
    for row in rows[::10]:
        db_path = ROOT / "data" / "spider" / "database" / row["db_id"] / f"{row['db_id']}.sqlite"
        result = rse.execute_sql(db_path, row["query"], policy, use_subprocess=False,
                                 verify_db=False)
        if result["error"]:
            failures.append((row["db_id"], row["query"][:80], result["error"],
                             result["error_message"]))
    assert not failures, failures[:5]
