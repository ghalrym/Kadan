import platform
import socket
import sqlite3
from datetime import datetime
from uuid import UUID

from .models import utc_now

LEGACY_HOST_MACHINE_ID = UUID("7433ef7b-d691-5f7e-882c-9e81190dbc4a")

WORK_TABLES = {
    "work_projects": """
        id TEXT PRIMARY KEY,
        machine_id TEXT NOT NULL REFERENCES work_machines(id) ON DELETE CASCADE,
        root_path TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        data TEXT NOT NULL,
        UNIQUE(machine_id, root_path)
    """,
    "work_threads": """
        id TEXT PRIMARY KEY,
        machine_id TEXT NOT NULL REFERENCES work_machines(id) ON DELETE CASCADE,
        project_id TEXT NOT NULL REFERENCES work_projects(id),
        parent_thread_id TEXT,
        client_request_id TEXT UNIQUE,
        bucket TEXT NOT NULL,
        run_status TEXT NOT NULL,
        snoozed_until TEXT,
        updated_at TEXT NOT NULL,
        data TEXT NOT NULL
    """,
    "work_runs": """
        id TEXT PRIMARY KEY,
        machine_id TEXT NOT NULL REFERENCES work_machines(id) ON DELETE CASCADE,
        thread_id TEXT NOT NULL REFERENCES work_threads(id) ON DELETE CASCADE,
        client_request_id TEXT UNIQUE,
        ordinal INTEGER NOT NULL,
        status TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        data TEXT NOT NULL
    """,
}

WORK_INDEXES = (
    "work_threads_bucket ON work_threads(bucket, updated_at)",
    "work_threads_snooze ON work_threads(bucket, snoozed_until)",
    "work_threads_project ON work_threads(project_id, updated_at)",
    "work_threads_machine ON work_threads(machine_id)",
    "work_threads_parent ON work_threads(parent_thread_id, updated_at)",
    "work_runs_thread ON work_runs(thread_id, ordinal)",
    "work_runs_status ON work_runs(status, updated_at)",
    "work_runs_machine ON work_runs(machine_id, status)",
)

OWNER_SESSIONS = """
    id TEXT PRIMARY KEY,
    token_hash TEXT NOT NULL UNIQUE,
    label TEXT NOT NULL,
    client_ip TEXT,
    created_at TEXT NOT NULL,
    last_used_at TEXT NOT NULL,
    expires_at TEXT,
    revoked_at TEXT,
    kind TEXT NOT NULL DEFAULT 'browser' CHECK(kind IN ('browser', 'work_device', 'mobile_device')),
    machine_id TEXT REFERENCES work_machines(id) ON DELETE SET NULL,
    CHECK(kind NOT IN ('browser', 'mobile_device') OR expires_at IS NOT NULL)
"""


def ensure_legacy_host_machine(db: sqlite3.Connection, now: datetime) -> UUID:
    hostname = socket.gethostname() or "Host computer"
    operating_system = {"Windows": "windows", "Darwin": "macos"}.get(
        platform.system(), "linux"
    )
    db.execute(
        """INSERT INTO work_machines
            (id, display_name, role, os, hostname, status, last_seen_at, created_at, updated_at)
        VALUES (?, ?, 'host', ?, ?, 'offline', ?, ?, ?)
        ON CONFLICT(id) DO NOTHING""",
        (
            str(LEGACY_HOST_MACHINE_ID),
            hostname,
            operating_system,
            hostname,
            now.isoformat(),
            now.isoformat(),
            now.isoformat(),
        ),
    )
    return LEGACY_HOST_MACHINE_ID


def _replace_table(
    db: sqlite3.Connection,
    table: str,
    schema: str,
    columns: str,
    select: str,
    params: tuple[str, ...] | dict[str, str] = (),
) -> None:
    db.execute(f"CREATE TABLE {table}_next ({schema})")
    db.execute(
        f"INSERT INTO {table}_next ({columns}) SELECT {select} FROM {table}", params
    )
    db.execute(f"DROP TABLE {table}")
    db.execute(f"ALTER TABLE {table}_next RENAME TO {table}")


def upgrade_work_storage(db: sqlite3.Connection) -> None:
    """Called in the initialization transaction with foreign keys disabled for the rebuild."""
    db.execute("""
        CREATE TABLE IF NOT EXISTS work_machines (
            id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('host', 'remote')),
            os TEXT NOT NULL CHECK(os IN ('linux', 'windows', 'macos')),
            hostname TEXT NOT NULL,
            app_version TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL CHECK(status IN ('online', 'offline')),
            harnesses TEXT NOT NULL DEFAULT '[]',
            last_seen_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            version INTEGER NOT NULL DEFAULT 1
        )
    """)
    legacy_path_unique = db.execute("""
        SELECT 1 FROM pragma_index_list('work_projects') AS idx
        WHERE idx."unique" AND (
            SELECT group_concat(name) FROM pragma_index_info(idx.name)
        ) = 'root_path'
    """).fetchone()
    rebuilt = False
    for table, schema in WORK_TABLES.items():
        columns = {row[1]: row for row in db.execute(f"PRAGMA table_info({table})")}
        if not columns:
            db.execute(f"CREATE TABLE {table} ({schema})")
            continue
        machine_column = columns.get("machine_id")
        if (
            machine_column
            and machine_column[3]
            and not (table == "work_projects" and legacy_path_unique)
        ):
            continue

        params: tuple[str, ...] | dict[str, str] = ()
        if table == "work_projects":
            machine = "machine_id" if machine_column else ":host"
            if (
                not machine_column
                or db.execute(
                    "SELECT 1 FROM work_projects WHERE machine_id IS NULL LIMIT 1"
                ).fetchone()
            ):
                params = {"host": str(ensure_legacy_host_machine(db, utc_now()))}
                if machine_column:
                    machine = "COALESCE(machine_id, :host)"
        elif table == "work_threads":
            machine = "(SELECT machine_id FROM work_projects WHERE id = work_threads.project_id)"
        else:
            machine = (
                "(SELECT machine_id FROM work_threads WHERE id = work_runs.thread_id)"
            )
        fields = ", ".join(col for col in columns if col not in {"machine_id", "data"})
        _replace_table(
            db,
            table,
            schema,
            f"{fields}, machine_id, data",
            f"{fields}, {machine}, json_set(data, '$.machine_id', {machine})",
            params,
        )
        rebuilt = True
    thread_columns = {
        row[1]: row for row in db.execute("PRAGMA table_info(work_threads)")
    }
    if thread_columns and "parent_thread_id" not in thread_columns:
        db.execute("ALTER TABLE work_threads ADD COLUMN parent_thread_id TEXT")
        db.execute(
            """UPDATE work_threads
            SET parent_thread_id = json_extract(data, '$.parent_thread_id')
            WHERE parent_thread_id IS NULL
              AND json_extract(data, '$.parent_thread_id') IS NOT NULL"""
        )
    for index in WORK_INDEXES:
        db.execute(f"CREATE INDEX IF NOT EXISTS {index}")

    sessions = {row[1]: row for row in db.execute("PRAGMA table_info(owner_sessions)")}
    session_sql_row = db.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'owner_sessions'"
    ).fetchone()
    session_sql = str(session_sql_row[0] or "") if session_sql_row else ""
    if not sessions:
        db.execute(f"CREATE TABLE owner_sessions ({OWNER_SESSIONS})")
    elif (
        "kind" not in sessions
        or "machine_id" not in sessions
        or sessions["expires_at"][3]
        or "'mobile_device'" not in session_sql
    ):
        fields = "id, token_hash, label, client_ip, created_at, last_used_at, expires_at, revoked_at"
        kind = "kind" if "kind" in sessions else "'browser'"
        machine_id = "machine_id" if "machine_id" in sessions else "NULL"
        _replace_table(
            db,
            "owner_sessions",
            OWNER_SESSIONS,
            f"{fields}, kind, machine_id",
            f"{fields}, {kind}, {machine_id}",
        )
        rebuilt = True
    db.execute(
        "CREATE INDEX IF NOT EXISTS owner_sessions_active ON owner_sessions(revoked_at, expires_at)"
    )
    db.execute(
        "CREATE INDEX IF NOT EXISTS owner_sessions_machine ON owner_sessions(machine_id, kind)"
    )
    if rebuilt:
        for table in (*WORK_TABLES, "work_activity", "owner_sessions"):
            if db.execute(f"PRAGMA foreign_key_check({table})").fetchone():
                raise sqlite3.IntegrityError(
                    f"{table} has invalid references after upgrade"
                )
