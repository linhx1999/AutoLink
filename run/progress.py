"""Transactional storage for BIRD checkpoints and stage working files."""
from contextlib import closing, contextmanager
from pathlib import Path
import shutil
import sqlite3


def connect(output):
    return sqlite3.connect(output / "progress.sqlite", timeout=60)


def initialize(output):
    with closing(connect(output)) as db, db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS checkpoints (
                stage TEXT, unit TEXT, artifacts TEXT NOT NULL, PRIMARY KEY(stage, unit));
            CREATE TABLE IF NOT EXISTS sql_files (
                iid TEXT, candidate TEXT, stage TEXT, path TEXT PRIMARY KEY, content BLOB NOT NULL);
            CREATE INDEX IF NOT EXISTS by_candidate ON sql_files(iid, candidate, stage);
            CREATE TABLE IF NOT EXISTS groups_state (
                name TEXT PRIMARY KEY, state TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS artifacts (
                name TEXT, path TEXT, content BLOB, PRIMARY KEY(name, path));
        """)


IDLE_GROUPS = ("metrics", "telemetry", "stages", "logs", "errors", "data")


# Native stages exchange filesystem paths. Only materialize the groups a stage reads or writes.
GROUPS = {
    "prepare": ("data/resources",),
    "documents": ("data/resources", "documents"),
    "embeddings": ("documents", "embeddings"),
    "retrieve": ("data/resources", "documents", "embeddings", "retrieved", "logs/cache", "logs/status"),
    "add_ids": ("embeddings", "data/resources", "logs/cache", "logs/status"),
    "initial_schema": ("documents", "data/resources", "logs/schema_prompts"),
    "explore": ("data/resources", "documents", "embeddings", "logs/cache", "logs/status",
                "logs/schema_prompts", "logs/backup", "logs/candidates", "logs/model_output",
                "logs/tool_calls", "logs/input", "logs/error"),
    "merge": ("data/resources", "logs/candidates"),
    "final_schema": ("documents", "data/resources", "logs/final_schema_prompts"),
    "generate": ("data/resources", "logs/final_schema_prompts"),
    "execute": (),
    "revise": ("data/resources", "logs/final_schema_prompts"),
    "select": ("data/resources", "logs/final_schema_prompts", "logs/sql_selection"),
    "export": ("logs/sql_selection",),
}


def unpack(output, names):
    with closing(connect(output)) as db:
        for name in names:
            row = db.execute("SELECT state FROM groups_state WHERE name=?", (name,)).fetchone()
            if row == ("packed",):
                root = output / name
                if root.exists():
                    shutil.rmtree(root)
                for path, content in db.execute(
                    "SELECT path, content FROM artifacts WHERE name=? ORDER BY path", (name,)
                ):
                    target = root / path
                    if content is None:
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(content)
            with db:
                db.execute("INSERT OR REPLACE INTO groups_state VALUES (?, 'active')", (name,))


def pack(output, names):
    with closing(connect(output)) as db:
        for name in names:
            root = output / name
            if not root.exists():
                continue
            with db:
                db.execute("DELETE FROM artifacts WHERE name=?", (name,))
                for path in (root, *root.rglob("*")):
                    db.execute("INSERT INTO artifacts VALUES (?, ?, ?)",
                               (name, str(path.relative_to(root)), None if path.is_dir() else path.read_bytes()))
                db.execute("INSERT OR REPLACE INTO groups_state VALUES (?, 'packed')", (name,))
            shutil.rmtree(root)


@contextmanager
def working_files(output, stage, enabled):
    if not enabled:
        yield
        return
    names = GROUPS[stage]
    unpack(output, names)
    try:
        yield
    finally:
        pack(output, names)


@contextmanager
def candidate_files(output, stage, key, products):
    """Expose just one candidate (all its candidates for voting) to the native SQL code."""
    iid, _, cid = key.partition("/")
    sql = "SELECT path, content FROM sql_files WHERE iid=?"
    args = [iid]
    if stage != "select":
        sql += " AND candidate=?"
        args.append(cid)
    loose = set(products)
    with closing(connect(output)) as db:
        for relative, content in db.execute(sql, args):
            path = output / relative
            # Raw prompts, reasoning and revision messages are only needed by their owning unit.
            if path not in products and path.suffix not in (".sql", ".csv", ".txt"):
                continue
            if path not in products and ("reasoning_" in relative or "sql_generation_" in relative):
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            loose.add(path)
        try:
            yield
        finally:
            with db:
                for path in products:
                    relative = str(path.relative_to(output))
                    if path.is_file():
                        db.execute("INSERT OR REPLACE INTO sql_files VALUES (?, ?, ?, ?, ?)",
                                   (iid, cid, stage, relative, path.read_bytes()))
                    else:
                        db.execute("DELETE FROM sql_files WHERE path=?", (relative,))
            for path in loose:
                path.unlink(missing_ok=True)


def failed_candidates(output):
    with closing(connect(output)) as db:
        return {(int(cid), iid) for iid, cid in db.execute(
            "SELECT iid, candidate FROM sql_files WHERE stage='execute' AND path LIKE '%.txt'")}


def selected_sql(output, iid):
    with closing(connect(output)) as db:
        row = db.execute("SELECT content FROM sql_files WHERE iid=? AND stage='select' AND path LIKE '%.sql'",
                         (iid,)).fetchone()
    return row[0].decode().strip() if row else ""


def analysis_files(output, iid):
    with closing(connect(output)) as db:
        for path, content in db.execute(
            "SELECT path, content FROM sql_files WHERE iid=? AND (path LIKE '%.sql' OR path LIKE '%.csv' "
            "OR (stage IN ('execute','revise','select') AND path LIKE '%.txt')) ORDER BY path", (iid,)
        ):
            yield Path(path), content.decode()
