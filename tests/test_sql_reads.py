"""Exercise AutoLink's SQLite entry points without a model or production data."""

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "run"))
import data_layer
import sql_execution
import sql_revise
import telemetry

# The native exploration module creates an OpenAI client on import.
with patch.dict(os.environ, {"OPENAI_API_KEY": "offline"}, clear=True):
    import complete_schema


class SQLiteReadsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        databases = {}
        for name in ("a", "b"):
            path = self.root / "minidev" / "dev_databases" / name / f"{name}.sqlite"
            path.parent.mkdir(parents=True)
            databases[name] = str(path)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE source (name TEXT)")
                db.execute("INSERT INTO source VALUES (?)", (name,))
        questions = self.root / "questions.json"
        questions.write_text(
            json.dumps({f"bird_{i}": {"dialect": "sqlite"} for i in range(8)})
        )
        runtime = self.root / "runtime.json"
        runtime.write_text(
            json.dumps({"databases": databases, "questions": str(questions)})
        )
        self.enterContext(
            patch.dict(os.environ, {"AUTOLINK_DATASET_CONFIG": str(runtime)})
        )

    def assert_peak(self, read, names, expected):
        # Hold each reader inside SQLite, so simultaneous task submission alone cannot pass.
        connect = sqlite3.connect
        start = threading.Barrier(8, timeout=5)
        changed = threading.Condition()
        release = threading.Event()
        active = peak = 0

        def probe(value):
            nonlocal active, peak
            with changed:
                active += 1
                peak = max(peak, active)
                changed.notify_all()
            release.wait(5)
            with changed:
                active -= 1
            return value

        def open_database(*args, **kwargs):
            db = connect(*args, **kwargs)
            db.create_function("probe", 1, probe)
            return db

        def submit(index):
            start.wait()
            return read(f"bird_{index}", "SELECT probe(name) FROM source", names[index])

        with patch("sqlite3.connect", open_database), ThreadPoolExecutor(8) as pool:
            futures = [pool.submit(submit, i) for i in range(8)]
            try:
                with changed:
                    changed.wait_for(lambda: peak >= expected, timeout=2)
                    if expected < 8:
                        changed.wait_for(lambda: peak > expected, timeout=0.1)
            finally:
                release.set()
            self.assertEqual([f.result() for f in futures], list(names))
        self.assertEqual(peak, expected)

    def test_exploration_and_revision_share_a_four_reader_limit_across_databases(self):
        for module in (complete_schema, sql_revise):
            for names in ("aaaaaaaa", "abababab"):
                with self.subTest(module=module.__name__, databases=names):

                    def read(iid, sql, db, module=module):
                        status, result = module.thread_safe_sql_execution(iid, sql, db)
                        self.assertEqual(status, "success")
                        return result.iloc[0, 0]

                    self.assert_peak(read, names, 4)

    def test_one_reader_serializes_revision_and_records_wait_separately(self):
        data_layer.configure_sql_readers(1)
        self.addCleanup(data_layer.configure_sql_readers, 4)

        def read(iid, sql, db):
            with telemetry.unit_scope(self.root, "revise", iid + "/0"):
                status, result = sql_revise.thread_safe_sql_execution(iid, sql, db)
            self.assertEqual(status, "success")
            return result.iloc[0, 0]

        self.assert_peak(read, "abababab", 1)
        (stage,) = telemetry.summarize(self.root)["stage_metrics"]
        self.assertEqual(stage["sql_read_count"], 8)
        self.assertGreater(stage["sql_queue_seconds_sum"], 0)
        self.assertGreater(stage["sql_elapsed_seconds_sum"], 0)

    def test_candidate_batch_uses_all_workers_even_with_one_exploration_reader(self):
        data_layer.configure_sql_readers(1)
        self.addCleanup(data_layer.configure_sql_readers, 4)
        results = self.root / "sql_gen/experiment_execution_result_0"
        results.mkdir(parents=True)
        (self.root / "sql_gen/experiment_execution_error_0").mkdir()

        def read(iid, sql, db):
            with telemetry.unit_scope(self.root, "execute", iid + "/0"):
                sql_execution.execute(sql, iid, db, 0, self.root, "experiment")
            return (results / f"{iid}.csv").read_text().splitlines()[1]

        self.assert_peak(read, "abababab", 8)
        (stage,) = telemetry.summarize(self.root)["stage_metrics"]
        self.assertEqual(stage["sql_read_count"], 8)
        self.assertEqual(stage["sql_queue_seconds_sum"], 0)
        self.assertGreater(stage["sql_elapsed_seconds_sum"], 0)

    def test_read_only_errors_empty_results_and_repeated_queries_keep_their_semantics(
        self,
    ):
        data_layer.configure_sql_readers(1)
        self.addCleanup(data_layer.configure_sql_readers, 4)
        for stage, module in (("explore", complete_schema), ("revise", sql_revise)):
            with (
                self.subTest(stage=stage),
                telemetry.unit_scope(self.root, stage, "bird_0") as unit,
            ):

                def read(sql, module=module):
                    return module.thread_safe_sql_execution("bird_0", sql, "a")

                self.assertEqual(read("DELETE FROM source")[0], "error")
                self.assertEqual(read("SELECT * FROM missing")[0], "error")
                self.assertEqual(
                    read("SELECT * FROM source WHERE 0"),
                    ("empty", "No data found for the specified query."),
                )
                for _ in range(2):
                    status, result = read("SELECT name FROM source")
                    self.assertEqual(status, "success")
                    self.assertEqual(result.iloc[0, 0], "a")
                reads = unit.data["sql_reads"]
                self.assertEqual([r["ordinal"] for r in reads], [1, 2, 3, 4, 5])
                self.assertEqual(reads[3]["sql_sha256"], reads[4]["sql_sha256"])

    def test_exploration_still_ignores_the_execution_and_revision_deadline(self):
        # A finite query that takes more than one SQLite progress-handler interval.
        sql = (
            "WITH RECURSIVE seq(n) AS (VALUES(1) UNION ALL "
            "SELECT n + 1 FROM seq WHERE n < 5000) SELECT SUM(n) FROM seq"
        )
        with patch.dict(os.environ, {"SQL_TIMEOUT": "0"}):
            status, result = complete_schema.thread_safe_sql_execution(
                "bird_0", sql, "a"
            )
            self.assertEqual(status, "success")
            self.assertEqual(result.iloc[0, 0], 12502500)
            status, message = sql_revise.thread_safe_sql_execution("bird_0", sql, "a")
            self.assertEqual(status, "error")
            self.assertIn("interrupted", message)
            errors = self.root / "sql_gen/experiment_execution_error_0"
            errors.mkdir(parents=True)
            sql_execution.execute(sql, "bird_0", "a", 0, self.root, "experiment")
            self.assertIn("interrupted", (errors / "bird_0.txt").read_text())

    def test_bird_validates_and_pins_readers_separately_from_workers(self):
        (self.root / "minidev/mini_dev_sqlite.json").write_text(
            json.dumps([{"question_id": 0, "question": "Which name?", "db_id": "a"}])
        )
        output = self.root / "experiment"
        env = {
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.defpath,
            "DATA_ROOT": str(self.root),
            "OUTPUT_DIR": str(output),
            "EMBEDDING_BASE_URL": "http://localhost:1/v1",
            "SQL_READERS": "0",
        }

        def run(*args):
            return subprocess.run(
                ["bash", ROOT / "exp_bird.sh", "--prepare-only", *args],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )

        invalid = run()
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("--sql-readers", invalid.stderr)
        self.assertFalse(output.exists())
        env["SQL_READERS"] = "2"
        prepared = run()
        self.assertEqual(prepared.returncode, 0, prepared.stderr)
        settings = json.loads((output / "manifest.json").read_text())["settings"]
        self.assertEqual((settings["WORKERS"], settings["SQL_READERS"]), ("8", "2"))
        changed = run("--sql-readers", "1")
        self.assertNotEqual(changed.returncode, 0)
        self.assertIn("Configuration changed", changed.stderr)

    def test_metadata_is_isolated_across_experiments_and_refreshed_after_replacement(
        self,
    ):
        iid = "bird_0"
        self.assertEqual(data_layer.dialect(iid), "sqlite")
        data_layer.load_questions()[iid]["dialect"] = "changed in caller"
        self.assertEqual(data_layer.dialect(iid), "sqlite")
        other = self.root / "other"
        other.mkdir()
        questions = other / "questions.json"
        data_layer.write_json(questions, {iid: {"dialect": "bigquery"}})
        runtime = other / "runtime.json"
        data_layer.write_json(runtime, {"questions": str(questions)})
        with patch.dict(os.environ, {"AUTOLINK_DATASET_CONFIG": str(runtime)}):
            self.assertEqual(data_layer.dialect(iid), "bigquery")
            data_layer.write_json(questions, {iid: {"dialect": "snowflake"}})
            self.assertEqual(data_layer.dialect(iid), "snowflake")
        self.assertEqual(data_layer.dialect(iid), "sqlite")
        data_layer.write_json(self.root / "runtime.json", {"questions": str(questions)})
        self.assertEqual(data_layer.dialect(iid), "snowflake")
