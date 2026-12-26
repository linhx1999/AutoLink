"""Check AutoLink's BIRD-only precision change against the original prompts."""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "run"))
import config
import prompt_builder as builder


class PrecisionTest(unittest.TestCase):
    def test_dataset_switch_changes_only_the_precision_paragraph(self):
        for guidelines in (
            config.SQLITE_DIALECT_OPTIMIZATION,
            config.SQLITE_DIALECT_OPTIMIZATION_SQL_GEN,
        ):
            before, rest = guidelines.split("- Decimal Precision:\n")
            _, after = rest.split("\n\n", 1)
            precision = builder.BIRD_PRECISION.read_text(encoding="utf-8").strip()
            for split in ("MINIDEV", "dev"):
                with patch.object(
                    builder.data_layer, "runtime", return_value={"dataset": "bird", "split": split}
                ):
                    result = builder.sql_guidelines(guidelines)
                    self.assertEqual(result, before + precision + "\n\n" + after)
                    self.assertNotIn("ROUND(value, 4)", result)
                    self.assertIn("original numerical precision", result)
                    with self.assertRaises(ValueError):
                        builder.sql_guidelines(guidelines * 2)
                    with self.assertRaises(ValueError):
                        builder.sql_guidelines("no precision paragraph")
            for runtime in ({"dataset": "spider2-lite-sqlite"}, {}):
                with patch.object(builder.data_layer, "runtime", return_value=runtime):
                    self.assertEqual(builder.sql_guidelines(guidelines), guidelines)
        self.assertEqual(builder.prompt_hashes("spider2-lite-sqlite"), {})


class LocalAPI(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, data):
        payload = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        self.reply({"data": [{"id": "Qwen3-8B"}]})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/embeddings":
            rows = [
                {"object": "embedding", "index": i, "embedding": [1.0, 0.2, 0.3]}
                for i in range(len(request["input"]))
            ]
            self.reply(
                {
                    "object": "list",
                    "model": "bge-m3",
                    "data": rows,
                    "usage": {"prompt_tokens": 5, "total_tokens": 5},
                }
            )
            return
        prompt = request["messages"][0]["content"]
        self.server.prompts.append(prompt)
        if request["messages"][0]["role"] == "system":
            content = "@stop()"
        elif "missing_table" in prompt:
            content = "```sql\nSELECT COUNT(*) FROM students\n```"
        else:
            content = "```sql\nSELECT COUNT(*) FROM missing_table\n```"
        message = {"role": "assistant", "content": content, "reasoning_content": ""}
        self.reply(
            {
                "id": "chat-test",
                "model": "Qwen3-8B",
                "object": "chat.completion",
                "created": 10000,
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50},
            }
        )


class BirdSmokeTest(unittest.TestCase):
    def test_exploration_generation_revision_and_resume(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        output = root / "results"
        shutil.copytree(ROOT / "run", root / "run", ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("run_experiment.py", "exp_bird.sh"):
            shutil.copy(ROOT / name, root)
        dataset = root / "minidev"
        db = dataset / "dev_databases/school/school.sqlite"
        db.parent.mkdir(parents=True)
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("CREATE TABLE students (id INTEGER, name TEXT, city TEXT)")
        (dataset / "mini_dev_sqlite.json").write_text(
            json.dumps([{"question_id": 7, "db_id": "school", "question": "How many students?"}])
        )
        server = ThreadingHTTPServer(("127.0.0.1", 0), LocalAPI)
        server.prompts = []
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/v1"
        env = {
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.defpath,
            "OPENAI_BASE_URL": url,
            "EMBEDDING_BASE_URL": url,
            "MODEL_TIMEOUT": "10",
            "DATA_ROOT": str(root),
            "OUTPUT_DIR": str(output),
            "TOP_N": "1",
            "WORKERS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "NUM_CANDIDATES": "1",
        }

        def run():
            return subprocess.run(
                ["bash", root / "exp_bird.sh"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )

        for attempt in range(2):
            result = run()
            if result.returncode:
                log = output / "run.log"
                self.fail(result.stderr[-1500:] + (log.read_text()[-1800:] if log.exists() else ""))
            self.assertEqual(len(server.prompts), 3)
            if attempt == 0:
                expected = {
                    "validate": 1, "hash_inputs": 2, "prepare": 1, "documents": 1,
                    "embeddings": 3, "retrieve": 1, "add_ids": 2, "initial_schema": 1,
                    "explore": 1, "merge": 2, "final_schema": 1, "generate": 1,
                    "execute": 1, "revise": 1, "select": 1, "export": 1, "publish": 6,
                }
                for stage, total in expected.items():
                    with self.subTest(stage=stage):
                        self.assertRegex(result.stderr, rf"(?m)^{stage}: +100%.*\b{total}/{total}\b")
                self.assertIn("完成=1", result.stderr)
                self.assertNotIn("100%|", result.stdout)
                self.assertNotIn("100%|", (output / "run.log").read_text())
            else:
                self.assertIn("Completed experiment", result.stdout)
                self.assertNotIn("explore:", result.stderr)
        for prompt in server.prompts:
            self.assertIn("Preserve the original numerical precision", prompt)
            self.assertNotIn("ROUND(value, 4)", prompt)
        self.assertIn("use `LIMIT 5`", server.prompts[0])
        self.assertIn("return both of them", server.prompts[1])
        self.assertIn("missing_table", server.prompts[2])
        self.assertIn("SELECT COUNT(*) FROM students", (output / "predict_dev.json").read_text())
        config = json.loads((output / "run_config.json").read_text())
        self.assertEqual(config["prompt_hashes"], builder.prompt_hashes("bird"))
        self.assertEqual(config["settings"]["SQL_READERS"], "4")
        question = json.loads((output / "output.jsonl").read_text())
        self.assertEqual(question["metrics"]["sql_read_count"], 2)
        reads = {u["stage"]: u["sql_reads"] for u in question["unit_attempts"] if u["sql_reads"]}
        self.assertEqual(set(reads), {"execute", "revise"})
        for attempts in reads.values():
            self.assertEqual(len(attempts), 1)
            self.assertEqual(attempts[0]["ordinal"], 1)
            self.assertGreaterEqual(attempts[0]["queue_seconds"], 0)
            self.assertGreater(attempts[0]["elapsed_seconds"], 0)
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(sum(r["sql_read_count"] for r in summary["stage_metrics"]), 2)
        with (root / "run/prompts/bird_precision.md").open("a") as handle:
            handle.write("\nNew precision instruction.\n")
        changed = run()
        self.assertNotEqual(changed.returncode, 0)
        self.assertIn("Configuration changed", changed.stderr)
        self.assertEqual(len(server.prompts), 3)
