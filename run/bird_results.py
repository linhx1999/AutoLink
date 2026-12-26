"""Publish the BIRD analysis layout after validating the official submission."""
import csv
import json
import re
from pathlib import Path
import shutil

import data_layer as data
import progress
from stage_progress import advance, stage_bar


def lines(path, *, journal=False):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if journal and not line.endswith("\n"):
                break
            yield json.loads(line)


def table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            for key, value in row.items():
                if value == "":
                    row[key] = None
                elif key not in {"instance_id", "db_id", "run_id", "record_id", "session_id",
                                 "stage_attempt_id", "unit_attempt_id", "model", "unit"}:
                    try:
                        row[key] = json.loads(value)
                    except ValueError:
                        pass
            yield row


def write_lines(path, records):
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def trace(output):
    attempts = {r["record_id"]: r for r in table(output / "metrics/calls.csv")}
    for name in ("calls", "embedding_calls"):
        journal = output / "telemetry" / (name + ".jsonl")
        if journal.exists():
            for event in lines(journal, journal=True):
                attempts[event["record_id"]].update(event)
    pending = {}

    def join(event):
        stats = attempts.pop(event["record_id"])
        stats.pop("record_path", None)
        return {**stats, **event}

    journal = output / "calls.jsonl"
    if journal.exists():
        for event in lines(journal, journal=True):
            key = event["record_id"]
            if event["status"] == "started":
                pending[key] = event
            else:
                yield join({**pending.pop(key, {}), **event})
    for event in pending.values():
        yield join(event)
    for key, stats in attempts.items():
        if stats["backend"] == "llm":
            # Old runs wrote one complete JSON file per call.
            path = next((output / "calls").glob(f"*-{key}.json"), None)
            if path is None:
                raise ValueError(f"Missing original LLM call {key}")
            stats.update(data.read_json(path))
        stats.pop("record_path", None)
        yield stats


def question_rows(output):
    questions = data.read_json(output / "data/questions.json")
    evidence = {q.get("external_knowledge"): iid for iid, q in questions.items()}
    rows = {p["instance_id"]: {**p, "question": questions[p["instance_id"]]["question"],
                                "candidate_sql": [], "errors": [], "execution": [], "unit_attempts": []}
            for p in data.read_json(output / "predictions.json")}
    for row in table(output / "metrics/questions.csv"):
        rows[row["instance_id"]]["metrics"] = row
    for row in table(output / "metrics/units.csv"):
        rows[row["instance_id"]]["unit_attempts"].append(row)
    for p in sorted((output / "logs").glob("*.json")):
        for iid, value in data.read_json(p).items():
            rows[iid].setdefault("schema", {})[p.stem] = value
    selection = output / "logs/sql_selection/selected.jsonl"
    if selection.exists():
        for r in lines(selection):
            rows[r["instance_id"]]["selection"] = r

    def attach(kind, path, content, iid=None):
        if not iid and kind == "evidence":
            iid = evidence[path.name]
        if not iid:
            iid = next(Path(part).stem for part in reversed(path.parts) if Path(part).stem in rows)
        if kind in ("retrieved", "evidence"):
            rows[iid][kind] = content
        else:
            item = {"path": str(path), "content": content}
            match = re.search(r"/(sql_gen|sql_revise)/[^/]+_(\d+)/", str(path))
            if match:
                item.update(stage="generate" if match[1] == "sql_gen" else "revise",
                            candidate_index=int(match[2]))
            elif "sql_selection" in path.parts:
                item.update(stage="select", candidate_index=rows[iid].get("selection", {}).get("candidate"))
            rows[iid][kind].append(item)

    logs = output / "logs"
    errors = set((output / "errors").rglob("*.json"))
    errors.update(p for p in logs.rglob("*") if p.is_file() and "error" in str(p.relative_to(logs)).lower())
    sources = {"retrieved": (output / "retrieved").glob("*.json"),
               "evidence": (output / "data/resources/documents").glob("*.txt"),
               "candidate_sql": logs.rglob("*.sql"), "errors": errors}
    for kind, files in sources.items():
        legacy = output / (kind + ".jsonl")
        if legacy.exists():
            for r in lines(legacy):
                attach(kind, Path(r["path"]), r["content"], r.get("instance_id"))
        else:
            for p in sorted(files):
                attach(kind, p.relative_to(output), data.read_json(p) if p.suffix == ".json" else p.read_text())
    for p in sorted(logs.rglob("*.csv")):
        attach("execution", p.relative_to(output), p.read_text())
    stored = (output / "progress.sqlite").exists()
    for iid in list(rows):
        if stored:
            for path, content in progress.analysis_files(output, iid):
                kind = {".sql": "candidate_sql", ".csv": "execution", ".txt": "errors"}[path.suffix]
                attach(kind, path, content, iid)
        yield rows.pop(iid)



def publish(output):
    export = data.verify_export(output, "bird")
    metrics = output / "metrics"
    summary = data.read_json(metrics / "summary.json")
    calls = summary["llm"]["attempts"] + summary["embedding"]["attempts"]
    with stage_bar("publish", len(export["instance_ids"]) + calls, "条") as bar:
        write_lines(output / "output.jsonl", advance(bar, question_rows(output)))
        write_lines(output / "api_trace.jsonl", advance(bar, trace(output)))
    ids = [r["instance_id"] for r in lines(output / "output.jsonl")]
    if ids != export["instance_ids"]:
        raise ValueError("Question coverage/order changed during publication")
    expected = {r["record_id"] for r in table(metrics / "calls.csv")}
    actual = [r["record_id"] for r in lines(output / "api_trace.jsonl")]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Call IDs changed during publication")
    data.write_json(output / "run_config.json", data.read_json(output / "manifest.json"))
    if not (output / "run.log").exists():
        (output / "run.log").write_text("Migrated completed experiment. Original stage console logs unavailable.\n")
    summary["output_dir"] = str(output.resolve())
    summary["session_records"] = list(table(metrics / "sessions.csv"))
    summary["export"] = {**export, "files": {name: data.file_hash(output / name)
                         for name in ("predict_dev.json", "output.jsonl", "api_trace.jsonl", "run_config.json")}}
    summary["layout_version"] = 2
    data.write_json(output / "summary.json", summary)
    finish_cleanup(output)


def finish_cleanup(output):
    # Publish summary last. A retry verifies all public artifacts before removing working files.
    data.verify_export(output, "bird")
    for name in ("manifest.json", "export_manifest.json", "identity.json", "predictions.json", "calls.jsonl",
                 "retrieved.jsonl", "errors.jsonl", "candidate_sql.jsonl", "evidence.jsonl", "analysis_ready.json",
                 "progress.sqlite", "experiment.lock"):
        (output / name).unlink(missing_ok=True)
    for name in ("metrics", "data", "logs", "stages", "telemetry", "checkpoints", "calls", "embedding_calls",
                 "retrieved", "embeddings", "documents", "errors"):
        path = output / name
        if path.is_dir():
            shutil.rmtree(path)
