"""Consolidate per-question artifacts after a successful prediction export."""
import json
import shutil
from pathlib import Path

import data_layer as data
from stage_progress import track


def finalize(output):
    marker = output / "analysis_ready.json"
    logs = output / "logs"
    if not marker.exists():
        manifest = data.read_json(output / "export_manifest.json")
        data.verify_export(output, manifest["dataset"])
        questions = data.read_json(output / "data/questions.json")
        evidence_ids = {q["external_knowledge"]: iid for iid, q in questions.items()
                        if q.get("external_knowledge")}
        error_files = set((output / "errors").rglob("*.json"))
        error_files.update(p for p in logs.rglob("*") if p.is_file()
                           and "error" in str(p.relative_to(logs)).lower())
        sources = {
            "retrieved": (output / "retrieved").glob("*.json"),
            "candidate_sql": logs.rglob("*.sql"),
            "errors": error_files,
            "evidence": (output / "data/resources/documents").glob("*.txt"),
        }
        counts = {}
        for name, files in track("publish", sources.items(), "类"):
            target = output / (name + ".jsonl")
            temporary = target.with_suffix(".jsonl.tmp")
            counts[name] = 0
            with temporary.open("w", encoding="utf-8") as stream:
                for path in sorted(files):
                    relative = path.relative_to(output)
                    iid = next((Path(part).stem for part in reversed(relative.parts)
                                if Path(part).stem in questions), None)
                    if name == "evidence":
                        iid = evidence_ids.get(path.name)
                    content = path.read_text(encoding="utf-8")
                    row = {"instance_id": iid, "path": str(relative),
                           "content": json.loads(content) if path.suffix == ".json" else content}
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts[name] += 1
            temporary.replace(target)
        # Once published, a retry can finish deletion without rebuilding from partial inputs.
        data.write_json(marker, counts)

    for directory in ("checkpoints", "embeddings", "documents", "retrieved", "data/resources",
                      "stages", "errors"):
        path = output / directory
        if path.is_dir():
            shutil.rmtree(path)
    if logs.is_dir():
        for path in logs.iterdir():
            if path.name == "sql_selection":
                for child in path.iterdir():
                    if child.name != "selected.jsonl":
                        if child.is_dir():
                            shutil.rmtree(child)
                        else:
                            child.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
