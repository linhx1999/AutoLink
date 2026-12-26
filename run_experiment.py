"""Unified AutoLink dataset entry point. Validation/preparation never call an LLM."""

from __future__ import annotations

from contextlib import closing, nullcontext
import argparse
import hashlib
import fcntl
import importlib.metadata
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import copy_context
from functools import partial
from itertools import product
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "run"))
from compact_results import finalize
import data_layer as data
import telemetry
import progress
import bird_results
from model_errors import ExperimentFailure, OutputTokenLimit
from prompt_builder import prompt_hashes
from stage_progress import advance, stage_bar, track

LINK_STAGES = [
    "embeddings",
    "retrieve",
    "add_ids",
    "initial_schema",
    "explore",
    "merge",
    "final_schema",
]
SQL_STAGES = ["generate", "execute", "revise", "select", "export"]
ENV_DEFAULTS = {
    "WORKERS": "1",
    "TOP_N": "100",
    "NUM_CANDIDATES": "5",
    "MAX_TOKENS": "16384",
    "MODEL_TIMEOUT": "1800",
    "SQL_TIMEOUT": "600",
    "EXPLORE_TEMPERATURE": "0",
    "GENERATE_TEMPERATURE": "0.6",
    "REVISE_TEMPERATURE": "0",
    "SELECT_TEMPERATURE": "0",
}


def question_error(output: Path, instance_id: str) -> dict | None:
    path = output / "errors" / (instance_id + ".json")
    return data.read_json(path) if path.exists() else None


def candidate_error_path(output: Path, key: str) -> Path:
    return output / "errors" / "candidates" / (key + ".json")


def mark_output_limit(
    output: Path, stage: str, key: str, error: OutputTokenLimit
) -> None:
    instance_id = key.split("/", 1)[0]
    candidate = stage in ("generate", "revise")
    path = candidate_error_path(output, key) if candidate else output / "errors" / (instance_id + ".json")
    data.write_json(
        path,
        {
            "status": "error",
            "error_type": "output_token_limit",
            "instance_id": instance_id,
            "stage": stage,
            "unit": key,
            "call_record": error.call_record,
            "record_id": error.record_id,
        },
    )
    print("Candidate failed:" if candidate else "Question failed:", key, "output_token_limit; continuing", flush=True)


class ModelClient:
    """Experiment-only request settings and accounting; no global SDK mutation."""

    _record_lock = threading.Lock()

    def __init__(self, output: Path, stage: str):
        from openai import DefaultHttpxClient, OpenAI
        import math

        timeout = float(os.environ.get("MODEL_TIMEOUT", ENV_DEFAULTS["MODEL_TIMEOUT"]))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("MODEL_TIMEOUT must be a positive finite number of seconds")

        self.api = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=os.environ.get("OPENAI_BASE_URL"),
            max_retries=0,
            timeout=timeout,
            http_client=DefaultHttpxClient(trust_env=False),
        )
        self.output = output
        self.stage = stage
        key = f"{stage.upper()}_TEMPERATURE"
        self.temperature = float(os.environ.get(key, os.environ.get("TEMPERATURE", ENV_DEFAULTS[key])))
        self.count = 0
        self.chat = SimpleNamespace(completions=self)

    def create(self, **request):
        request.update(
            max_tokens=int(os.environ["MAX_TOKENS"]),
            temperature=self.temperature,
        )
        folder = self.output / "calls"
        with self._record_lock:
            self.count += 1
            fields = telemetry.call_metadata("llm")
            fields["stage"] = self.stage
            record = telemetry.Record(folder, **fields, request=request,
                                      endpoint=os.environ.get("OPENAI_BASE_URL"),
                                      ttft_seconds=None, ttft_unavailable_reason="non_streaming")
        api_started = time.perf_counter()
        try:
            response = self.api.chat.completions.create(**request)
        except BaseException as exc:
            record.finish("request_failure" if isinstance(exc, Exception) else "interrupted",
                          error=str(exc), error_type=type(exc).__name__,
                          api_seconds=time.perf_counter() - api_started)
            if isinstance(exc, Exception):
                raise ExperimentFailure("Model request failed; see call log") from exc
            raise
        api_seconds = time.perf_counter() - api_started
        payload = response.model_dump()
        try:
            msg = response.choices[0].message
            if not getattr(msg, "reasoning_content", None):
                msg.reasoning_content = getattr(msg, "reasoning", None) or ""
            finish_reason = response.choices[0].finish_reason
            outcome = "output_limit" if finish_reason == "length" else "success" if msg.content else "empty_content"
        except Exception as exc:
            record.finish("returned", response=payload, usage=payload.get("usage"),
                          api_seconds=api_seconds, outcome="invalid_response", error=str(exc))
            raise ExperimentFailure("Invalid model response; see call log") from exc
        record.finish("returned", request=request, response=payload, usage=payload.get("usage"),
                      finish_reason=finish_reason, outcome=outcome, api_seconds=api_seconds)
        if finish_reason == "length":
            raise OutputTokenLimit(record.path, request["max_tokens"], payload.get("usage"), record.id)
        if not msg.content:
            raise ExperimentFailure("No final content; stage remains incomplete")
        return response


def run_unit(output, stage, key, operation, required, outcomes=None):
    with telemetry.unit_scope(output, stage, key) as attempt:
        workspace = nullcontext()
        if stage in ("generate", "execute", "revise", "select") and (output / "progress.sqlite").exists():
            workspace = progress.candidate_files(output, stage, key, required + (outcomes or []))
        with workspace:
            outcome = _run_unit(output, stage, key, operation, required, outcomes)
        attempt.data["outcome"] = outcome
        return outcome


def _run_unit(
    output: Path,
    stage: str,
    key: str,
    operation,
    required: list[Path],
    outcomes: list[Path] | None = None,
) -> str:
    """Resume only fully persisted units; replay a partially written unit."""
    if question_error(output, key.split("/", 1)[0]):
        print("Resume: skip failed question", key, flush=True)
        return "skipped_terminal"
    if stage in ("generate", "execute", "revise") and candidate_error_path(output, key).is_file():
        return "skipped_terminal"
    outcomes = outcomes or []
    checkpoint = (
        output
        / "checkpoints"
        / stage
        / (hashlib.sha256(key.encode()).hexdigest() + ".json")
    )
    stored = (output / "progress.sqlite").exists()
    record = None
    if stored:
        with closing(progress.connect(output)) as db:
            row = db.execute("SELECT artifacts FROM checkpoints WHERE stage=? AND unit=?", (stage, key)).fetchone()
        if row:
            record = {"status": "complete", "artifacts": json.loads(row[0])}
    elif checkpoint.exists():
        record = data.read_json(checkpoint)
    if record:
        hashes = record.get("artifacts", {})
        if (
            record.get("status") == "complete"
            and hashes
            and all(
                Path(path).is_file() and data.file_hash(Path(path)) == digest
                for path, digest in hashes.items()
            )
        ):
            print("Resume: skip", stage, key, flush=True)
            return "skipped_checkpoint"
    # These are outputs owned solely by this unit, never input datasets.
    for path in required + outcomes:
        path.unlink(missing_ok=True)
    try:
        operation()
    except OutputTokenLimit as exc:
        mark_output_limit(output, stage, key, exc)
        return "output_limit"
    if any(not path.is_file() for path in required):
        raise ExperimentFailure("Incomplete unit artifacts: " + stage + "/" + key)
    completed_outcomes = [path for path in outcomes if path.is_file()]
    if outcomes and len(completed_outcomes) != 1:
        raise ExperimentFailure(
            "Expected exactly one execution outcome: " + stage + "/" + key
        )
    paths = required + completed_outcomes
    hashes = {str(path.resolve()): data.file_hash(path) for path in paths}
    if stored:
        with closing(progress.connect(output)) as db, db:
            db.execute("INSERT OR REPLACE INTO checkpoints VALUES (?, ?, ?)", (stage, key, json.dumps(hashes)))
    else:
        data.write_json(checkpoint, {"status": "complete", "key": key, "artifacts": hashes})
    return "complete"


def parallel_results(items, operation, workers: int):
    """Bound in-flight work; stop submitting after failure and propagate it."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        for item in items:
            yield operation(item)
        return
    iterator = iter(items)
    executor = ThreadPoolExecutor(max_workers=workers)
    pending = set()
    try:
        for item in iterator:
            pending.add(executor.submit(copy_context().run, operation, item))
            if len(pending) == workers:
                break
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
            for _ in done:
                try:
                    item = next(iterator)
                except StopIteration:
                    break
                pending.add(executor.submit(copy_context().run, operation, item))
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def run_parallel(items, operation, workers: int, stage: str, unit: str) -> None:
    counts = {"完成": 0, "超限": 0, "跳过": 0}
    with stage_bar(stage, len(items), unit) as bar:
        if not items:
            return
        bar.set_postfix(counts, refresh=False)
        for outcome in parallel_results(items, operation, workers):
            if outcome == "output_limit":
                counts["超限"] += 1
            elif outcome.startswith("skipped"):
                counts["跳过"] += 1
            else:
                counts["完成"] += 1
            bar.set_postfix(counts, refresh=False)
            bar.update()


def run_stage(stage: str, output: Path) -> None:
    """Dispatch original method functions; all data access is through data_layer."""
    questions = data.load_questions()
    if stage in ("explore", "generate", "execute", "revise", "select"):
        questions = {
            iid: item
            for iid, item in questions.items()
            if not question_error(output, iid)
        }
        if not questions:
            with stage_bar(stage, 0, "题" if stage in ("explore", "select") else "候选"):
                pass
            print("No pending non-terminal questions in", stage, flush=True)
            return
    log = str(output / "logs")
    task = "experiment"
    count = int(os.environ["NUM_CANDIDATES"])
    workers = int(os.environ.get("WORKERS", "1"))
    Path(log).mkdir(exist_ok=True)
    if stage == "documents":
        import generate_docs

        with stage_bar(stage, len(data.runtime()["databases"]), "库") as bar:
            for kind in ("sqlite", "bigquery", "snowflake"):
                generate_docs.generate_documents(
                    data.resource_path("databases/" + kind), track=partial(advance, bar)
                )
    elif stage == "embeddings":
        import embedding_docs

        embedding_docs.embed_documents(
            data.artifact_path("documents/localdb.json"),
            data.artifact_path("embeddings/localdb"),
        )
    elif stage == "retrieve":
        import retrieve_topk_schema

        candidates = {}
        for iid, info in track(stage, questions.items()):
            saved = output / "retrieved" / (iid + ".json")

            def retrieve_one():
                for folder in ("cache", "status"):
                    Path(log, folder, iid + ".json").unlink(missing_ok=True)
                result = retrieve_topk_schema.process_batch_with_device(
                    {iid: info}, 0, int(os.environ["TOP_N"]), log
                )
                data.write_json(saved, result[iid])

            run_unit(
                output,
                stage,
                iid,
                retrieve_one,
                [
                    saved,
                    Path(log, "cache", iid + ".json"),
                    Path(log, "status", iid + ".json"),
                ],
            )
            candidates[iid] = data.read_json(saved)
        data.write_json(Path(log, "initial_candidates.json"), candidates)
    elif stage == "add_ids":
        import add_id

        with stage_bar(stage, 2 * len(questions), "步") as bar:
            add_id.add_pre_rule(log, track=partial(advance, bar))
    elif stage in ("initial_schema", "final_schema"):
        import generate_schema

        generate_schema.generate_schema_prompt(
            log, is_initial=stage == "initial_schema"
        )
    elif stage == "explore":
        # Native module constructs a client at import; suppress process proxy discovery for local API only.
        import complete_schema

        complete_schema.client = ModelClient(output, stage)
        for folder in (
            "backup",
            "candidates",
            "model_output",
            "tool_calls",
            "input",
            "error",
        ):
            Path(log, folder).mkdir(exist_ok=True)
        initial = data.read_json(Path(log, "initial_candidates.json"))

        def explore_one(iid):
            complete_schema.backup_instance_state(iid, log)
            complete_schema.restore_instance_state(iid, log)
            status = data.read_json(Path(log, "status", iid + ".json"))
            if status["is_complete"]:
                return "skipped_complete"
            return run_unit(
                output,
                stage,
                iid,
                lambda: complete_schema.process_instance_batch(
                    {iid: initial[iid]}, log
                ),
                [
                    Path(log, folder, iid + suffix)
                    for folder, suffix in [
                        ("candidates", ".json"),
                        ("model_output", ".txt"),
                        ("tool_calls", ".json"),
                        ("input", ".txt"),
                    ]
                ],
            )

        run_parallel(questions, explore_one, workers, stage, "题")
    elif stage == "merge":
        import postprocess

        with stage_bar(stage, 2 * len(questions), "步") as bar:
            postprocess.merge(log, is_preprocess=True, track=partial(advance, bar))
    elif stage == "generate":
        import sql_generation as module

        client = ModelClient(output, stage)
        module.OpenAI = lambda **kwargs: client
        generator = module.SQLGenerator()
        def generate_one(item):
            cid, iid = item
            raw = Path(log, "sql_gen", f"{task}_sql_generation_{cid}", iid + ".txt")
            sql = Path(log, "sql_gen", f"{task}_sql_{cid}", iid + ".sql")
            def generate():
                module.run_task(generator, questions, f"{log}/final_schema_prompts", log, task, iid, cid)
                sql.parent.mkdir(parents=True, exist_ok=True)
                sql.write_text(module.clean_sql(raw.read_text()), encoding="utf-8")
            return run_unit(output, stage, f"{iid}/{cid}", generate,
                            [raw, Path(log, "sql_gen", f"{task}_reasoning_{cid}", iid + ".txt"), sql])

        tasks = list(product(range(count), questions))
        run_parallel(tasks, generate_one, workers, stage, "候选")
    elif stage == "execute":
        import sql_execution as module

        for cid in range(count):
            for folder in (
                f"{task}_execution_error_{cid}",
                f"{task}_execution_result_{cid}",
            ):
                Path(log, "sql_gen", folder).mkdir(parents=True, exist_ok=True)

        def execute_one(item):
            cid, iid = item
            question = questions[iid]
            sql = Path(
                log, "sql_gen", f"{task}_sql_{cid}", iid + ".sql"
            )
            return run_unit(
                output,
                stage,
                f"{iid}/{cid}",
                lambda: module.execute(sql.read_text(), iid, question["db_name"], cid, log, task),
                [],
                [
                    Path(
                        log,
                        "sql_gen",
                        f"{task}_execution_{kind}_{cid}",
                        iid + suffix,
                    )
                    for kind, suffix in [("error", ".txt"), ("result", ".csv")]
                ],
            )

        tasks = list(product(range(count), questions))
        run_parallel(tasks, execute_one, workers, stage, "候选")
    elif stage == "revise":
        import sql_revise as module

        client = ModelClient(output, stage)
        module.OpenAI = lambda **kwargs: client
        reviser = module.SQLReviser()
        def revise_one(item):
            cid, iid = item
            return run_unit(
                output,
                stage,
                f"{iid}/{cid}",
                lambda: module.run_task(
                    reviser,
                    questions,
                    f"{log}/final_schema_prompts",
                    log,
                    task,
                    iid,
                    cid,
                ),
                [
                    Path(log, "sql_revise", f"{task}_sql_{cid}", iid + ".sql"),
                    Path(
                        log, "sql_revise", f"{task}_messages_{cid}", iid + ".json"
                    ),
                ],
                [
                    Path(log, "sql_revise", f"{task}_sql_{cid}", iid + suffix)
                    for suffix in (".csv", ".txt")
                ],
            )

        if (output / "progress.sqlite").exists():
            tasks = sorted(progress.failed_candidates(output))
        else:
            tasks = [(cid, iid) for cid, iid in product(range(count), questions)
                     if Path(log, "sql_gen", f"{task}_execution_error_{cid}", iid + ".txt").is_file()]
        run_parallel(tasks, revise_one, workers, stage, "候选")
    elif stage == "select":
        import sql_selection as module

        client = ModelClient(output, stage)
        module.OpenAI = lambda **kwargs: client
        Path(log, "sql_selection").mkdir(exist_ok=True)
        args = SimpleNamespace(
            log_path=log,
            task=task,
            num_candidates=count,
            max_rows=1000,
            max_chars=10000,
        )
        selection_lock = threading.Lock()

        def select_one(iid):
            eligible = [cid for cid in range(count)
                        if not candidate_error_path(output, f"{iid}/{cid}").is_file()]
            if not eligible:
                data.write_json(output / "errors" / (iid + ".json"), {
                    "status": "error", "error_type": "output_token_limit",
                    "instance_id": iid, "stage": "select", "unit": iid,
                    "reason": "all_candidates_output_limit",
                })
                return "output_limit"
            return run_unit(
                output,
                stage,
                iid,
                lambda: module.process_instance(iid + ".txt", args, selection_lock, candidate_ids=eligible),
                [Path(log, "sql_selection/final", iid, "selected.sql")],
                [
                    Path(log, "sql_selection/final", iid, filename)
                    for filename in ("result.csv", "error.txt")
                ],
            )

        run_parallel(questions, select_one, workers, stage, "题")
    elif stage == "export":
        rows = []
        identities = data.read_json(output / "identity.json")
        for identity in track(stage, identities):
            p = Path(
                log, "sql_selection/final", identity["instance_id"], "selected.sql"
            )
            failure = question_error(output, identity["instance_id"])
            sql = ""
            if not failure:
                sql = progress.selected_sql(output, identity["instance_id"]) if (output / "progress.sqlite").exists() else p.read_text().strip()
            if not failure and not sql:
                raise ExperimentFailure(
                    "Missing prediction: " + identity["instance_id"]
                )
            row = {
                **identity,
                "pred": sql,
                "status": "error" if failure else "complete",
            }
            if failure:
                row["error_type"] = failure["error_type"]
                row["error_stage"] = failure["stage"]
            rows.append(row)
        data.export_predictions(
            data.runtime()["dataset"],
            output,
            identities,
            rows,
        )
    else:
        raise ValueError(stage)


def validate_model_metadata(models: dict, model: str) -> None:
    if not any(item.get("id") == model for item in models.get("data", [])):
        raise ValueError("Configured model is not served: " + model)


def check_model_service(env: dict) -> None:
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        env["OPENAI_BASE_URL"].rstrip("/") + "/models",
        headers={"Authorization": "Bearer " + env["OPENAI_API_KEY"]},
    )
    with opener.open(request, timeout=10) as response:
        models = json.load(response)
    validate_model_metadata(models, env.get("MODEL_NAME", ""))


def package_versions() -> dict:
    versions = {}
    for name in (
        "openai",
        "httpx",
        "pandas",
        "vllm",
        "faiss-cpu",
        "transformers",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def main() -> None:
    invocation_started = telemetry.now()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=data.SUPPORTED_DATASETS, default=os.environ.get("DATASET")
    )
    parser.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "1")))
    parser.add_argument(
        "--sql-readers", type=int, default=os.environ.get("SQL_READERS", data.DEFAULT_SQL_READERS),
        help="Concurrent SQLite reads in exploration and revision (default: 4)",
    )
    parser.add_argument("--split", choices=("MINIDEV", "minidev", "dev"), default=os.environ.get("SPLIT"))
    parser.add_argument("--data_root", type=Path, default=os.environ.get("DATA_ROOT"))
    parser.add_argument(
        "--database_root", type=Path, default=os.environ.get("DATABASE_ROOT")
    )
    parser.add_argument("--output_dir", type=Path, default=os.environ.get("OUTPUT_DIR"))
    parser.add_argument("--limit", type=int, default=int(os.environ.get("LIMIT", "0")))
    parser.add_argument(
        "--stage",
        choices=("validate", "prepare", "link", "sql", "all"),
        default="all",
    )
    compatibility = parser.add_mutually_exclusive_group()
    compatibility.add_argument("--check", action="store_true")
    compatibility.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--internal-stage", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.sql_readers < 1:
        parser.error("--sql-readers must be positive")
    if args.internal_stage:
        data.configure_sql_readers(args.sql_readers)
        with telemetry.scope(stage=args.internal_stage, output_dir=os.environ["AUTOLINK_OUTPUT_DIR"]):
            run_stage(args.internal_stage, Path(os.environ["AUTOLINK_OUTPUT_DIR"]))
        return
    if not args.dataset or not args.data_root:
        parser.error("--dataset and --data_root are required")
    if args.check:
        args.stage = "validate"
    if args.prepare_only:
        args.stage = "prepare"
    from embedding_client import EmbeddingConfig
    embedding = EmbeddingConfig.from_env()
    layout = data.resolve_dataset(args.data_root, args.dataset, args.database_root, args.split)
    questions = layout.load_questions()
    if args.limit < 0 or args.limit > len(questions):
        raise ValueError("Invalid limit")
    if args.limit:
        questions = questions[: args.limit]
    report = layout.validate(questions, track=partial(track, "validate"))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.stage == "validate":
        return
    if not args.output_dir:
        parser.error("--output_dir is required beyond validation")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = {}
        for key, default in ENV_DEFAULTS.items():
            if key.endswith("_TEMPERATURE"):
                default = os.environ.get("TEMPERATURE", default)
            settings[key] = os.environ.get(key, default)
        settings["WORKERS"] = str(args.workers)
        settings["SQL_READERS"] = str(args.sql_readers)
        settings.update(
            EMBEDDING_MODEL=embedding.model,
            EMBEDDING_BASE_URL=embedding.base_url,
            EMBEDDING_DIMENSIONS=str(embedding.dimensions),
            EMBEDDING_MAX_TOKENS=str(embedding.max_tokens),
        )
        if not embedding.base_url:
            # Subprocesses run in the output directory. Resolve relative paths once here.
            settings["EMBEDDING_MODEL_PATH"] = embedding.model_path
        if int(settings["MAX_TOKENS"]) <= 0:
            raise ValueError("MAX_TOKENS must be positive")
        manifest = {
            "protocol": "autolink-data-layer-v1",
            "run_id": os.environ.get("AUTOLINK_RUN_ID", output.name),
            "dataset": layout.dataset,
            "split": layout.split,
            "instances": [q.instance_id for q in questions],
            "input_hashes": layout.source_hashes(questions, track=partial(track, "hash_inputs", unit="文件")),
            "settings": settings,
            "embedding": embedding.signature(),
            "model": os.environ.get("MODEL_NAME"),
            "endpoint": os.environ.get("OPENAI_BASE_URL"),
            "prompt_hashes": prompt_hashes(layout.dataset),
            "code_hashes": {
                str(p.relative_to(ROOT)): data.file_hash(p)
                for p in [ROOT / "run_experiment.py", *sorted((ROOT / "run").glob("*.py"))]
            },
            "packages": package_versions(),
        }
        bird = layout.dataset == "bird"
        if bird and (output / "summary.json").exists():
            if manifest != data.read_json(output / "run_config.json"):
                raise ValueError("Configuration changed: use a new output directory")
            bird_results.finish_cleanup(output)
            print("Completed experiment:", output)
            return
        old = output / "manifest.json"
        if old.exists() and data.read_json(old) != manifest:
            raise ValueError("Configuration changed: use a new output directory")
        if (output / "analysis_ready.json").exists():
            finalize(output)
            print("Completed experiment:", output)
            return
        data.write_json(old, manifest)
        if bird:
            progress.initialize(output)
            progress.unpack(output, progress.IDLE_GROUPS)
        exported = False
        try:
            with telemetry.span(output, "sessions", started=invocation_started,
                                requested_stage=args.stage, workers=args.workers, run_id=manifest["run_id"]) as session:
                with telemetry.scope(session_id=session.id, run_id=manifest["run_id"], output_dir=str(output)):
                    with telemetry.span(output, "stages", stage="prepare"):
                        with progress.working_files(output, "prepare", bird):
                            runtime_path = layout.prepare(output, questions, track=partial(track, "prepare"))
                    env = os.environ.copy()
                    env["AUTOLINK_SESSION_ID"] = session.id
                    env["AUTOLINK_RUN_ID"] = manifest["run_id"]
                    env.update(settings)
                    if not embedding.base_url:
                        # LLM requests go to a separate service, so all local stages can run on CPU.
                        env["CUDA_VISIBLE_DEVICES"] = ""
                        env["HF_HUB_OFFLINE"] = "1"
                    env.setdefault("TOKENIZERS_PARALLELISM", "false")
                    env["AUTOLINK_DATASET_CONFIG"] = str(runtime_path)
                    env["AUTOLINK_OUTPUT_DIR"] = str(output)
                    if args.stage in ("link", "sql", "all"):
                        if not env.get("OPENAI_BASE_URL") or not env.get("OPENAI_API_KEY"):
                            raise ValueError("Set API configuration in the experiment shell script")
                        # Only the local endpoint bypasses process proxy settings; remote endpoints keep them.
                        from urllib.parse import urlparse

                        if urlparse(env["OPENAI_BASE_URL"]).hostname in (
                            "127.0.0.1",
                            "localhost",
                            "::1",
                        ):
                            for key in (
                                "HTTP_PROXY",
                                "HTTPS_PROXY",
                                "ALL_PROXY",
                                "http_proxy",
                                "https_proxy",
                                "all_proxy",
                            ):
                                env.pop(key, None)
                    stages = ["documents"]
                    if args.stage in ("link", "all"):
                        stages += LINK_STAGES
                    if args.stage == "sql" and not (output / "stages/final_schema.json").exists():
                        raise ValueError("Run --stage link first with the same output directory")
                    if args.stage in ("sql", "all"):
                        stages += SQL_STAGES
                    if any(
                        stage in ("explore", "generate", "revise", "select")
                        and not (output / "stages" / (stage + ".json")).exists()
                        for stage in stages
                    ):
                        check_model_service(env)
                    for stage in stages:
                        with telemetry.span(output, "stages", stage=stage) as stage_record:
                            marker = output / "stages" / (stage + ".json")
                            if marker.exists() and data.read_json(marker).get("status") == "complete":
                                print("Resume: skip stage", stage, flush=True)
                                stage_record.data["outcome"] = "skipped"
                                continue
                            env["AUTOLINK_STAGE"] = stage
                            env["AUTOLINK_STAGE_ATTEMPT_ID"] = stage_record.id
                            log_path = output / ("run.log" if bird else stage + ".log")
                            with progress.working_files(output, stage, bird), log_path.open("a") as log, os.fdopen(os.dup(sys.stderr.fileno()), "w") as console:
                                env["AUTOLINK_PROGRESS_FD"] = str(console.fileno())
                                print(f"[{telemetry.utc(time.time())}] Starting {stage}", file=log, flush=True)
                                result = subprocess.run(
                                    [
                                        sys.executable,
                                        str(ROOT / "run_experiment.py"),
                                        "--internal-stage",
                                        stage,
                                    ],
                                    env=env,
                                    cwd=output,
                                    pass_fds=(console.fileno(),),
                                    stdout=log,
                                    stderr=subprocess.STDOUT,
                                )
                                if result.returncode:
                                    with log_path.open("rb") as stream:
                                        stream.seek(max(0, log_path.stat().st_size - 4096))
                                        tail = stream.read().decode(errors="replace")
                                    raise RuntimeError(f"{stage} failed (exit {result.returncode})\n{tail}")
                                print(f"[{telemetry.utc(time.time())}] Completed {stage}", file=log, flush=True)
                            data.write_json(marker, {"status": "complete"})
                            print("Completed stage:", stage, flush=True)
                        telemetry.summarize(output)
                    print("Output:", output)

            exported = args.stage in ("sql", "all")
        finally:
            telemetry.summarize(output)
            if bird and not exported:
                progress.pack(output, progress.IDLE_GROUPS)
        if exported:
            if bird:
                names = ("data/resources", "retrieved", "logs/error", "logs/sql_selection")
                progress.unpack(output, names)
                bird_results.publish(output)
            else:
                finalize(output)
    finally:
        os.close(lock_fd)


if __name__ == "__main__":
    main()
