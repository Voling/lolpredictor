import filecmp
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings, get_settings
from .evaluate import BUNDLE, missing_fits, write_bundle
from .ml.serving import VECTORS_FILE, write_vectors

ROOT = Path(__file__).resolve().parent.parent
STEPS = ("window", "features", "stream", "profiles", "blocks", "exposure", "evaluation", "train", "mirrored", "scores", "duos")
WORKER_STEPS = ("window", "features", "blocks")
COMMANDS = {
    "window": ("window", "--workers", "4"),
    "features": ("features", "--workers", "4"),
    "stream": ("stream",),
    "profiles": ("profiles",),
    "blocks": ("blocks",),
    "exposure": ("exposure",),
    "evaluation": ("evaluation",),
    "train": ("train",),
    "mirrored": ("mirrored",),
    "scores": ("interaction", "--skip-fit"),
    "duos": ("duos",),
    "network": ("pairnet",),
}
SERVED_MODELS = (
    "interaction_matrix.npz",
    "interaction_scores.npz",
    "seat_weights.npz",
    "seat_report.json",
    "interaction_report.json",
    "pairnet_report.json",
    "training_report.json",
    "synergy_model.pkl",
    "duo_records.parquet",
    "duo_scores.npz",
    "duo_report.json",
    "player_history.parquet",
    "champion_effects.parquet",
)
SERVED_PROCESSED = (
    "player_styles.parquet",
    "player_names.parquet",
    "hinge.parquet",
    "player_profiles.parquet",
    "pair_history.parquet",
    "propensity_report.json",
    "exposure.parquet",
    "player_champions.parquet",
)
NETWORK_REPORT = "pairnet_report.json"
TELLING = (("models", "interaction_matrix.npz"), ("models", "seat_weights.npz"), ("processed", "player_styles.parquet"), ("processed", "hinge.parquet"))
KEEP_RUNS = 5
MANIFEST = "manifest.json"
BUILD = "build.json"
SERVABLE = ("built", "served")


class NotServable(ValueError):
    pass


class MixedCorpus(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def plan(start: str | None = None, stop: str | None = None, network: bool = False) -> list[str]:
    steps = [*STEPS, *(["network"] if network else [])]
    for name in (start, stop):
        if name is not None and name not in steps:
            raise ValueError(f"unknown step {name!r}, choose from {', '.join(steps)}")
    first = steps.index(start) if start else 0
    last = steps.index(stop) + 1 if stop else len(steps)
    if last <= first:
        raise ValueError(f"{stop} comes before {start}")
    return steps[first:last]


def git_state(root: Path = ROOT) -> dict:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        changed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        return {"sha": sha, "dirty": bool(changed)}
    except (OSError, subprocess.CalledProcessError):
        return {"sha": None, "dirty": None}


def corpus_counts(settings: Settings) -> dict:
    from .ingest.store import Store

    try:
        store = Store(settings)
    except Exception as error:
        return {"error": str(error)[:200]}
    try:
        return {**{name: int(value) for name, value in store.counts().items()}, "batches": store.batch_counts()}
    finally:
        store.close()


def run_step(settings: Settings, step: str, log_path: Path, runner=None) -> int:
    command = [sys.executable, "-m", "synergy", *COMMANDS[step]]
    if runner is not None:
        return int(runner(step, command, log_path))
    env = {**os.environ, "DATA_DIR": str(settings.data_dir.resolve()), "CORPUS_BATCHES": settings.corpus_batches, "PYTHONIOENCODING": "utf-8"}
    with open(log_path, "w", encoding="utf-8") as log:
        return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode


def write_manifest(run_dir: Path, manifest: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def read_manifest(run_dir: Path) -> dict | None:
    try:
        return json.loads((run_dir / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _new_run(settings: Settings, suffix: str, counts) -> tuple[str, dict]:
    stamp = f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}{suffix}"
    run_id, tries = stamp, 1
    while (settings.runs_dir / run_id).exists():
        tries += 1
        run_id = f"{stamp}-{tries}"
    manifest = {"id": run_id, "started": _now(), "git": git_state(), "corpus": counts(settings), "steps": [], "status": "running"}
    write_manifest(settings.runs_dir / run_id, manifest)
    return run_id, manifest


def run_pipeline(
    settings: Settings | None = None,
    start: str | None = None,
    stop: str | None = None,
    network: bool = False,
    promote_after: bool = True,
    runner=None,
    counts=corpus_counts,
) -> dict:
    settings = settings or get_settings()
    steps = plan(start, stop, network)
    complete = stop is None or STEPS[-1] in steps
    if runner is not None:
        return _run(settings, steps, complete, promote_after, runner, counts)
    if set(steps) & set(WORKER_STEPS):
        from .queue import require_workers

        require_workers()
    from .ingest.lock import corpus_lock

    with corpus_lock(settings, "a pipeline run"):
        refuse_mixed_corpus(settings)
        return _run(settings, steps, complete, promote_after, runner, counts)


def refuse_mixed_corpus(settings: Settings) -> None:
    from .ingest.store import EVERYTHING, Store, parse_batches
    from .ingest.synthetic import SYNTHETIC

    if EVERYTHING not in parse_batches(settings.corpus_batches):
        return
    with Store(settings) as store, store.conn.cursor() as cursor:
        cursor.execute("SELECT COUNT(*) FILTER (WHERE source = %s) AS made_up, COUNT(*) AS matches FROM matches", (SYNTHETIC,))
        found = cursor.fetchone()
    if 0 < found["made_up"] < found["matches"]:
        raise MixedCorpus(f"The corpus has {found['made_up']:,} made up games among the real ones. Use --batches crawl to leave them out.")


def _run(settings: Settings, steps: list[str], complete: bool, promote_after: bool, runner, counts) -> dict:
    run_id, manifest = _new_run(settings, "", counts)
    run_dir = settings.runs_dir / run_id
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    mark_build(settings, run_id)
    print(f"run {run_id}: {' -> '.join(steps)}", flush=True)
    for step in steps:
        entry = {"name": step, "command": " ".join(COMMANDS[step]), "started": _now()}
        clock = time.time()
        code = run_step(settings, step, run_dir / "logs" / f"{step}.log", runner)
        entry.update({"seconds": round(time.time() - clock), "exit": code})
        manifest["steps"].append(entry)
        write_manifest(run_dir, manifest)
        print(f"  {step:10} exit {code} in {entry['seconds']:,}s", flush=True)
        if code != 0:
            return _finish(run_dir, manifest, "failed")
    if not complete:
        return _finish(run_dir, manifest, "partial")
    try:
        stage(settings, run_dir, manifest)
    except (NotServable, OSError) as problem:
        manifest["error"] = str(problem)
        return _finish(run_dir, manifest, "failed")
    _finish(run_dir, manifest, "built")
    return _serve(settings, run_id, manifest) if promote_after else manifest


def _finish(run_dir: Path, manifest: dict, status: str) -> dict:
    manifest.update({"status": status, "finished": _now()})
    write_manifest(run_dir, manifest)
    return manifest


def mark_build(settings: Settings, run_id: str) -> None:
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    (settings.model_dir / BUILD).write_text(json.dumps({"run": run_id}), encoding="utf-8")


def holds_served_build(settings: Settings) -> bool:
    run = settings.served_run()
    marked = read_manifest_like(settings.model_dir / BUILD)
    if marked and marked.get("run") != run:
        return False
    for kind, name in TELLING:
        working = {"models": settings.model_dir, "processed": settings.processed_dir}[kind] / name
        served = settings.runs_dir / str(run) / "serve" / kind / name
        if served.exists() and not (working.exists() and filecmp.cmp(working, served, shallow=False)):
            return False
    return True


def other_build(settings: Settings) -> str:
    return f"The working files are from another build than the served run {settings.served_run()}, so that run was left as it is."


def metrics(models: Path) -> dict:
    out = {}
    report = read_manifest_like(models / "interaction_report.json")
    if report:
        out["pair"] = {key: report.get(key) for key in ("minute", "matches", "cells_alone", "with_interaction", "gain", "interaction_spread", "informative")}
    seats = read_manifest_like(models / "seat_report.json")
    if seats:
        out["seats"] = seats
    duos = read_manifest_like(models / "duo_report.json")
    if duos:
        out["duos"] = {key: duos.get(key) for key in ("duos_kept", "spread", "noise", "split_half", "form", "champions", "held_out")}
    network = read_manifest_like(models / "pairnet_report.json")
    if network:
        out["network"] = {"curved_gain": network.get("curved", {}).get("gain"), "interaction": network.get("interaction")}
    return out


def read_manifest_like(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def missing_files(settings: Settings) -> list[str]:
    wanted = [settings.model_dir / name for name in SERVED_MODELS if name != NETWORK_REPORT]
    wanted += [settings.processed_dir / name for name in SERVED_PROCESSED]
    lost = [f"{path.parent.name}/{path.name}" for path in wanted if not path.exists()]
    return lost + [f"{BUNDLE}: {name}" for name in missing_fits(settings)]


def require_files(settings: Settings) -> None:
    missing = missing_files(settings)
    if missing:
        raise NotServable(f"The working files lack {', '.join(missing)}, so nothing was served.")


def _outdated(settings: Settings, name: str) -> bool:
    report, matrix = settings.model_dir / name, settings.model_dir / "interaction_matrix.npz"
    return name == NETWORK_REPORT and (not report.exists() or report.stat().st_mtime < matrix.stat().st_mtime)


def stage(settings: Settings, run_dir: Path, manifest: dict) -> None:
    require_files(settings)
    scratch = run_dir / "serve.part"
    try:
        _fill(settings, scratch, manifest)
        scratch.rename(run_dir / "serve")
    except BaseException:
        shutil.rmtree(scratch, ignore_errors=True)
        raise


def _fill(settings: Settings, scratch: Path, manifest: dict) -> None:
    started = datetime.fromisoformat(manifest["started"]).timestamp() if manifest["steps"] else 0.0
    copied, missing, reused = [], [], []
    for names, source, kind in ((SERVED_MODELS, settings.model_dir, "models"), (SERVED_PROCESSED, settings.processed_dir, "processed")):
        (scratch / kind).mkdir(parents=True)
        for name in names:
            if _outdated(settings, name):
                missing.append(f"{kind}/{name}")
                continue
            shutil.copy2(source / name, scratch / kind / name)
            copied.append(f"{kind}/{name}")
            if (source / name).stat().st_mtime < started:
                reused.append(f"{kind}/{name}")
    if write_vectors(scratch / "models", scratch / "processed") is None:
        raise NotServable("The style vectors could not be packed, so nothing was served.")
    copied.append(f"models/{VECTORS_FILE}")
    write_bundle(settings, scratch / BUNDLE)
    copied.append(BUNDLE)
    manifest["served"] = {"copied": copied, "missing": missing, "reused": reused}
    manifest["metrics"] = metrics(scratch / "models")


def promote(settings: Settings | None = None, run_id: str | None = None, counts=corpus_counts) -> dict:
    settings = settings or get_settings()
    if run_id is not None:
        return _serve(settings, run_id, _servable(settings, run_id))
    from .ingest.lock import corpus_lock

    with corpus_lock(settings, "a promote"):
        return _snapshot(settings, counts)


def _servable(settings: Settings, run_id: str) -> dict:
    run_dir = settings.runs_dir / run_id
    manifest = read_manifest(run_dir)
    if manifest is None:
        raise NotServable(f"no run named {run_id} under {settings.runs_dir}")
    if manifest.get("status") not in SERVABLE:
        raise NotServable(f"Run {run_id} is {manifest.get('status')}, so it can't be served.")
    if not (run_dir / "serve").is_dir():
        raise NotServable(f"Run {run_id} never saved its own files, so it can't be served.")
    return manifest


def _require_whole_build(settings: Settings) -> None:
    marked = read_manifest_like(settings.model_dir / BUILD) or {}
    last = read_manifest(settings.runs_dir / str(marked.get("run"))) or {}
    if last and last.get("status") not in SERVABLE:
        raise NotServable(f"The working files are only part of a build, because run {last['id']} is {last.get('status')}. Finish it with python -m synergy pipeline --from STEP.")


def _snapshot(settings: Settings, counts) -> dict:
    _require_whole_build(settings)
    require_files(settings)
    run_id, manifest = _new_run(settings, "-snapshot", counts)
    run_dir = settings.runs_dir / run_id
    try:
        stage(settings, run_dir, manifest)
    except BaseException as problem:
        manifest["error"] = str(problem)
        _finish(run_dir, manifest, "failed")
        raise
    _finish(run_dir, manifest, "built")
    mark_build(settings, run_id)
    return _serve(settings, run_id, manifest)


def _serve(settings: Settings, run_id: str, manifest: dict) -> dict:
    manifest.update({"status": "served", "promoted": _now()})
    write_manifest(settings.runs_dir / run_id, manifest)
    write_pointer(settings, run_id)
    prune(settings, current=run_id)
    return manifest


def write_pointer(settings: Settings, run_id: str) -> None:
    settings.pointer_path.parent.mkdir(parents=True, exist_ok=True)
    scratch = settings.pointer_path.with_suffix(".tmp")
    scratch.write_text(json.dumps({"run": run_id, "promoted": _now()}), encoding="utf-8")
    os.replace(scratch, settings.pointer_path)


def _age(run: dict) -> tuple[str, str]:
    return str(run.get("started") or ""), str(run["id"])


def list_runs(settings: Settings | None = None) -> list[dict]:
    settings = settings or get_settings()
    current = settings.served_run()
    found = []
    if settings.runs_dir.is_dir():
        for run_dir in settings.runs_dir.iterdir():
            manifest = read_manifest(run_dir)
            if manifest:
                found.append({**manifest, "current": manifest["id"] == current})
    return sorted(found, key=_age, reverse=True)


def prune(settings: Settings, current: str | None, keep: int = KEEP_RUNS) -> list[str]:
    runs = list_runs(settings)
    served = [run for run in runs if run.get("promoted") and (settings.runs_dir / run["id"] / "serve").is_dir()]
    ids = {run["id"] for run in served}
    others = [run for run in runs if run["id"] not in ids]
    removed = []
    for run in [*sorted(served, key=lambda run: (run["promoted"], *_age(run)), reverse=True)[keep:], *others[keep:]]:
        if run["id"] not in (current, settings.served_run()):
            shutil.rmtree(settings.runs_dir / run["id"], ignore_errors=True)
            removed.append(run["id"])
    return removed


def served_summary(settings: Settings | None = None) -> dict | None:
    settings = settings or get_settings()
    run_id = settings.served_run()
    manifest = read_manifest(settings.runs_dir / run_id) if run_id else None
    if manifest is None:
        return None
    return {
        "id": manifest["id"],
        "promoted": manifest.get("promoted"),
        "git": manifest.get("git"),
        "matches": (manifest.get("corpus") or {}).get("matches"),
        "metrics": manifest.get("metrics"),
    }
