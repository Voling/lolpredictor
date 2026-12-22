import json
import os
import pickle
import shutil

import numpy as np
import pandas as pd
import pytest

from synergy import pipeline
from synergy.config import Settings
from synergy.evaluate import BUNDLE, BUNDLE_FILES, write_bundle
from synergy.ingest.lock import CorpusBusy, corpus_lock
from synergy.pipeline import (
    KEEP_RUNS,
    SERVED_MODELS,
    SERVED_PROCESSED,
    STEPS,
    NotServable,
    list_runs,
    plan,
    promote,
    prune,
    run_pipeline,
    served_summary,
    write_manifest,
    write_pointer,
)


def _counts(settings):
    return {"matches": 12, "players": 40}


def _fine(step, command, log_path):
    return 0


def _working(settings, style=1.0):
    settings.ensure_dirs()
    for name in (*SERVED_MODELS, *BUNDLE_FILES):
        (settings.model_dir / name).write_bytes(b"fit")
    for name in SERVED_PROCESSED:
        (settings.processed_dir / name).write_bytes(b"table")
    for name in ("training_report.json", "duo_report.json"):
        (settings.model_dir / name).write_text("{}", encoding="utf-8")
    (settings.model_dir / "pairnet_report.json").unlink()
    (settings.model_dir / "interaction_report.json").write_text(
        json.dumps({"matches": 12, "cells_alone": 0.05, "with_interaction": 0.0501, "gain": 0.0001, "interaction_spread": 22.6, "informative": True}),
        encoding="utf-8",
    )
    (settings.model_dir / "seat_report.json").write_text(json.dumps({"held_out": {"TOP": 0.09}}), encoding="utf-8")
    np.savez(settings.model_dir / "interaction_matrix.npz", matrix=np.eye(1), columns=np.array(["tend_dive_tmb_own"]))
    seat = {"puuid": ["a"], "position": ["TOP"]}
    pd.DataFrame({**seat, "tend_dive_tmb_own": [style], "seats": [3]}).to_parquet(settings.processed_dir / "player_styles.parquet", index=False)
    pd.DataFrame({"puuid": ["a"]}).to_parquet(settings.processed_dir / "player_profiles.parquet", index=False)
    pd.DataFrame({**seat, "tend_dive": [2.0]}).to_parquet(settings.processed_dir / "exposure.parquet", index=False)
    (settings.model_dir / "tendency_fit.pkl").write_bytes(pickle.dumps({"initiate": {"prior": 2.5}, "follow": None}))
    np.savez(settings.model_dir / "movement_transitions.npz", world=np.ones((1, 2, 2)), positions=np.array(["TOP"]), kappa=np.array([1.0]), signature=np.zeros((1, 4)))
    basis = settings.processed_dir / "basis"
    basis.mkdir(exist_ok=True)
    (basis / "style.json").write_text(json.dumps({"sources": [], "columns": ["tend_dive_tmb_own"]}), encoding="utf-8")
    np.savez(basis / "reduced.npz", key=np.array("k"), centre=np.zeros(1), spread=np.ones(1))


def _style_of(settings):
    return float(pd.read_parquet(settings.served_processed_dir / "player_styles.parquet")["tend_dive_tmb_own"].iloc[0])


def _saved_by_old_code(settings, run_id, status, started, promoted=None, files=True):
    run_dir = settings.runs_dir / run_id
    write_manifest(run_dir, {"id": run_id, "started": started, "git": {}, "corpus": {"matches": 1}, "steps": [], "status": status, **({"promoted": promoted} if promoted else {})})
    if files:
        (run_dir / "serve" / "models").mkdir(parents=True)
        (run_dir / "serve" / "processed").mkdir()
    return run_id


def test_plan_slices_the_ordered_steps_and_rejects_unknown_ones():
    # given
    wanted = ("stream", "blocks")

    # when
    middle = plan(*wanted)
    tail = plan("mirrored", network=True)

    # then
    assert middle == ["stream", "profiles", "blocks"]
    assert tail == ["mirrored", "scores", "duos", "network"]
    order = plan()
    assert order.index("blocks") < order.index("exposure") and order.index("evaluation") < order.index("train")
    with pytest.raises(ValueError):
        plan("blocks", "stream")
    with pytest.raises(ValueError):
        plan("nothing")


def test_a_failing_step_stops_the_run_and_leaves_serving_untouched(tmp_path):
    # given
    settings = Settings(data_dir=tmp_path)
    _working(settings)
    seen = []

    def runner(step, command, log_path):
        seen.append(step)
        log_path.write_text(step, encoding="utf-8")
        return 0 if step != "profiles" else 3

    # when
    manifest = run_pipeline(settings, start="stream", stop="blocks", runner=runner, counts=_counts)

    # then
    assert seen == ["stream", "profiles"]
    assert manifest["status"] == "failed" and [step["exit"] for step in manifest["steps"]] == [0, 3]
    assert manifest["corpus"] == {"matches": 12, "players": 40}
    assert settings.served_run() is None
    assert settings.served_model_dir == settings.model_dir


def test_a_finished_run_is_copied_aside_and_served_atomically(tmp_path):
    # given
    settings = Settings(data_dir=tmp_path)
    _working(settings)

    # when
    manifest = run_pipeline(settings, start="mirrored", runner=_fine, counts=_counts)
    _working(settings, style=9.0)

    # then
    assert manifest["status"] == "served" and settings.served_run() == manifest["id"]
    assert settings.served_model_dir == settings.runs_dir / manifest["id"] / "serve" / "models"
    assert _style_of(settings) == 1.0
    assert "models/interaction_matrix.npz" in manifest["served"]["copied"]
    assert manifest["served"]["missing"] == ["models/pairnet_report.json"]
    assert manifest["metrics"]["pair"]["gain"] == 0.0001 and manifest["metrics"]["seats"]["held_out"]["TOP"] == 0.09
    assert served_summary(settings)["matches"] == 12 and served_summary(settings)["metrics"]["pair"]["informative"] is True
    assert not settings.pointer_path.with_suffix(".tmp").exists()


def test_old_runs_are_pruned_but_the_served_one_survives(tmp_path, database_url):
    # given
    settings = Settings(data_dir=tmp_path, database_url=database_url)
    _working(settings)
    served = promote(settings, counts=_counts)["id"]
    oldest = "00000000-000000"
    (settings.runs_dir / served).rename(settings.runs_dir / oldest)
    manifest_path = settings.runs_dir / oldest / "manifest.json"
    manifest_path.write_text(manifest_path.read_text(encoding="utf-8").replace(served, oldest), encoding="utf-8")
    write_pointer(settings, oldest)
    built = [
        run_pipeline(settings, start="scores", runner=lambda *_: 0, counts=_counts, promote_after=False)["id"]
        for _ in range(KEEP_RUNS + 1)
    ]

    # when
    removed = prune(settings, current=oldest)
    runs = list_runs(settings)

    # then
    assert len(set(built)) == KEEP_RUNS + 1
    assert oldest not in removed and (settings.runs_dir / oldest).is_dir()
    assert len(runs) == KEEP_RUNS + 1 and sum(run["current"] for run in runs) == 1
    assert removed == [sorted(built)[0]]


def test_promoting_a_run_that_was_served_before_only_moves_the_pointer(tmp_path):
    # given
    settings = Settings(data_dir=tmp_path)
    _working(settings)
    first = run_pipeline(settings, start="scores", runner=_fine, counts=_counts)["id"]
    _working(settings, style=2.0)
    second = run_pipeline(settings, start="scores", runner=_fine, counts=_counts)["id"]
    after_second = _style_of(settings)

    # when
    rolled = promote(settings, first)

    # then
    assert second != first and settings.served_run() == first
    assert rolled["status"] == "served" and after_second == 2.0 and _style_of(settings) == 1.0


def test_promoting_packs_the_style_vectors_next_to_the_models(tmp_path, database_url):
    # given
    settings = Settings(data_dir=tmp_path, database_url=database_url)
    _working(settings)

    # when
    manifest = promote(settings, counts=lambda _: {"matches": 1})

    # then
    assert "models/style_vectors.npz" in manifest["served"]["copied"]
    assert (settings.served_model_dir / "style_vectors.npz").exists()


def test_promoting_bundles_the_saved_fits_for_the_evaluator(tmp_path, database_url):
    # given
    settings = Settings(data_dir=tmp_path, database_url=database_url)
    _working(settings)

    # when
    full = promote(settings, counts=lambda _: {"matches": 1})

    # then
    bundle = settings.runs_dir / full["id"] / "serve" / BUNDLE
    assert BUNDLE in full["served"]["copied"]
    with np.load(bundle / "standardise.npz") as saved:
        assert int(saved["season"]) == settings.season
    assert json.loads((bundle / "tendency_priors.json").read_text(encoding="utf-8")) == {"initiate": 2.5, "follow": None}


@pytest.mark.parametrize("lost", ["models/synergy_model.pkl", "models/timeline_encoder.pt", "processed/exposure.parquet", "processed/basis/reduced.npz"])
def test_working_files_with_one_missing_are_not_served(tmp_path, database_url, lost):
    # given
    settings = Settings(data_dir=tmp_path, database_url=database_url)
    _working(settings)
    served = run_pipeline(settings, runner=_fine, counts=_counts)["id"]
    kept = (tmp_path / lost).read_bytes()
    (tmp_path / lost).unlink()

    # when
    with pytest.raises(NotServable) as refused:
        promote(settings, counts=_counts)
    run = run_pipeline(settings, runner=_fine, counts=_counts)

    # then
    assert lost.rsplit("/", 1)[1] in str(refused.value)
    assert run["status"] == "failed" and lost.rsplit("/", 1)[1] in run["error"]
    assert settings.served_run() == served and not (settings.runs_dir / run["id"] / "serve").exists()
    assert len(list_runs(settings)) == 2
    (tmp_path / lost).write_bytes(kept)
    with pytest.raises(NotServable, match="only part of a build"):
        promote(settings, counts=_counts)


def test_a_run_that_stops_early_is_not_served(tmp_path):
    # given
    settings = Settings(data_dir=tmp_path)
    _working(settings)

    # when
    run = run_pipeline(settings, stop="blocks", runner=_fine, counts=_counts)

    # then
    assert run["status"] == "partial" and settings.served_run() is None
    with pytest.raises(NotServable, match="partial"):
        promote(settings, run["id"])
    assert run_pipeline(settings, stop=STEPS[-1], runner=_fine, counts=_counts)["status"] == "served"


def test_a_failed_run_is_refused(tmp_path):
    # given
    settings = Settings(data_dir=tmp_path)
    _working(settings)
    run = run_pipeline(settings, runner=lambda step, *_: int(step == "duos"), counts=_counts)

    # when
    with pytest.raises(NotServable) as refused:
        promote(settings, run["id"])

    # then
    assert "failed" in str(refused.value) and settings.served_run() is None


def test_promoting_an_unserved_run_serves_its_own_files_and_not_a_later_build(tmp_path):
    # given
    settings = Settings(data_dir=tmp_path)
    _working(settings, style=1.0)
    first = run_pipeline(settings, runner=_fine, counts=_counts, promote_after=False)
    _working(settings, style=2.0)
    run_pipeline(settings, runner=_fine, counts=_counts, promote_after=False)

    # when
    served = promote(settings, first["id"])

    # then
    assert first["status"] == "built" and "promoted" not in first
    assert served["status"] == "served" and served["promoted"] and settings.served_run() == first["id"]
    assert _style_of(settings) == 1.0


def test_a_copy_that_breaks_off_leaves_the_served_run_alone(tmp_path, monkeypatch):
    # given
    settings = Settings(data_dir=tmp_path)
    _working(settings)
    served = run_pipeline(settings, runner=_fine, counts=_counts)["id"]

    def full(*_):
        raise OSError("no space left")

    monkeypatch.setattr(pipeline, "write_bundle", full)

    # when
    broken = run_pipeline(settings, runner=_fine, counts=_counts)

    # then
    assert broken["status"] == "failed" and broken["error"] == "no space left"
    assert settings.served_run() == served and not list((settings.runs_dir / broken["id"]).glob("serve*"))


def test_runs_saved_by_older_code_stay_listed_and_only_served_ones_can_be_promoted(tmp_path):
    # given
    settings = Settings(data_dir=tmp_path)
    snapshot = _saved_by_old_code(settings, "snapshot-20261001-101010", "served", "2026-10-01T17:10:10+00:00", "2026-10-01T17:12:00+00:00")
    built = _saved_by_old_code(settings, "20261002-101010", "built", "2026-10-02T17:10:10+00:00", files=False)

    # when
    with pytest.raises(NotServable):
        promote(settings, built)
    rolled = promote(settings, snapshot)

    # then
    assert [run["id"] for run in list_runs(settings)] == [built, snapshot]
    assert rolled["status"] == "served" and settings.served_run() == snapshot and rolled["promoted"] > "2026-10-01T17:12:00+00:00"


def test_snapshots_and_unserved_runs_do_not_push_out_the_run_to_roll_back_to(tmp_path):
    # given
    settings = Settings(data_dir=tmp_path)
    for day in range(1, 7):
        _saved_by_old_code(settings, f"snapshot-2026100{day}-000000", "served", f"2026-10-0{day}T00:00:00+00:00", f"2026-10-0{day}T01:00:00+00:00")
    before = _saved_by_old_code(settings, "20261010-000000", "served", "2026-10-10T00:00:00+00:00", "2026-10-10T01:00:00+00:00")
    for day in range(11, 19):
        _saved_by_old_code(settings, f"202610{day}-000000", "failed", f"2026-10-{day}T00:00:00+00:00", files=False)
    write_pointer(settings, before)
    _working(settings)

    # when
    run_pipeline(settings, runner=_fine, counts=_counts)

    # then
    served = [run["id"] for run in list_runs(settings) if run["status"] == "served"]
    assert before in served and len(served) == KEEP_RUNS
    assert "snapshot-20261001-000000" not in served and "snapshot-20261006-000000" in served
    assert len(list_runs(settings)) == 2 * KEEP_RUNS
    assert promote(settings, before)["id"] == before


def test_new_ids_sort_by_time_whatever_made_the_run(tmp_path, database_url, monkeypatch):
    # given
    settings = Settings(data_dir=tmp_path, database_url=database_url)
    _working(settings)
    moments = iter(["2026-12-01T10:00:00+00:00", "2026-12-02T10:00:00+00:00", "2026-12-03T10:00:00+00:00"])
    real = pipeline.datetime

    class _Clock(real):
        @classmethod
        def now(cls, zone=None):
            return real.fromisoformat(current[0])

    current = [next(moments)]
    monkeypatch.setattr(pipeline, "datetime", _Clock)

    # when
    ids = [promote(settings, counts=_counts)["id"]]
    current[0] = next(moments)
    ids.append(run_pipeline(settings, runner=_fine, counts=_counts)["id"])
    current[0] = next(moments)
    ids.append(promote(settings, counts=_counts)["id"])

    # then
    assert ids == sorted(ids) == ["20261201-100000-snapshot", "20261202-100000", "20261203-100000-snapshot"]


def test_a_snapshot_waits_for_the_corpus_while_a_rollback_and_the_pipeline_itself_go_through(tmp_path, database_url, monkeypatch):
    # given
    settings = Settings(data_dir=tmp_path, database_url=database_url)
    _working(settings)
    monkeypatch.setattr(pipeline, "run_step", lambda *_: 0)
    first = run_pipeline(settings, start="duos", counts=_counts)
    second = run_pipeline(settings, start="duos", counts=_counts)

    # when
    with corpus_lock(settings, "a pipeline run"):
        with pytest.raises(CorpusBusy):
            promote(settings, counts=_counts)
        promote(settings, first["id"])

    # then
    assert first["status"] == second["status"] == "served" and settings.served_run() == first["id"]


def test_a_run_says_which_files_it_did_not_rebuild_and_drops_an_older_network_report(tmp_path):
    # given
    settings = Settings(data_dir=tmp_path)
    _working(settings)
    for path in (settings.model_dir / "synergy_model.pkl", settings.model_dir / "pairnet_report.json"):
        path.write_text("{}", encoding="utf-8")
        os.utime(path, (1_700_000_000, 1_700_000_000))

    # when
    run = run_pipeline(settings, start="mirrored", runner=_fine, counts=_counts)

    # then
    assert "models/synergy_model.pkl" in run["served"]["reused"]
    assert run["served"]["missing"] == ["models/pairnet_report.json"]


def test_the_bundle_is_only_written_into_a_run_the_working_files_belong_to(tmp_path):
    # given
    settings = Settings(data_dir=tmp_path)
    _working(settings)
    first = run_pipeline(settings, runner=_fine, counts=_counts)["id"]
    own = write_bundle(settings)
    run_pipeline(settings, runner=_fine, counts=_counts)
    promote(settings, first)

    # when
    with pytest.raises(NotServable) as refused:
        write_bundle(settings)

    # then
    assert own == settings.runs_dir / first / "serve" / BUNDLE
    assert first in str(refused.value)


def test_a_run_served_by_older_code_is_matched_by_its_files(tmp_path):
    # given
    settings = Settings(data_dir=tmp_path)
    _working(settings)
    run = _saved_by_old_code(settings, "20261001-000000", "served", "2026-10-01T00:00:00+00:00", "2026-10-01T01:00:00+00:00")
    for kind, name in pipeline.TELLING:
        shutil.copy2(tmp_path / kind / name, settings.runs_dir / run / "serve" / kind / name)
    write_pointer(settings, run)

    # when
    same = pipeline.holds_served_build(settings)
    _working(settings, style=5.0)
    rebuilt = pipeline.holds_served_build(settings)

    # then
    assert same and not rebuilt


def test_the_exposure_and_champion_commands_leave_another_builds_run_alone(tmp_path, monkeypatch, capsys):
    # given
    from synergy import cli
    from synergy.features import exposure

    settings = Settings(data_dir=tmp_path)
    _working(settings)
    run_pipeline(settings, runner=_fine, counts=_counts)
    run_pipeline(settings, stop="blocks", runner=_fine, counts=_counts)
    served = settings.served_processed_dir
    before = {name: (served / name).read_bytes() for name in ("exposure.parquet", "player_champions.parquet")}

    def rewrite(settings):
        path = settings.processed_dir / "exposure.parquet"
        path.write_bytes(b"rebuilt")
        return {"path": str(path)}

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(exposure, "write_exposure", rewrite)

    # when
    codes = [cli.main(["exposure"]), cli.main(["champions"]), cli.main(["bundle"])]

    # then
    assert codes == [0, 1, 1]
    assert {name: (served / name).read_bytes() for name in before} == before
    assert (settings.processed_dir / "exposure.parquet").read_bytes() == b"rebuilt"
    assert capsys.readouterr().err.count("another build") == 3


def test_made_up_games_need_an_empty_corpus_or_force(tmp_path, fresh_database_url, monkeypatch, capsys):
    # given
    from synergy import cli
    from synergy.ingest.store import Store

    settings = Settings(data_dir=tmp_path, database_url=fresh_database_url)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    small = ["synthetic", "--players", "12"]

    # when
    first = cli.main([*small, "--matches", "2"])
    again = cli.main([*small, "--matches", "4"])
    everything = cli.main(["all", "--players", "12", "--matches", "4"])
    with Store(settings) as store:
        kept = store.counts()["matches"]
        settings.corpus_batches = "crawl"
        counted_as_real = len(store.corpus_ids())
    forced = cli.main([*small, "--matches", "4", "--force"])
    with Store(settings) as store:
        grown = store.counts()["matches"]

    # then
    assert (first, again, everything, forced) == (0, 1, 1, 0)
    assert kept == 2 and grown == 4 and counted_as_real == 0


def test_made_up_games_among_real_ones_are_not_trained_on_unless_left_out(tmp_path, fresh_database_url, monkeypatch):
    # given
    from synergy.ingest.synthetic import SYNTHETIC, generate

    settings = Settings(data_dir=tmp_path, database_url=fresh_database_url)
    _working(settings)
    monkeypatch.setattr(pipeline, "run_step", lambda *_: 0)
    generate(matches=2, players=12, settings=settings, source=SYNTHETIC)
    alone = run_pipeline(settings, start="duos", counts=_counts)
    generate(matches=1, players=12, settings=settings)

    # when
    with pytest.raises(pipeline.MixedCorpus) as refused:
        run_pipeline(settings, start="duos", counts=_counts)
    settings.corpus_batches = "crawl"
    crawl = run_pipeline(settings, start="duos", counts=_counts)

    # then
    assert alone["status"] == crawl["status"] == "served" and "--batches crawl" in str(refused.value)
