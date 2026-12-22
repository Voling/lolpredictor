import gzip
import logging

import psycopg
import pytest

from synergy.config import Settings
from synergy.db.load import load_from_archive
from synergy.db.profiles import build_profiles
from synergy.db.reingest import reingest
from synergy.db.validate import validate
from synergy.ingest import store as store_module
from synergy.ingest.store import MIGRATIONS, Store
from synergy.ingest.synthetic import generate
from synergy.ingest.window import build_windows


@pytest.fixture
def corpus(tmp_path, fresh_database_url):
    settings = Settings(data_dir=tmp_path, database_url=fresh_database_url)
    settings.ensure_dirs()
    generate(matches=5, players=20, duos=2, seed=3, settings=settings)
    return settings


def _run(settings, sql, params=()):
    with psycopg.connect(settings.database_url, autocommit=True) as connection:
        cursor = connection.execute(sql, params)
        return cursor.fetchall() if cursor.description else None


def test_the_fact_tables_carry_the_partition_column_in_their_primary_keys(corpus):
    # given
    sql = (
        "SELECT a.attname FROM pg_index i JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey)"
        " WHERE i.indisprimary AND i.indrelid = %s::regclass"
    )

    # when
    keys = {table: {row[0] for row in _run(corpus, sql, (table,))} for table in ("frames", "events")}

    # then
    assert keys["frames"] == {"match_id", "puuid", "minute", "game_creation"}
    assert keys["events"] == {"match_id", "event_index", "game_creation"}


def test_a_fresh_database_gets_hypertables_when_the_extension_is_there(corpus):
    # given
    if not _run(corpus, "SELECT 1 FROM pg_available_extensions WHERE name = 'timescaledb'"):
        pytest.skip("needs TimescaleDB")

    # when
    tables = _run(corpus, "SELECT hypertable_name, compression_enabled FROM timescaledb_information.hypertables")

    # then
    assert sorted(tables) == [("events", True), ("frames", True)]


@pytest.mark.parametrize("available, level", [(True, logging.WARNING), (False, logging.INFO)])
def test_a_failed_timescale_setup_is_loud_only_where_it_should_have_worked(
    tmp_path, fresh_database_url, monkeypatch, caplog, available, level
):
    # given
    broken = tmp_path / "timescale.sql"
    broken.write_text("SELECT no_such_function();")
    monkeypatch.setattr(store_module, "TIMESCALE", broken)
    monkeypatch.setattr(Store, "_timescale_available", lambda self: available)

    # when
    with caplog.at_level(logging.INFO, logger="synergy.ingest.store"):
        Store(Settings(data_dir=tmp_path, database_url=fresh_database_url)).close()

    # then
    assert [record.levelno for record in caplog.records if "timescale setup skipped" in record.message] == [level]


OLD_PARTS = (
    "ALTER TABLE matches DROP COLUMN end_result, DROP COLUMN source, DROP COLUMN batch",
    "ALTER TABLE players DROP COLUMN rank_checked_at",
    "ALTER TABLE frontier DROP COLUMN attempts, DROP COLUMN checked_at",
    "DROP TABLE batches, player_names, rejected_matches",
)


def test_an_older_database_gains_what_is_missing_and_keeps_its_rows(corpus):
    # given
    _run(corpus, "INSERT INTO frontier (puuid, depth, priority, state) VALUES ('p', 1, 7, 'error')")
    before = _run(corpus, "SELECT (SELECT count(*) FROM matches), (SELECT count(*) FROM frames), (SELECT count(*) FROM events)")
    for statement in OLD_PARTS:
        _run(corpus, statement)

    # when
    for _ in range(2):
        with Store(corpus) as store:
            match = store.load_match(store.match_ids()[0])
            saved = store.save_match(match)

    # then
    after = _run(corpus, "SELECT (SELECT count(*) FROM matches), (SELECT count(*) FROM frames), (SELECT count(*) FROM events)")
    columns = set(_run(corpus, "SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = 'public'"))
    assert saved is True and before == after
    assert set(MIGRATIONS) <= columns
    assert _run(corpus, "SELECT state, priority, attempts FROM frontier") == [("error", 7.0, 0)]
    assert {row[0] for row in _run(corpus, "SELECT source FROM matches")} == {"crawl"}


def test_an_up_to_date_database_is_opened_without_altering_anything(corpus, monkeypatch):
    # given
    monkeypatch.setattr(store_module, "MIGRATIONS", dict.fromkeys(MIGRATIONS, "SELECT no_such_function()"))

    # when
    with Store(corpus) as store:
        found = store.counts()["matches"]

    # then
    assert found == 5


def test_loading_the_archive_skips_games_the_corpus_refuses_and_keeps_going(corpus):
    # given
    with Store(corpus) as store:
        refused, *rest = store.match_ids()
        match = store.load_match(refused)
        match["info"]["gameVersion"] = "3.1.1"
        store_module._write_json_gz(store.match_path(refused), match)
    _run(corpus, "TRUNCATE matches CASCADE")

    # when
    report = load_from_archive(corpus)

    # then
    assert (report["matches"], report["timelines"], report["skipped"]) == (4, 4, 1)
    assert report["counts"]["matches"] == 4 and report["counts"]["timelines"] == 4


def _cut(path):
    path.write_bytes(path.read_bytes()[:200])


def _garble(path):
    path.write_bytes(gzip.compress(b"{not json"))


@pytest.mark.parametrize("damage", [_cut, _garble], ids=["cut short", "not json"])
def test_one_damaged_timeline_costs_only_itself(corpus, damage):
    # given
    with Store(corpus) as store:
        damage(store.timeline_path(store.match_ids()[1]))

    # when
    loaded = load_from_archive(corpus)
    rebuilt = reingest(corpus, workers=1)

    # then
    assert (loaded["matches"], loaded["timelines"], loaded["skipped"]) == (5, 4, 1)
    assert rebuilt["skipped"] == 1 and rebuilt["frames"] > 0


def test_validate_sees_missing_rosters_frames_and_events(corpus):
    # given
    build_windows(corpus, workers=1)
    clean = validate(corpus)
    with Store(corpus) as store:
        rosterless, thin, eventless = store.match_ids()[:3]
    _run(corpus, "UPDATE matches SET game_duration = 1800")
    _run(corpus, "DELETE FROM participations WHERE match_id = %s", (rosterless,))
    _run(
        corpus,
        "DELETE FROM frames WHERE match_id = %s AND puuid IN"
        " (SELECT puuid FROM participations WHERE match_id = %s LIMIT 7)",
        (thin, thin),
    )
    _run(corpus, "DELETE FROM events WHERE match_id = %s", (eventless,))

    # when
    report = validate(corpus)

    # then
    assert not any(clean.values())
    assert report["matches without ten participations"] == 1
    assert report["matches without two teams of five"] == 1
    assert report["player games short of the window in a full length match"] == 7
    assert report["matches with no events"] == 1


def test_validate_accepts_a_game_riot_gave_no_result_for(corpus):
    # given
    _run(corpus, "UPDATE matches SET end_result = NULL WHERE match_id = (SELECT min(match_id) FROM matches)")

    # when
    report = validate(corpus)

    # then
    assert report["matches riot did not complete"] == 0


def test_profiles_hold_only_the_chosen_corpus_and_no_unknown_role(corpus):
    # given
    build_profiles(corpus)
    _run(corpus, "UPDATE participations SET position = 'UNKNOWN'")
    _run(corpus, "UPDATE matches SET source = 'contributed' WHERE match_id <> (SELECT min(match_id) FROM matches)")
    corpus.corpus_batches = "crawl"

    # when
    summary = build_profiles(corpus)

    # then
    assert summary["profiles"] == summary["written"] == 10
    assert _run(corpus, "SELECT DISTINCT main_position FROM player_profiles") == [(None,)]
