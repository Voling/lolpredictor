import gzip
import json
import logging

from synergy.config import Settings
from synergy.ingest.store import Store
from synergy.ingest.window import build_windows, read_window
from tests.test_features import build_match, build_timeline


def test_a_corrupt_timeline_costs_only_itself(tmp_path, fresh_database_url, caplog):
    # given
    settings = Settings(data_dir=tmp_path, database_url=fresh_database_url)
    settings.ensure_dirs()
    whole = gzip.compress(json.dumps(build_timeline()).encode("utf-8"))
    files = {
        "NA1_1": b"not gzip", "NA1_2": whole[: len(whole) // 2], "NA1_3": gzip.compress(b"{cut"),
        "NA1_4": whole[:20] + b"\xff" * 40 + whole[60:], "NA1_5": whole,
    }
    with Store(settings) as store:
        for match_id, content in files.items():
            match = build_match()
            match["metadata"]["matchId"] = match_id
            store.save_match(match)
            (settings.timeline_dir / f"{match_id}.json.gz").write_bytes(content)

    # when
    with caplog.at_level(logging.WARNING, logger="synergy.ingest.window"):
        report = build_windows(settings, workers=1)
        with Store(settings) as store:
            later = [read_window(store, match_id) is not None for match_id in files]

    # then
    assert report["windows"] == 1 and report["skipped"] == 4
    assert later == [False] * 4 + [True]
    assert all(any(match_id in message for message in caplog.messages) for match_id in list(files)[:4])
