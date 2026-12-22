import json

import numpy as np
import pytest

from synergy.deep import stream
from synergy.deep.stream import SPAN, build_stream, calibrate_sigma, frame_tracks, seat_table
from synergy.features import build
from synergy.features.posterior import SIGMA_FILE
from synergy.ingest.store import Store


def test_the_farm_track_is_the_lane_farm_even_for_a_jungler(corpus_settings):
    # given
    with Store(corpus_settings) as store:
        match_id = store.corpus_ids()[0]
        window = store.load_window(match_id)
    who = {entry["participantId"]: entry["puuid"] for entry in window["info"]["participants"]}
    seats = seat_table(corpus_settings, [match_id])

    # when
    farm = frame_tracks(corpus_settings, [match_id], seats)[match_id]["cs"]

    # then
    frames = window["info"]["frames"][:SPAN]
    camps = 0
    for minute, frame in enumerate(frames):
        for payload in frame["participantFrames"].values():
            seat = seats[match_id]["puuid"].index(who[int(payload["participantId"])])
            assert farm[seat, minute] == payload["minionsKilled"]
            camps += payload["jungleMinionsKilled"]
    assert camps > 0


def test_the_position_spread_is_calibrated_on_the_corpus_before_wards_are_read(corpus_settings, tmp_path, monkeypatch):
    # given
    from dataclasses import replace

    settings = replace(corpus_settings, data_dir=tmp_path)
    settings.ensure_dirs()
    (settings.model_dir / SIGMA_FILE).write_text(json.dumps({"sigma": {}}), encoding="utf-8")
    found = []

    def extract(settings, match_ids, shard):
        found.append(json.loads((settings.model_dir / SIGMA_FILE).read_text(encoding="utf-8")))
        raise KeyboardInterrupt

    monkeypatch.setattr(build, "_extract", extract)

    # when
    with pytest.raises(KeyboardInterrupt):
        build.build_tables(settings, workers=1)

    # then
    assert found[0]["matches"] == 60


def test_a_limited_stream_still_calibrates_on_the_whole_corpus(corpus_settings, tmp_path):
    # given
    from dataclasses import replace

    settings = replace(corpus_settings, data_dir=tmp_path)
    settings.ensure_dirs()

    # when
    build_stream(settings, limit=3)

    # then
    assert json.loads((settings.model_dir / SIGMA_FILE).read_text(encoding="utf-8"))["matches"] == 60


def test_calibration_reads_deaths_at_the_level_the_player_had(corpus_settings, tmp_path, monkeypatch):
    # given
    from dataclasses import replace

    settings = replace(corpus_settings, data_dir=tmp_path)
    levels = []
    original = stream.anchor_points

    def recorded(events, seat_of, blue_of):
        levels.extend(event[-1] for event in events if event[3])
        return original(events, seat_of, blue_of)

    monkeypatch.setattr(stream, "anchor_points", recorded)

    # when
    calibrate_sigma(settings)

    # then
    assert len(levels) > 0 and np.max(levels) > 1
