from synergy.features.excursion import EXCURSION_COLUMNS, excursion_rows
from tests.test_features import build_match, build_timeline


def test_every_participant_gets_a_row_with_every_column():
    rows = excursion_rows(build_match(), build_timeline())
    assert len(rows) == 10
    for row in rows:
        for column in EXCURSION_COLUMNS:
            assert column in row
            assert row[column] == row[column]


def test_shares_stay_within_bounds():
    for row in excursion_rows(build_match(), build_timeline()):
        for column in ("x_hidden_share", "x_return_share", "x_position_doubt"):
            assert 0.0 <= row[column] <= 1.0


def test_a_short_game_produces_nothing():
    timeline = build_timeline(4)
    assert excursion_rows(build_match(), timeline) == []


def test_one_shop_trip_counts_once_however_many_items_are_bought():
    bought = [(1, 5.0), (1, 5.1), (1, 5.4), (1, 9.5), (2, 5.2)]
    events = [{"type": "ITEM_PURCHASED", "timestamp": int(minute * 60000), "participantId": pid, "itemId": 1055} for pid, minute in bought]
    rows = {row["puuid"]: row for row in excursion_rows(build_match(), build_timeline(events=events))}
    assert [rows[puuid]["x_base_visits"] for puuid in ("p0", "p1", "p2")] == [2.0, 1.0, 0.0]


def test_a_players_own_death_still_counts_as_a_position_they_occupied():
    from synergy.features.timeline import ParsedTimeline

    kill = {"type": "CHAMPION_KILL", "timestamp": 390000, "killerId": 6, "victimId": 1, "assistingParticipantIds": [], "position": {"x": 1500, "y": 13000}}
    parsed = ParsedTimeline(build_match(), build_timeline(events=[kill]))
    assert [start for start, _ in parsed.deaths[1]] == [6.5]
    assert not parsed.alive_at(1, 6.5)
    assert (6.5, 1500.0, 13000.0) in [anchor[:3] for anchor in parsed.anchors[1]]
