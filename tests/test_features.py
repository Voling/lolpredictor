import pytest

from synergy.config import get_settings
from synergy.features.early import EARLY_FEATURE_COLUMNS, early_rows
from synergy.features.match import match_duration_minutes, participant_rows
from synergy.features.timeline import EARLY_MINUTES, PAIR_TIMELINE_COLUMNS, VISION_WARDS, pair_rows
from synergy.ingest.window import truncate_timeline

ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
BLUE_JUNGLE = (5200, 8200)
RED_JUNGLE = (10500, 7000)
MID = (7500, 7500)


def build_match(duration: int = 1800) -> dict:
    participants = [
        {
            "participantId": index + 1,
            "puuid": f"p{index}",
            "teamId": 100 if index < 5 else 200,
            "teamPosition": ROLES[index % 5],
            "championId": 1,
            "championName": "Annie" if index < 5 else "Ashe",
            "win": index < 5,
            "gameEndedInSurrender": False,
        }
        for index in range(10)
    ]
    return {
        "metadata": {"matchId": "NA1_1", "participants": [f"p{i}" for i in range(10)]},
        "info": {
            "gameCreation": 1735689600000,
            "gameDuration": duration,
            "gameVersion": "16.16.1.1",
            "queueId": 420,
            "participants": participants,
        },
    }


def build_timeline(minutes: int = 25, blue_top_position=MID, events=None) -> dict:
    frames = []
    for minute in range(minutes):
        participant_frames = {}
        for index in range(10):
            position = blue_top_position if index == 0 else (MID if index < 5 else RED_JUNGLE)
            participant_frames[str(index + 1)] = {
                "participantId": index + 1,
                "totalGold": 500 * minute,
                "xp": 300 * minute,
                "minionsKilled": 6 * minute,
                "jungleMinionsKilled": 4 * minute if index % 5 == 1 else 0,
                "level": 1 + minute // 2,
                "position": {"x": position[0], "y": position[1]},
                "damageStats": {
                    "totalDamageDoneToChampions": 400 * minute,
                    "totalDamageTaken": 300 * minute,
                },
            }
        frames.append(
            {
                "timestamp": minute * 60000,
                "participantFrames": participant_frames,
                "events": [event for event in (events or []) if event["timestamp"] // 60000 == minute],
            }
        )
    return {
        "metadata": {"matchId": "NA1_1", "participants": [f"p{i}" for i in range(10)]},
        "info": {
            "frameInterval": 60000,
            "participants": [{"participantId": i + 1, "puuid": f"p{i}"} for i in range(10)],
            "frames": frames,
        },
    }


def test_duration_accepts_seconds_and_milliseconds():
    assert match_duration_minutes({"gameDuration": 1800}) == pytest.approx(30.0)
    assert match_duration_minutes({"gameDuration": 1800000}) == pytest.approx(30.0)
    assert match_duration_minutes({"gameDuration": 0}) == 1.0


def test_participant_rows_carry_match_metadata_only():
    rows = participant_rows(build_match())
    assert len(rows) == 10
    assert rows[0]["position"] == "TOP"
    assert rows[0]["patch"] == "16.16"
    assert rows[0]["win"] == 1
    assert rows[5]["win"] == 0
    assert not any(key.startswith("e_") for key in rows[0])


def test_truncate_keeps_only_the_first_window():
    events = [
        {"type": "WARD_PLACED", "timestamp": 60000, "creatorId": 1, "wardType": "SIGHT_WARD"},
        {"type": "WARD_PLACED", "timestamp": 1200000, "creatorId": 1, "wardType": "SIGHT_WARD"},
    ]
    truncated = truncate_timeline(build_timeline(25, events=events), minutes=15)
    frames = truncated["info"]["frames"]
    assert len(frames) == 16
    assert max(frame["timestamp"] for frame in frames) == 15 * 60000
    kept = [event for frame in frames for event in frame["events"]]
    assert len(kept) == 1
    assert truncated["info"]["windowMinutes"] == 15


def test_truncate_drops_late_events_inside_a_kept_frame():
    late = {"type": "WARD_PLACED", "timestamp": 15 * 60000 + 5000, "creatorId": 1, "wardType": "SIGHT_WARD"}
    timeline = build_timeline(25)
    timeline["info"]["frames"][15]["events"].append(late)
    truncated = truncate_timeline(timeline, minutes=15)
    assert all(not frame["events"] for frame in truncated["info"]["frames"])


def test_early_rows_cover_every_participant_and_are_finite():
    rows = early_rows(build_match(), build_timeline())
    assert len(rows) == 10
    for row in rows:
        for column in EARLY_FEATURE_COLUMNS:
            assert column in row
            assert row[column] == row[column]


def test_enemy_jungle_presence_is_measured_from_the_players_own_side():
    rows = {row["puuid"]: row for row in early_rows(build_match(), build_timeline(blue_top_position=RED_JUNGLE))}
    assert rows["p0"]["e_enemy_jungle_share"] > 0.9
    assert rows["p5"]["e_enemy_jungle_share"] == 0.0
    assert rows["p5"]["e_own_jungle_share"] > 0.9


def test_invade_camp_credit_needs_both_position_and_jungle_farm():
    laner = {row["puuid"]: row for row in early_rows(build_match(), build_timeline(blue_top_position=RED_JUNGLE))}
    assert laner["p0"]["e_invade_cs_share"] == 0.0


def test_trade_ratio_uses_damage_given_over_the_exchange():
    rows = {row["puuid"]: row for row in early_rows(build_match(), build_timeline())}
    assert rows["p0"]["e_trade_ratio"] == pytest.approx(400 / 700, abs=1e-6)


def test_ward_features_count_vision_wards_only():
    events = [
        {"type": "WARD_PLACED", "timestamp": 60000, "creatorId": 1, "wardType": "YELLOW_TRINKET"},
        {"type": "WARD_PLACED", "timestamp": 61000, "creatorId": 1, "wardType": "CONTROL_WARD"},
        {"type": "WARD_PLACED", "timestamp": 62000, "creatorId": 1, "wardType": "TEEMO_MUSHROOM"},
        {"type": "WARD_PLACED", "timestamp": 63000, "creatorId": 1, "wardType": "UNDEFINED"},
    ]
    rows = {row["puuid"]: row for row in early_rows(build_match(), build_timeline(events=events))}
    assert rows["p0"]["e_wards_pm"] == pytest.approx(2 / EARLY_MINUTES)
    assert rows["p0"]["e_control_wards_pm"] == pytest.approx(1 / EARLY_MINUTES)
    assert "TEEMO_MUSHROOM" not in VISION_WARDS
    assert "UNDEFINED" not in VISION_WARDS


def test_first_back_is_the_first_purchase_after_the_start():
    events = [
        {"type": "ITEM_PURCHASED", "timestamp": 1000, "participantId": 1, "itemId": 1055},
        {"type": "ITEM_PURCHASED", "timestamp": 240000, "participantId": 1, "itemId": 3006},
        {"type": "ITEM_PURCHASED", "timestamp": 240500, "participantId": 1, "itemId": 3006},
    ]
    rows = {row["puuid"]: row for row in early_rows(build_match(), build_timeline(events=events))}
    assert rows["p0"]["e_first_back_minute"] == pytest.approx(4.0)
    assert "e_purchases" not in rows["p0"]


def test_pair_rows_are_capped_at_the_early_window():
    rows = pair_rows(build_match(), build_timeline(40))
    assert len(rows) == 20
    for row in rows:
        for column in PAIR_TIMELINE_COLUMNS:
            assert column in row
        assert 0.0 <= row["pair_close_share"] <= 1.0
    assert EARLY_MINUTES == get_settings().feature_minutes


def test_bot_lane_pairs_stand_closer_than_cross_map_pairs(corpus_settings):
    from synergy.ingest.store import Store

    lane, split = [], []
    with Store(corpus_settings) as store:
        for match_id in store.match_ids()[:10]:
            match = store.load_match(match_id)
            window = store.load_window(match_id)
            roles = {p["puuid"]: p["teamPosition"] for p in match["info"]["participants"]}
            for row in pair_rows(match, window):
                pairing = {roles[row["puuid_a"]], roles[row["puuid_b"]]}
                if pairing == {"BOTTOM", "UTILITY"}:
                    lane.append(row["pair_lane_distance"])
                elif pairing == {"TOP", "BOTTOM"}:
                    split.append(row["pair_lane_distance"])
    assert sum(lane) / len(lane) < sum(split) / len(split)


def test_position_at_snaps_to_the_nearest_frame_not_a_midpoint():
    from synergy.features.timeline import ParsedTimeline

    parsed = ParsedTimeline(build_match(), build_timeline())
    pid = next(iter(parsed.pid_to_puuid))
    track = parsed.positions[pid]
    assert parsed.position_at(pid, 4.0) == track[4]
    assert parsed.position_at(pid, 4.4) == track[4]
    assert parsed.position_at(pid, 4.6) == track[5]
    assert parsed.position_at(pid, 900.0) == track[-1]


def test_wave_state_ignores_jungle_camps_and_dead_minutes():
    from synergy.features.timeline import ParsedTimeline
    from synergy.features.wave import NEUTRAL, OFF_LANE, PUSH, wave_states

    events = [{"type": "CHAMPION_KILL", "timestamp": 6 * 60000 - 1000, "killerId": 8, "victimId": 3, "assistingParticipantIds": [], "position": {"x": 7500, "y": 7500}}]
    timeline = build_timeline(events=events)
    for minute, frame in enumerate(timeline["info"]["frames"]):
        frame["participantFrames"]["4"].update(position={"x": 13300, "y": 4000}, minionsKilled=0, jungleMinionsKilled=6 * minute)
        frame["participantFrames"]["3"].update(position={"x": 8500, "y": 8500})
    parsed = ParsedTimeline(build_match(), timeline)

    states = {pid: wave_states(parsed, pid, 15) for pid in (3, 4)}
    dead = [minute for minute in range(16) if not parsed.alive_at(3, float(minute))]

    assert dead and all(states[3][minute] == OFF_LANE for minute in dead)
    assert PUSH in states[3] and set(states[4]) == {NEUTRAL}


def test_the_last_minute_survives_a_frame_stamped_just_past_it():
    # given
    timeline = build_timeline(25)
    for minute, frame in enumerate(timeline["info"]["frames"]):
        frame["timestamp"] = minute * 60000 + minute * 40
    late = {"type": "WARD_PLACED", "timestamp": 15 * 60000 + 300, "creatorId": 1, "wardType": "SIGHT_WARD"}
    timeline["info"]["frames"][15]["events"].append(late)

    # when
    frames = truncate_timeline(timeline, minutes=15)["info"]["frames"]

    # then
    assert len(frames) == 16 and frames[-1]["timestamp"] == 900600
    assert not any(frame["events"] for frame in frames)


def test_a_game_that_ends_just_past_the_window_keeps_sixteen_frames():
    # given
    timeline = build_timeline(17)
    timeline["info"]["frames"][16]["timestamp"] = 15 * 60000 + 20000

    # when
    frames = truncate_timeline(timeline, minutes=15)["info"]["frames"]

    # then
    assert [frame["timestamp"] // 60000 for frame in frames] == list(range(16))


def test_both_teams_measure_lane_progress_from_the_same_middle():
    from synergy.features.propensity import TURRETS
    from synergy.features.wave import lane_progress

    # given
    pairs = [(3, 3), (2, 2), (0, 4), (4, 0)]

    # when
    gaps = [abs(lane_progress(*TURRETS[100][blue], 100) - lane_progress(*TURRETS[200][red], 200)) for blue, red in pairs]

    # then
    assert max(gaps) < 0.01


def test_a_tower_a_minion_wave_took_is_credited_to_the_team_that_did_not_own_it():
    # given
    from synergy.features.advantage import state_rows
    from synergy.features.events import event_response_rows

    spot = {"x": 8955, "y": 8510}
    events = [
        {"type": "BUILDING_KILL", "timestamp": 9 * 60000, "killerId": 0, "teamId": 200, "position": spot},
        {"type": "TURRET_PLATE_DESTROYED", "timestamp": 8 * 60000, "killerId": 0, "teamId": 200, "position": spot},
        {"type": "ELITE_MONSTER_KILL", "timestamp": 7 * 60000, "killerId": 0, "killerTeamId": 200, "monsterType": "DRAGON", "position": spot},
        {"type": "CHAMPION_KILL", "timestamp": 6 * 60000, "killerId": 0, "victimId": 6, "position": spot},
    ]
    match, timeline = build_match(), build_timeline(events=events)

    # when
    blue = [row for row in state_rows(match, timeline) if row["team_id"] == 100][10]
    ours = {(row["trigger"], row["team_id"]): row["ours"] for row in event_response_rows(match, timeline)}

    # then
    assert blue["turret_diff"] == 1.0 and blue["plate_diff"] == 1.0 and blue["dragon_diff"] == -1.0 and blue["kill_diff"] == 0.0
    assert all(ours[kind, 100] == 1 and ours[kind, 200] == 0 for kind in ("building", "plate", "kill"))
    assert ours["objective", 100] == 0 and ours["objective", 200] == 1


def test_the_first_gank_and_invade_are_found_after_the_opening_and_missing_when_they_never_happen():
    # given
    from synergy.features.jungle import jungle_openings
    from tests.test_propensity import timeline_with_tracks

    own, lane = [BLUE_JUNGLE] * 8, (1500, 6000)
    tracks = {2: [*own, lane, BLUE_JUNGLE, BLUE_JUNGLE, RED_JUNGLE], 6: [lane], 7: [RED_JUNGLE]}

    # when
    rows = {row["puuid"]: row for row in jungle_openings(build_match(), timeline_with_tracks(tracks))}

    # then
    assert rows["p1"]["first_gank_minute"] == 8.0 and rows["p1"]["first_invade_minute"] == 11.0
    assert rows["p1"]["opening"] == "full_clear"
    assert rows["p6"]["first_gank_minute"] != rows["p6"]["first_gank_minute"]
    assert rows["p6"]["first_invade_minute"] != rows["p6"]["first_invade_minute"]
