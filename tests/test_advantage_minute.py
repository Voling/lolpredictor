import json

import numpy as np
import pandas as pd

from synergy.config import Settings
from synergy.ingest.store import Store
from synergy.ml.gold import assemble_states, objective_prices, store_states
from synergy.ml.serving import target_minute


def test_states_carry_running_objective_counts_from_the_blue_side_and_mirror_for_red():
    # given
    frames = pd.DataFrame(
        [
            {"match_id": "m", "team_id": team, "minute": minute, "gold": gold, "xp": 1000.0, "cs": cs, "seats": 5}
            for minute in (0, 1, 2)
            for team, gold, cs in ((100, 2500.0 + 1000.0 * minute, 10.0 * minute), (200, 2500.0, 0.0))
        ]
    )
    events = pd.DataFrame(
        [
            {"match_id": "m", "team_id": 100, "minute": 1, "type": "ELITE_MONSTER_KILL", "monster_type": "RIFTHERALD", "n": 1},
            {"match_id": "m", "team_id": 200, "minute": 2, "type": "ELITE_MONSTER_KILL", "monster_type": "DRAGON", "n": 1},
            {"match_id": "m", "team_id": 100, "minute": 2, "type": "CHAMPION_KILL", "monster_type": None, "n": 2},
            {"match_id": "m", "team_id": 100, "minute": 2, "type": "ELITE_MONSTER_KILL", "monster_type": "BARON_NASHOR", "n": 1},
        ]
    )
    wins = pd.DataFrame({"match_id": ["m", "m"], "team_id": [100, 200], "win": [True, False]})

    # when
    states = assemble_states(frames, events, wins).set_index(["team_id", "minute"])

    # then
    assert states.loc[(100, 2), "gold_diff"] == 2.0 and states.loc[(100, 2), "cs_diff"] == 20.0
    assert states.loc[(100, 1), "herald_diff"] == 1.0 and states.loc[(100, 2), "herald_diff"] == 1.0
    assert states.loc[(100, 2), "dragon_diff"] == -1.0 and states.loc[(100, 2), "kill_diff"] == 2.0
    assert states.loc[(200, 2), "dragon_diff"] == 1.0 and states.loc[(200, 2), "herald_diff"] == -1.0
    assert states.loc[(100, 2), "win"] == 1 and states.loc[(200, 2), "win"] == 0
    assert "baron_diff" not in states.columns


def test_objective_prices_follow_the_target_minute_and_price_the_herald(tmp_path):
    # given
    settings = Settings(data_dir=tmp_path)
    settings.ensure_dirs()
    weights = {name: 0.0 for name in ("gold_diff", "xp_diff", "cs_diff", "kill_diff", "plate_diff", "turret_diff", "dragon_diff", "grub_diff", "herald_diff")}
    weights.update({f"{name}_x_minute": 0.0 for name in list(weights)})
    weights.update({"gold_diff": 0.2, "gold_diff_x_minute": 0.1, "herald_diff": 0.1, "herald_diff_x_minute": 0.15, "minute": 0.0})
    (settings.processed_dir / "evaluation.json").write_text(json.dumps({"weights": weights, "intercept": 0.0}), encoding="utf-8")

    # when
    at_fifteen = objective_prices(settings, 15)
    at_twenty = objective_prices(settings, 20)

    # then
    assert np.isclose(at_fifteen["RIFTHERALD"], 0.25 / 0.3 * 1000.0)
    assert np.isclose(at_twenty["RIFTHERALD"], (0.1 + 0.15 * 20 / 15) / (0.2 + 0.1 * 20 / 15) * 1000.0)
    assert at_twenty["DRAGON"] == 0.0


def test_served_artifacts_name_their_target_minute():
    # given
    stamped, labelled, bare = {"minute": np.array(20)}, {"units": np.array("gold at 25")}, {}

    # when
    found = [target_minute(stamped), target_minute(labelled), target_minute(bare)]

    # then
    assert found == [20, 25, 15]


def test_a_tower_the_minions_took_still_counts_for_the_side_that_gained_it(tmp_path, fresh_database_url):
    # given
    settings = Settings(data_dir=tmp_path, database_url=fresh_database_url)
    settings.ensure_dirs()
    created = "2026-03-01T00:00:00Z"
    names = [f"p{seat}" for seat in range(10)]
    store = Store(settings)
    with store.conn.cursor() as cursor:
        cursor.execute("INSERT INTO matches (match_id, game_creation) VALUES ('m', %s)", (created,))
        for seat, name in enumerate(names):
            cursor.execute("INSERT INTO players (puuid) VALUES (%s) ON CONFLICT DO NOTHING", (name,))
            cursor.execute("INSERT INTO participations (match_id, puuid, team_id, win) VALUES ('m', %s, %s, %s)", (name, 100 if seat < 5 else 200, seat < 5))
            for minute in (0, 1, 2):
                cursor.execute(
                    "INSERT INTO frames (match_id, game_creation, puuid, minute, total_gold, xp, minions, jungle_minions) VALUES ('m', %s, %s, %s, 500, 0, 0, 0)",
                    (created, name, minute),
                )
        events = (("BUILDING_KILL", None, 981, 10441), ("BUILDING_KILL", None, 13866, 4505), ("BUILDING_KILL", None, 11134, 11207), ("CHAMPION_KILL", None, 7000, 7000))
        for index, (kind, actor, x, y) in enumerate(events):
            cursor.execute(
                "INSERT INTO events (match_id, game_creation, event_index, minute, type, actor, x, y) VALUES ('m', %s, %s, 1, %s, %s, %s, %s)",
                (created, index, kind, actor, x, y),
            )
    store.conn.commit()
    store.close()

    # when
    states = store_states(settings, 2).set_index(["team_id", "minute"])

    # then
    assert states.loc[(100, 2), "turret_diff"] == 1.0 and states.loc[(200, 2), "turret_diff"] == -1.0
    assert states.loc[(100, 0), "turret_diff"] == 0.0 and states.loc[(100, 2), "kill_diff"] == 0.0
