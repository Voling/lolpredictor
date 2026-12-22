import numpy as np
import pandas as pd
import pytest

from synergy.config import Settings
from synergy.features.outsider import average_percentile, corpus_quantiles, percentile


@pytest.fixture
def quantiles(tmp_path) -> dict:
    settings = Settings(data_dir=tmp_path, redis_url="disabled", min_profile_games=3)
    settings.ensure_dirs()
    rng = np.random.default_rng(0)
    rows = []
    for position, centre in (("TOP", 1.0), ("UTILITY", 5.0)):
        for player in range(200):
            for game in range(10):
                rows.append({
                    "match_id": f"{position}{player}_{game}", "puuid": f"{position}{player}", "position": position,
                    "e_wards_pm": centre + (player - 99.5) / 200.0 + rng.normal(0.0, 3.0), "e_control_wards_pm": float(player >= 100),
                })
    rows.extend({"match_id": f"once{index}", "puuid": f"once{index}", "position": "TOP", "e_wards_pm": 900.0, "e_control_wards_pm": 0.0} for index in range(50))
    pd.DataFrame(rows).to_parquet(settings.processed_dir / "participations.parquet", index=False)
    return corpus_quantiles(settings, refresh=True)


def test_an_average_is_ranked_among_averages_of_the_same_position(quantiles):
    # given
    average = 5.0 + 1.5

    # when
    ranks = {position: percentile(quantiles, position, "e_wards_pm", average) for position in ("TOP", "UTILITY")}

    # then
    assert ranks["TOP"] == 100.0 and 88.0 < ranks["UTILITY"] < 99.5
    assert quantiles["players"] == 400 and quantiles["rows"] == 4050


def test_a_value_shared_by_half_the_players_ranks_in_the_middle_of_them(quantiles):
    assert percentile(quantiles, "TOP", "e_control_wards_pm", 0.0) == pytest.approx(25.0, abs=0.5)
    assert percentile(quantiles, "TOP", "e_control_wards_pm", 1.0) == pytest.approx(75.0, abs=0.5)


def test_a_player_of_two_positions_is_ranked_in_each_by_the_games_played_there(quantiles):
    # given
    games = pd.DataFrame({"position": ["TOP"] * 3 + ["UTILITY", ""], "e_control_wards_pm": [0.0, 0.0, 0.0, 1.0, 1.0], "e_wards_pm": [np.nan] * 5})

    # when
    rank = average_percentile(quantiles, games, "e_control_wards_pm")

    # then
    assert rank == pytest.approx((25.0 * 3 + 75.0) / 4, abs=0.5)
    assert average_percentile(quantiles, games, "e_wards_pm") is None
