import numpy as np
import pandas as pd

from synergy.config import Settings
from synergy.features.orphans import JUNGLE_COLUMNS, OBJECTIVE_COLUMNS, RESPONSE_COLUMNS, WARD_COLUMNS, build_orphan_features, load_orphan_features


def _write(settings, name, rows, columns):
    pd.DataFrame(rows, columns=["match_id", "puuid", *columns]).to_parquet(settings.processed_dir / f"{name}.parquet", index=False)


def test_no_wards_reads_as_zero_and_no_gank_as_the_whole_window(tmp_path):
    # given
    settings = Settings(data_dir=tmp_path)
    settings.ensure_dirs()
    matches = [f"m{index}" for index in range(4)]
    _write(settings, "participations", [["m0", "a", 0.0], ["m1", "a", 0.2], ["m2", "a", 0.0], ["m3", "a", np.nan]], ["e_wards_pm"])
    _write(settings, "wards", [["m1", "a", 1.0, 0.0, 0.0, 0.0, 0.0]] * 3, WARD_COLUMNS)
    _write(settings, "objectives", [], OBJECTIVE_COLUMNS)
    _write(settings, "event_responses", [], RESPONSE_COLUMNS)
    _write(settings, "jungle_openings", [["m0", "a", np.nan, 4.0, 10.0, 20.0, True], ["m1", "a", 9.0, np.nan, 10.0, 20.0, True]], JUNGLE_COLUMNS)

    # when
    build_orphan_features(settings)
    table = load_orphan_features(settings).set_index("match_id").loc[matches]

    # then
    assert table["o_ward_rate"].tolist() == [1.5, 0.0, 1.5, 1.0]
    assert table["o_ward_in_enemy_jungle"].iloc[0] == 1.0 and np.isnan(table["o_ward_in_enemy_jungle"].iloc[1])
    assert table["o_jgl_first_invade_minute"].tolist()[:3] == [9.0, 15.0, 12.0]
    assert table["o_jgl_first_gank_minute"].tolist()[:3] == [15.0, 4.0, 9.5]
