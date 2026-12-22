from pathlib import Path

import numpy as np
import pandas as pd

from synergy.features.cells import SeatIndex
from synergy.features.posterior import DEFAULT_TABLE, bridge_at, progress_moments
from synergy.features.regions import MIDLINE
from synergy.features.priority import (
    OUTCOMES,
    PRIORITY_COLUMNS,
    SITUATIONS,
    TICKS,
    band_weights,
    gather_counts,
    lane_counts,
    lane_priority,
    save_counts,
    track_frame,
)


def test_priority_goes_to_the_side_whose_lane_front_sits_on_the_enemy_half():
    # given
    ones = np.ones(2)
    front_deep = np.array([1.25, 0.75])

    # when
    blue_prio, blue_gap = lane_priority(front_deep, ones * 0.0, ones, front_deep, ones * 0.0, ones, blue=True)
    red_prio, red_gap = lane_priority(front_deep, ones * 0.0, ones, front_deep, ones * 0.0, ones, blue=False)

    # then
    assert blue_prio.tolist() == [1.0, 0.0] and red_prio.tolist() == [0.0, 1.0]
    assert np.allclose(blue_gap, [0.25, -0.25]) and np.allclose(red_gap, [-0.25, 0.25])


def test_an_empty_enemy_lane_hands_priority_to_whoever_is_there():
    # given
    u = np.array([0.9])
    nobody = np.array([0.0])
    somebody = np.array([1.0])

    # when
    held, _ = lane_priority(u, np.zeros(1), somebody, u, np.zeros(1), nobody, blue=True)
    absent, _ = lane_priority(u, np.zeros(1), nobody, u, np.zeros(1), somebody, blue=True)

    # then
    assert held.tolist() == [1.0] and absent.tolist() == [0.0]


def test_uncertain_fronts_give_a_probability_rather_than_a_verdict():
    # given
    u = np.array([1.0])
    wide = np.array([0.01])

    # when
    prio, _ = lane_priority(u, wide, np.ones(1), u, wide, np.ones(1), blue=True)

    # then
    assert np.isclose(prio[0], 0.5, atol=1e-6)


def test_progress_moments_follow_the_mixture_and_flag_the_unknown():
    # given
    points = np.array([[0.0, 3000.0, 3000.0], [1.0, 9000.0, 9000.0]])

    # when
    mean, var, known = progress_moments(bridge_at(points, np.array([0.0, 0.5, 1.0]), DEFAULT_TABLE))
    _, _, empty = progress_moments(bridge_at(np.zeros((0, 3)), np.array([0.5]), DEFAULT_TABLE))

    # then
    assert np.allclose(mean, np.array([6000.0, 12000.0, 18000.0]) / MIDLINE)
    assert var[0] == 0.0 and var[2] == 0.0 and var[1] > 0.0
    assert known.all() and not empty.any()


def test_band_weights_are_one_hot_when_certain_and_spread_when_not():
    # given
    mean = np.array([1.0, 1.0, 0.5])
    var = np.array([0.0, 0.05**2, 0.0])

    # when
    weights = band_weights(mean, var)

    # then
    assert weights.shape == (3, 5)
    assert weights[0].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0]
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert 0.5 < weights[1, 2] < 1.0 and weights[1, 1] > 0 and weights[1, 3] > 0
    assert weights[2, 0] == 1.0


def test_lane_counts_spread_a_laners_ticks_over_the_joint_cells_and_sum_to_the_tick_count():
    # given
    ticks = len(TICKS)
    seat = {
        "u_mean": np.full((10, ticks), 1.1), "u_var": np.zeros((10, ticks)),
        "in_lane": np.zeros((10, ticks)), "alive": np.ones((10, ticks), bool), "farmed": np.zeros((10, ticks)),
    }
    seat["in_lane"][0] = 0.8
    seat["farmed"][0] = 6.0
    lane = {"opp_u": np.full((10, ticks), 0.9), "opp_var": np.zeros((10, ticks)), "opp_presence": np.ones((10, ticks))}
    roles = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"] * 2
    blue_of = [1] * 5 + [0] * 5

    # when
    counts = lane_counts(seat, lane, blue_of, roles, np.zeros(ticks, bool))
    top = counts[0, SITUATIONS.index("all")]

    # then
    assert counts.shape == (10, len(SITUATIONS), len(OUTCOMES))
    assert np.isclose(top.sum(), ticks)
    assert np.isclose(top[OUTCOMES.index("theirs_own_farm")], 0.8 * ticks)
    assert np.isclose(top[OUTCOMES.index("off_lane")], 0.2 * ticks)
    assert counts[0, SITUATIONS.index("pre_objective")].sum() == 0.0 and counts[1].sum() == 0.0
    assert len(PRIORITY_COLUMNS) == len(SITUATIONS) * len(OUTCOMES) == 124


def test_the_track_runs_seat_by_seat_then_tick_by_tick_and_leaves_unknown_priority_missing():
    # given
    ticks = len(TICKS)
    rng = np.random.default_rng(2)
    smoothed = {
        "u_mean": rng.random((10, ticks)), "u_var": rng.random((10, ticks)), "in_lane": rng.random((10, ticks)),
        "alive": rng.random((10, ticks)) > 0.2, "push": rng.random((10, ticks)), "defensive": rng.random((10, ticks)),
        "region": rng.integers(0, 20, (10, ticks)).astype(np.int8), "region_p": rng.random((10, ticks)).astype(np.float16),
    }
    lane = {"prio": np.where(rng.random((10, ticks)) > 0.5, rng.random((10, ticks)), np.nan)}
    filtered = {"prio": np.full((10, ticks), np.nan)}
    match = {"match_id": "m", "puuid": [f"p{seat}" for seat in range(10)]}

    # when
    track = track_frame(match, smoothed, lane, filtered)

    # then
    assert len(track) == 10 * ticks
    assert track["puuid"].iloc[ticks] == "p1" and track["tick"].iloc[ticks + 1] == TICKS[1]
    assert track["region"].iloc[5] == int(smoothed["region"][0, 5]) - 1
    assert track["prio"].isna().tolist() == np.isnan(lane["prio"]).ravel().tolist()
    assert track["prio_filtered"].isna().all()
    assert track.dtypes.astype(str).tolist() == ["object", "object", "float64", "int64"] + ["float64"] * 8 + ["bool"]


def test_shard_counts_land_on_their_seats_in_the_disk_buffer_and_seats_without_counts_stay_zero(tmp_path):
    # given
    shape = (10, len(SITUATIONS), len(OUTCOMES))
    first, second = np.zeros(shape), np.zeros(shape)
    first[0], second[3] = 1.0, 2.0
    paths = [
        Path(save_counts(tmp_path / "a.npz", ["m1"], [[f"p{seat}" for seat in range(10)]], [first])),
        Path(save_counts(tmp_path / "b.npz", ["m2"], [[f"q{seat}" for seat in range(10)]], [second])),
    ]
    seats = pd.DataFrame(
        {
            "match_id": ["m1"] * 10 + ["m2"] * 10 + ["m3"],
            "puuid": [f"p{seat}" for seat in range(10)] + [f"q{seat}" for seat in range(10)] + ["r0"],
            "position": ["TOP"] * 21,
        }
    )
    index = SeatIndex(seats)

    # when
    counts = gather_counts(paths, index, tmp_path / "buffers" / "counts.npy")

    # then
    assert counts.shape == (21, len(SITUATIONS), len(OUTCOMES))
    assert (counts[index.rows(["m1"], ["p0"])[0]] == 1.0).all()
    assert (counts[index.rows(["m2"], ["q3"])[0]] == 2.0).all()
    assert counts[index.rows(["m3"], ["r0"])[0]].sum() == 0.0
    assert np.asarray(counts).sum() == first.sum() + second.sum()


def test_the_farm_behind_a_moment_is_the_farm_of_the_minute_it_falls_in():
    # given
    from synergy.deep.stream import SEATS, SPAN, minute_farm
    from synergy.features.priority import TICKS, _seat_pass

    cs = np.zeros((SEATS, SPAN))
    cs[0, 6:] = 9.0
    points = [np.array([[float(minute), 2000.0, 12500.0, 0.0] for minute in range(SPAN)])] * SEATS
    roles = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"] * 2
    sigma = {role: DEFAULT_TABLE for role in roles}

    # when
    farmed = {
        filtered: _seat_pass(points, [[]] * SEATS, {"cs": cs}, [1] * 5 + [0] * 5, roles, sigma, filtered)["farmed"][0]
        for filtered in (False, True)
    }

    # then
    minute = TICKS.astype(int)
    assert set(minute[farmed[False] == 9.0]) == {5} and set(minute[farmed[True] == 9.0]) == {6}
    assert minute_farm(np.array([0.0, 5.0, 12.0, 14.0]), np.array([-1, 0, 1, 2, 3])).tolist() == [0.0, 5.0, 7.0, 2.0, 2.0]


def test_lane_state_shrinkage_is_saved_in_the_units_its_counts_are_in(corpus_settings, tables, tmp_path):
    # given
    import shutil
    from dataclasses import replace

    from synergy.features.cells import exposure_kappas
    from synergy.features.fits import PRIORITY_FIT, fit_priority_from_buffer, load_cells
    from synergy.features.priority import COUNTS, TICK_UNIT, build_priority

    settings = replace(corpus_settings, data_dir=tmp_path)
    settings.ensure_dirs()
    shutil.copy2(corpus_settings.processed_dir / "participations.parquet", settings.processed_dir)

    # when
    build_priority(settings)
    built = load_cells(settings.model_dir / PRIORITY_FIT)["kappa"]
    fit_priority_from_buffer(settings)
    again = load_cells(settings.model_dir / PRIORITY_FIT)["kappa"]

    # then
    seats = pd.read_parquet(settings.processed_dir / "participations.parquet", columns=["match_id", "puuid", "position"])
    counts = np.load(settings.processed_dir / "buffers" / COUNTS)
    expected = exposure_kappas(counts, SeatIndex(seats), TICK_UNIT)
    assert np.allclose(built, expected) and np.allclose(again, expected) and expected[0] > expected[1]
