import numpy as np
import pandas as pd

from synergy.config import Settings
from synergy.ml import interaction
from synergy.ml.interaction import (
    TEAM_PAIRS,
    TEAM_SIZE,
    _across,
    _crossed,
    _dense,
    _dense_across,
    _selves,
    fully_seated,
    shuffle_seats,
    sides,
    standardise,
)


def test_cross_term_equals_the_explicit_sum_over_pairs_through_the_dense_matrix():
    # given
    rng = np.random.default_rng(0)
    team = rng.normal(size=(3, TEAM_SIZE, 4)).astype(np.float32)
    loading = rng.normal(size=(2, 4)).astype(np.float32)
    weight = rng.normal(size=2).astype(np.float32)
    matrix = np.asarray(_dense({"c_loading": loading, "c_weight": weight}, "c"))

    # when
    closed = np.asarray(_crossed(team, (loading, weight), 4))

    # then
    explicit = np.zeros(3)
    for row in range(3):
        for a in range(TEAM_SIZE):
            for b in range(a + 1, TEAM_SIZE):
                explicit[row] += team[row, a] @ matrix @ team[row, b]
    assert np.allclose(closed, explicit / (TEAM_PAIRS * 4), atol=1e-4)


def test_the_across_term_sums_every_cross_team_pair_and_flips_when_the_sides_swap():
    # given
    rng = np.random.default_rng(4)
    blue = rng.normal(size=(3, TEAM_SIZE, 4)).astype(np.float32)
    red = rng.normal(size=(3, TEAM_SIZE, 4)).astype(np.float32)
    drawn = {
        "a_first": rng.normal(size=(2, 4)).astype(np.float32),
        "a_second": rng.normal(size=(2, 4)).astype(np.float32),
        "a_weight": rng.normal(size=2).astype(np.float32),
    }
    factor = (drawn["a_first"], drawn["a_second"], drawn["a_weight"])
    matrix = np.asarray(_dense_across(drawn, "a"))

    # when
    closed = np.asarray(_across(blue, red, factor, 4))
    mirrored = np.asarray(_across(red, blue, factor, 4))

    # then
    explicit = np.zeros(3)
    for row in range(3):
        for ours in range(TEAM_SIZE):
            for theirs in range(TEAM_SIZE):
                explicit[row] += blue[row, ours] @ matrix @ red[row, theirs]
    assert np.allclose(closed, explicit / (TEAM_SIZE * TEAM_SIZE * 4), atol=1e-4)
    assert np.allclose(closed, -mirrored, atol=1e-6)
    assert np.allclose(matrix, -matrix.T, atol=1e-6)
    assert np.allclose(np.diag(matrix), 0.0, atol=1e-6)


def test_self_term_sums_each_seat_alone():
    # given
    team = np.ones((2, TEAM_SIZE, 3), np.float32)
    identity = (np.eye(3, dtype=np.float32), np.ones(3, np.float32))

    # when
    value = np.asarray(_selves(team, identity, 3))

    # then
    assert np.allclose(value, TEAM_SIZE * 3 / (TEAM_SIZE * 3))


def test_a_factored_matrix_is_symmetric_and_low_rank():
    # given
    rng = np.random.default_rng(1)
    drawn = {"x_loading": rng.normal(size=(3, 7)), "x_weight": rng.normal(size=3)}

    # when
    matrix = np.asarray(_dense(drawn, "x"))

    # then
    assert np.allclose(matrix, matrix.T)
    assert np.linalg.matrix_rank(matrix) == 3


def test_standardise_uses_only_the_fit_rows_and_zeroes_the_unknown():
    # given
    encoding = np.array([[[1.0, np.nan]], [[3.0, 4.0]], [[100.0, 0.0]]])

    # when
    reduced, centre, spread = standardise(encoding, np.array([0, 1]))

    # then
    assert np.allclose(centre, [2.0, 4.0])
    assert reduced[0, 0, 1] == 0.0
    assert reduced[2, 0, 0] > 10.0


def test_sides_splits_blue_and_red_in_seat_order():
    # given
    reduced = np.arange(20, dtype=np.float32).reshape(1, 10, 2)
    seat_side = np.array([[1, 0, 1, 0, 1, 0, 1, 0, 1, 0]], np.int8)

    # when
    blue, red = sides(seat_side, reduced)

    # then
    assert blue[0, :, 0].tolist() == [0, 4, 8, 12, 16]
    assert red[0, :, 0].tolist() == [2, 6, 10, 14, 18]


def test_shuffling_seats_into_a_buffer_draws_the_same_permutations_as_stacking():
    # given
    team = np.random.default_rng(3).normal(size=(9, TEAM_SIZE, 4)).astype(np.float32)
    stacked_rng, buffered_rng = np.random.default_rng(7), np.random.default_rng(7)

    # when
    stacked = np.stack([team[stacked_rng.permutation(len(team)), seat] for seat in range(TEAM_SIZE)], axis=1)
    buffered = shuffle_seats(team, buffered_rng, np.empty_like(team))

    # then
    assert np.array_equal(stacked, buffered)
    assert stacked_rng.random() == buffered_rng.random()


def test_standardise_leaves_its_input_untouched():
    # given
    encoding = np.array([[[1.0, np.nan]], [[3.0, 4.0]]], dtype=np.float32)
    before = encoding.copy()

    # when
    reduced, _, _ = standardise(encoding, np.array([0, 1]))

    # then
    assert reduced.dtype == np.float32
    assert np.array_equal(encoding, before, equal_nan=True)
    assert not np.shares_memory(encoding, reduced)


def test_a_match_with_any_seat_missing_a_position_is_dropped_from_the_fit():
    # given
    positions = np.array(
        [
            ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY", "TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"],
            ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UNKNOWN", "TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"],
            ["UNKNOWN"] * 10,
        ]
    )

    # when
    keep = fully_seated(positions)

    # then
    assert keep.tolist() == [True, False, False]


def test_the_basis_holds_out_matches_the_fit_never_saw_and_scales_on_the_fit_alone(monkeypatch, tmp_path):
    # given
    matches = 50
    rng = np.random.default_rng(2)
    match_id = np.array([f"m{row}" for row in range(matches)], dtype=object)
    encoding = rng.normal(size=(matches, 10, 3)).astype(np.float32)
    positions = np.array([["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"] * 2] * matches, dtype=object)
    positions[4, 2] = interaction.UNKNOWN
    gold = pd.Series(rng.normal(size=matches), index=match_id).drop("m7")

    def loaded(values):
        return {
            "match_id": match_id,
            "seat_puuid": np.array([[f"p{row}_{seat}" for seat in range(10)] for row in range(matches)], dtype=object),
            "seat_side": np.array([[1, 0] * 5] * matches),
            "columns": ["x", "y", "z"],
            "encoding": values.copy(),
        }

    monkeypatch.setattr(interaction, "seat_positions", lambda *args: positions)
    monkeypatch.setattr(interaction, "team_advantage", lambda settings: gold)
    monkeypatch.setattr(interaction, "seat_matrix", lambda *args: loaded(encoding))
    settings = Settings(data_dir=tmp_path)

    # when
    basis = interaction._basis(settings, "stream.npz", 0, "walk")
    kept = np.array([int(name[1:]) for name in basis["match_id"]])
    changed = encoding.copy()
    changed[kept[basis["test"]]] += 500.0
    monkeypatch.setattr(interaction, "seat_matrix", lambda *args: loaded(changed))
    again = interaction._basis(settings, "stream.npz", 0, "walk")

    # then
    fit, test = set(basis["fit"]), set(basis["test"])
    assert not fit & test and fit | test == set(range(48)) and len(test) > 0
    assert not {4, 7} & set(kept)
    assert np.allclose(basis["raw"], gold.reindex(basis["match_id"]).to_numpy())
    assert np.allclose(basis["centre"], again["centre"]) and np.allclose(basis["spread"], again["spread"])


def test_the_walk_basis_never_tests_on_a_match_the_walk_was_trained_on(monkeypatch, tmp_path):
    # given
    matches = 20
    match_id = np.array([f"m{row}" for row in range(matches)], dtype=object)
    trained = np.array([f"m{row}" for row in range(12)])
    seats = {
        "match_id": match_id,
        "seat_puuid": np.array([[f"p{row}_{seat}" for seat in range(10)] for row in range(matches)], dtype=object),
        "seat_side": np.array([[1, 0] * 5] * matches),
        "columns": ["x"],
        "encoding": np.random.default_rng(1).normal(size=(matches, 10, 1)),
        "train_match_ids": trained,
    }
    monkeypatch.setattr(interaction, "seat_matrix", lambda *args: seats)
    monkeypatch.setattr(interaction, "seat_positions", lambda *args: np.array([["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"] * 2] * matches, dtype=object))
    monkeypatch.setattr(interaction, "team_advantage", lambda settings: pd.Series(np.arange(matches, dtype=float), index=match_id))

    # when
    basis = interaction._basis(Settings(data_dir=tmp_path), "stream.npz", 0, "walk")

    # then
    assert set(basis["match_id"][basis["fit"]]) == set(trained)
    assert set(basis["match_id"][basis["test"]]) == set(match_id) - set(trained)
