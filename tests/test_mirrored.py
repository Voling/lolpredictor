import numpy as np
import pandas as pd

from synergy.config import Settings
from synergy.features.positions import POSITIONS
from synergy.ml import mirrored
from synergy.ml.gold import TEAM_PAIRS
from synergy.ml.mirrored import (
    Board,
    calibration,
    chosen_ridge,
    directions,
    explained,
    pair_design,
    pair_swings,
    ridge,
    seat_games,
    seats_by_position,
)
from synergy.ingest.premades import sessions


def test_each_seat_is_matched_with_the_same_position_on_the_other_side():
    # given
    positions = np.array([["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"] * 2])
    side = np.array([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]])

    # when
    blue, red = seats_by_position(positions, side)

    # then
    assert blue.tolist() == [[0, 1, 2, 3, 4]]
    assert red.tolist() == [[5, 6, 7, 8, 9]]


def test_a_team_missing_a_position_is_marked_rather_than_matched():
    # given
    positions = np.array([["TOP", "TOP", "MIDDLE", "BOTTOM", "UTILITY", "TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]])
    side = np.array([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]])

    # when
    blue, red = seats_by_position(positions, side)

    # then
    assert blue[0, POSITIONS.index("JUNGLE")] == -1
    assert (red[0] >= 0).all()


def _board(rng, matches=4, swings=None, premade=None):
    reduced = rng.normal(size=(matches, 10, 6))
    gold = rng.normal(size=(matches, 10)) * 1000.0
    positions = np.array([["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"] * 2] * matches)
    side = np.array([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]] * matches)
    blue, red = seats_by_position(positions, side)
    names = np.array([[f"p{seat}" for seat in range(10)]] * matches)
    return Board(
        reduced=reduced,
        gold=gold,
        blue=blue,
        red=red,
        games=seat_games(names, positions),
        match_id=np.array([f"m{row}" for row in range(matches)]),
        seat_puuid=names,
        premade=premade or set(),
        swings=swings,
    )


def test_calibration_is_the_slope_of_the_realised_edge_on_the_predicted_one():
    # given
    predicted = np.array([-200.0, -50.0, 0.0, 80.0, 300.0])
    realised = 1.25 * predicted + 40.0

    # when
    slope = calibration(predicted, realised)

    # then
    assert np.isclose(slope, 1.25)
    assert calibration(np.zeros(3), realised[:3]) == 1.0


def test_pair_rows_carry_the_two_seats_against_their_mirrors():
    # given
    rng = np.random.default_rng(0)
    board = _board(rng, premade={("p0", "p1")})
    projection = directions(board.reduced, np.arange(4), 3)
    upper = np.triu_indices(3)

    # when
    rows = pair_design(board, projection, np.arange(4), upper)

    # then
    assert rows.additive.shape == (40, 6 + 5 * 3) and rows.products.shape == (40, 6) and rows.target.shape == (40,)
    assert np.allclose(rows.target[0], board.gold[0, 0] + board.gold[0, 1] - board.gold[0, 5] - board.gold[0, 6])
    assert np.allclose(rows.additive[0, :6], board.reduced[0, 0] + board.reduced[0, 1] - board.reduced[0, 5] - board.reduced[0, 6])
    top, jungle = ((board.reduced[0, seat] - board.reduced[0, seat + 5]) @ projection for seat in (0, 1))
    assert np.allclose(rows.additive[0, 6:], np.concatenate([top, jungle, np.zeros(9)]), atol=1e-5)
    assert rows.depth.tolist() == [4] * 40
    assert rows.premade[0] and not rows.premade[4]


def test_the_event_target_sums_what_the_pair_swung_less_what_their_mirrors_swung():
    # given
    rng = np.random.default_rng(1)
    swings = {("m0", "p0", "p1"): 450.0, ("m0", "p5", "p6"): -175.0}
    board = _board(rng, swings=swings)
    projection = directions(board.reduced, np.arange(4), 3)

    # when
    rows = pair_design(board, projection, np.arange(4), np.triu_indices(3))

    # then
    assert rows.target[0] == 625.0
    assert rows.target[1] == 0.0


def test_pair_swings_credit_both_players_present_at_an_event_with_its_signed_value():
    # given
    frame = pd.DataFrame(
        {
            "match_id": ["m"] * 5,
            "trigger_id": [0, 0, 0, 1, 1],
            "trigger": ["kill", "kill", "kill", "objective", "objective"],
            "detail": ["", "", "", "DRAGON", "DRAGON"],
            "puuid": ["a", "b", "x", "a", "b"],
            "team_id": [100, 100, 200, 100, 100],
            "ours": [1, 1, 0, 0, 0],
        }
    )

    # when
    swings = pair_swings(frame, {"DRAGON": 600.0})

    # then
    assert swings == {("m", "a", "b"): 450.0 - 600.0}


def test_sessions_flag_pairs_who_queue_together_in_close_succession():
    # given
    when = pd.to_datetime(["2026-03-01 20:00", "2026-03-01 20:40", "2026-03-01 21:20", "2026-06-01 10:00"], utc=True)
    frame = pd.DataFrame(
        {
            "match_id": ["m1", "m1", "m2", "m2", "m3", "m3", "m4", "m4"],
            "puuid": ["a", "b", "a", "b", "a", "b", "a", "c"],
            "team_id": [100] * 8,
            "game_creation": [when[0], when[0], when[1], when[1], when[2], when[2], when[3], when[3]],
        }
    )

    # when
    found = sessions(frame)

    # then
    assert found == {("a", "b")}


def test_the_ridge_recovers_a_planted_interaction_that_the_cells_alone_cannot():
    # given
    rng = np.random.default_rng(3)
    rows, width = 4000, 8
    products = rng.normal(size=(rows, width))
    cells = rng.normal(size=(rows, 5))
    truth = rng.normal(size=width)
    values = cells @ rng.normal(size=5) + products @ truth * 2.0 + rng.normal(size=rows) * 0.5
    fit, test = np.arange(3000), np.arange(3000, rows)

    # when
    alone = ridge(cells[fit].T @ cells[fit], cells[fit].T @ values[fit], np.repeat(1.0, 5))
    design = np.hstack([cells, products])
    both = ridge(design[fit].T @ design[fit], design[fit].T @ values[fit], np.repeat(1.0, width + 5))

    # then
    without = explained(values[test], cells[test] @ alone)
    with_products = explained(values[test], design[test] @ both)
    assert with_products > without + 0.2
    assert np.corrcoef(both[5:], truth)[0, 1] > 0.9


def test_the_penalty_is_chosen_on_validation_rows_and_the_final_fit_uses_every_fit_row():
    # given
    rng = np.random.default_rng(3)
    truth = np.array([40.0, -25.0, 0.0, 10.0])
    design = rng.normal(size=(600, 4)).astype(np.float32)
    values = 300.0 + design.astype(np.float64) @ truth + rng.normal(scale=60.0, size=600)
    core, check = (design[:500], values[:500]), (design[500:], values[500:])

    # when
    found = chosen_ridge(core, check, penalties=(1e0, 1e2, 1e6))

    # then
    pooled = values.mean()
    both = design.astype(np.float64)
    direct = np.linalg.solve(both.T @ both + np.eye(4) * found["penalty"], both.T @ (values - pooled))
    assert found["penalty"] < 1e6 and found["validation"] > 0.2
    assert np.allclose(found["weights"], direct, atol=1e-2) and abs(found["middle"] - pooled) < 1e-9
    assert not np.allclose(found["weights"], found["core"], atol=1e-3)


def _world(seed, matches=1500, dim=4, noise=300.0, own=300.0, pairing=0.0, role_shift=1.0):
    rng, truth = np.random.default_rng(seed), np.random.default_rng(99)
    raw = rng.normal(size=(matches, 10, dim))
    shifts = truth.normal(size=(5, dim)) * role_shift
    cells = raw + np.concatenate([shifts, shifts])
    cells = (cells - cells.reshape(-1, dim).mean(axis=0)) / cells.reshape(-1, dim).std(axis=0)
    weights, between = truth.normal(size=(5, dim)), truth.normal(size=(dim, dim))
    weights /= np.linalg.norm(weights, axis=1, keepdims=True)
    gold = rng.normal(size=(matches, 10)) * noise
    for seat in range(10):
        gold[:, seat] += own * (cells[:, seat] @ weights[seat % 5])
    for side in (0, 5):
        for a in range(5):
            for b in range(a + 1, 5):
                together = np.einsum("ni,ij,nj->n", raw[:, a + side], between + between.T, raw[:, b + side])
                for seat in (a, b):
                    gold[:, seat + side] += pairing * together / together.std() / 2.0
    return cells.astype(np.float32), gold


def _loaded(monkeypatch, tmp_path, cells, gold):
    matches, _, dim = cells.shape
    order = np.random.default_rng(0).permutation(matches)
    cut = int(matches * 0.8)
    basis = {
        "match_id": np.array([f"m{row:05d}" for row in range(matches)]),
        "seat_puuid": np.array([[f"p{row}_{seat}" for seat in range(10)] for row in range(matches)]),
        "seat_side": np.array([[1] * 5 + [0] * 5] * matches),
        "seat_position": np.array([list(POSITIONS) * 2] * matches),
        "columns": [f"c{column}" for column in range(dim)],
        "reduced": cells,
        "centre": np.zeros(dim),
        "spread": np.ones(dim),
        "raw": gold.sum(axis=1),
        "fit": order[:cut],
        "test": order[cut:],
    }
    monkeypatch.setattr(mirrored, "_basis", lambda *args, **named: dict(basis))
    monkeypatch.setattr(mirrored, "seat_gold", lambda *args, **named: gold)
    monkeypatch.setattr(mirrored, "premade_pairs", lambda settings: set())
    settings = Settings(data_dir=tmp_path)
    settings.ensure_dirs()
    return settings, basis


def test_a_real_pairing_is_found_and_the_saved_matrix_serves_it_at_its_full_size(monkeypatch, tmp_path):
    # given
    cells, gold = _world(1, pairing=300.0)
    settings, basis = _loaded(monkeypatch, tmp_path, cells, gold)

    # when
    report = mirrored.fit_mirrored(settings, components=4, device="cpu")
    with np.load(settings.model_dir / "interaction_matrix.npz") as data:
        matrix, centres = data["matrix"], data["role_centres"]

    # then
    test, served = basis["test"], []
    for a in range(5):
        for b in range(a + 1, 5):
            sides = [
                np.einsum("ni,ij,nj->n", cells[test, a + side] - centres[a], matrix, cells[test, b + side] - centres[b]) / (TEAM_PAIRS * 4)
                for side in (0, 5)
            ]
            served.append(sides[0] - sides[1])
    assert report["informative"] is True and len(report["shuffled"]) == 20
    assert np.isclose(np.concatenate(served).std(), report["interaction_spread"], rtol=0.01)
    assert report["interaction_spread"] > 200.0


def test_players_who_only_play_their_own_role_well_are_not_mistaken_for_a_pairing(monkeypatch, tmp_path):
    # given
    settings, _ = _loaded(monkeypatch, tmp_path, *_world(2, pairing=0.0, noise=600.0, own=600.0, role_shift=1.5))

    # when
    report = mirrored.fit_mirrored(settings, components=4, device="cpu")

    # then
    assert report["cells_alone"] > 0.2
    assert report["informative"] is False


def test_gold_dealt_out_at_random_gives_no_seat_reading_and_a_real_one_is_recovered(monkeypatch, tmp_path):
    # given
    cells, gold = _world(3)
    random_gold = np.random.default_rng(8).normal(size=gold.shape) * 500.0

    # when
    settings, _ = _loaded(monkeypatch, tmp_path / "real", cells, gold)
    real = mirrored.fit_positions(settings)
    settings, _ = _loaded(monkeypatch, tmp_path / "random", cells, random_gold)
    nothing = mirrored.fit_positions(settings)

    # then
    assert min(real["held_out"].values()) > 0.2
    assert max(nothing["held_out"].values()) < 0.05


def test_the_held_out_matches_never_reach_the_seat_weights(monkeypatch, tmp_path):
    # given
    cells, gold = _world(4, matches=600)
    settings, basis = _loaded(monkeypatch, tmp_path / "before", cells, gold)
    changed = gold.copy()
    changed[basis["test"]] = np.random.default_rng(5).normal(size=(len(basis["test"]), 10)) * 9000.0

    # when
    mirrored.fit_positions(settings)
    first = np.load(settings.model_dir / "seat_weights.npz")
    settings, _ = _loaded(monkeypatch, tmp_path / "after", cells, changed)
    mirrored.fit_positions(settings)
    second = np.load(settings.model_dir / "seat_weights.npz")

    # then
    assert np.allclose(first["weights"], second["weights"]) and np.allclose(first["scale"], second["scale"])


def test_the_newest_matches_are_scored_by_weights_fitted_on_the_older_ones_only(monkeypatch, tmp_path):
    # given
    cells, gold = _world(5)
    when = np.random.default_rng(3).permutation(len(cells))
    gold[when >= 1200] = np.random.default_rng(4).normal(size=(300, 10)) * 300.0
    settings, basis = _loaded(monkeypatch, tmp_path, cells, gold)
    pd.DataFrame({"match_id": np.repeat(basis["match_id"], 10), "game_creation": np.repeat(when, 10)}).to_parquet(
        settings.processed_dir / "participations.parquet", index=False
    )

    # when
    older, newest = mirrored.older_and_newest(settings, basis["match_id"], np.arange(len(cells)))
    report = mirrored.fit_positions(settings)

    # then
    assert when[older].max() < when[newest].min() and len(newest) == 300
    assert max(report["held_out_newest"].values()) < 0.0 < min(report["held_out"].values())
