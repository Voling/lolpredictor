import random

import numpy as np
import pandas as pd
import pytest

from synergy.features.player import STYLE_COLUMNS, build_profiles
from synergy.ingest.synthetic import make_players, true_synergy
from synergy.ml.dataset import (
    PHI_COLUMNS,
    STYLE_NAMES,
    build_pair_dataset,
    PAIR_HISTORY_SOURCE,
    build_team_dataset,
    canonical_pairs,
    leave_one_out,
    pair_history_features,
    phi_from_styles,
    player_context,
)
from synergy.ml.model import SynergyModel, TrainingReport
from synergy.ml.score import SynergyService, UnknownPlayer


def test_leave_one_out_excludes_the_row_itself():
    frame = pd.DataFrame({"key": ["a", "a", "a", "b"], "value": [1.0, 2.0, 3.0, 9.0]})
    out = leave_one_out(frame, "key", ["value"])["value"].tolist()
    assert out[0] == pytest.approx(2.5)
    assert out[1] == pytest.approx(2.0)
    assert np.isnan(out[3])


def test_profiles_summarise_every_player(tables, corpus_settings):
    profiles = build_profiles(tables["participations"], min_games=2, settings=corpus_settings)
    assert len(profiles) > 20
    assert set(STYLE_COLUMNS).issubset(profiles.columns)
    assert profiles["games"].min() >= 2
    assert profiles[[f"{column}_pct" for column in STYLE_COLUMNS]].max().max() <= 100
    assert not any(
        column in profiles.columns
        for column in ("streakiness", "matches_per_session", "blue_winrate", "surrender_rate")
    )


def test_pair_dataset_has_one_row_per_team_pair(tables):
    features, controls, _ = build_pair_dataset(tables["participations"], tables["pairs"])
    matches = features["match_id"].nunique()
    assert len(features) == matches * 20
    assert set(PHI_COLUMNS).issubset(features.columns)
    assert controls.groupby("match_id").size().max() == 2


def test_pair_features_are_symmetric(tables):
    features, _, _ = build_pair_dataset(tables["participations"], tables["pairs"])
    row = features.iloc[0]
    assert row["puuid_a"] < row["puuid_b"]
    assert (features[f"diff_{STYLE_NAMES[0]}"] >= 0).all()


def test_team_dataset_is_a_signed_difference(tables):
    features, controls, _ = build_pair_dataset(tables["participations"], tables["pairs"])
    X, y, observed = build_team_dataset(features, controls)
    assert len(X) == features["match_id"].nunique()
    assert set(y) <= {0, 1}
    assert X.abs().to_numpy().sum() > 0
    assert len(observed) == len(X)
    assert observed.max() <= 10


def test_scores_are_percentiles_of_the_reference_distribution():
    model = SynergyModel()
    model.weights = pd.Series(1.0, index=PHI_COLUMNS)
    model.quantiles = np.linspace(-1.0, 1.0, 1001)
    assert model.score(-2.0)[0] == 0.0
    assert model.score(2.0)[0] == 100.0
    assert model.score(0.0)[0] == pytest.approx(50.0, abs=0.2)


def test_model_recovers_planted_synergy(tmp_path, fresh_database_url):
    from synergy.config import Settings
    from synergy.features.build import build_tables
    from synergy.ingest.synthetic import generate
    from synergy.ingest.window import build_windows
    from synergy.ml.train import train

    settings = Settings(data_dir=tmp_path, database_url=fresh_database_url)
    settings.ensure_dirs()
    generate(matches=600, players=90, duos=12, seed=13, settings=settings)
    build_windows(settings)
    build_tables(settings, reports=False)
    train(settings, min_games=3)

    service = SynergyService(settings).load()
    latent = {player["puuid"]: player for player in make_players(90, random.Random(13), settings.seed_riot_id)}
    rng = random.Random(3)
    keys = [key for key in service.profiles.index if key in latent]
    sampled = [rng.sample(keys, 2) for _ in range(400)]
    predicted, actual = [], []
    for left, right in sampled:
        phi = service.build_phi(service.profiles.loc[left], service.profiles.loc[[right]])
        predicted.append(float(service.model.synergy(phi)[0]))
        actual.append(true_synergy(latent[left], latent[right]))
    correlation = np.corrcoef(predicted, actual)[0, 1]
    assert correlation > 0.15


def test_service_rejects_unknown_players(corpus_settings):
    service = SynergyService(corpus_settings)
    with pytest.raises(RuntimeError):
        service.resolve("nobody#none")
    service.load()
    if service.ready:
        with pytest.raises(UnknownPlayer):
            service.resolve("nobody#none")


def test_sparse_players_are_shrunk_to_the_population_average(tables):
    participations = tables["participations"]
    context, _ = player_context(participations, shrinkage_k=5.0)
    counts = context.groupby("puuid")["puuid"].transform("count")
    once = participations.drop(index=participations.index[(participations["puuid"] == participations["puuid"].iloc[0]).to_numpy()][1:])
    alone, _ = player_context(once, shrinkage_k=5.0)
    single = alone[alone.groupby("puuid")["puuid"].transform("count") == 1]
    assert len(single) >= 1
    assert (single[[f"loo_style_{name}" for name in STYLE_NAMES]].abs() < 1e-9).all().all()
    heavy = context[counts >= 20]
    assert heavy[[f"loo_style_{name}" for name in STYLE_NAMES]].abs().to_numpy().max() > 0.05


def test_shrinkage_scales_with_the_number_of_games():
    frame = pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3", "m4"],
            "puuid": ["few", "few", "many", "many"],
            "team_id": [100, 100, 100, 100],
            "position": ["MIDDLE"] * 4,
            "champion_name": ["Ahri"] * 4,
            "win": [1, 0, 1, 0],
            "duration_min": [30.0] * 4,
            "e_damage_done_pm": [0.4, 0.4, 0.4, 0.4],
        }
    )
    light, _ = player_context(frame, shrinkage_k=1.0)
    heavy, _ = player_context(frame, shrinkage_k=50.0)
    column = "loo_style_aggression"
    assert abs(heavy[column]).max() <= abs(light[column]).max()


def test_profiles_report_style_confidence(tables, corpus_settings):
    profiles = build_profiles(tables["participations"], min_games=2, settings=corpus_settings)
    assert "style_confidence" in profiles.columns
    assert profiles["style_confidence"].between(0, 1).all()
    ordered = profiles.sort_values("games")
    assert ordered["style_confidence"].is_monotonic_increasing


def test_the_feature_set_has_no_exact_linear_dependency(tables):
    from synergy.features.player import feature_columns

    frame = tables["participations"]
    columns = feature_columns(frame)
    matrix = np.nan_to_num(frame[columns].to_numpy(dtype=float))
    spread = matrix.std(axis=0)
    varying = [name for name, value in zip(columns, spread) if value > 0]
    matrix = matrix[:, spread > 0]
    matrix = (matrix - matrix.mean(axis=0)) / matrix.std(axis=0)
    values, vectors = np.linalg.eigh(np.cov(matrix.T))
    dead = np.where(values < 1e-8)[0]
    offenders = [
        sorted(
            (
                (abs(float(vectors[index, position])), varying[index])
                for index in range(len(varying))
                if abs(float(vectors[index, position])) > 0.08
            ),
            reverse=True,
        )
        for position in dead
    ]
    assert not len(dead), f"feature columns are linearly dependent: {offenders}"


def test_a_players_context_and_a_pairs_history_never_carry_the_match_they_describe(tables):
    # given
    participations = tables["participations"].reset_index(drop=True)
    pairs = tables["pairs"].reset_index(drop=True)
    counts = participations.groupby("puuid")["puuid"].transform("size")
    row = int(np.flatnonzero(counts >= 5)[0])
    numeric = participations.select_dtypes("number").columns.difference(["team_id", "queue_id", "season"])
    changed = participations.copy()
    changed[numeric] = changed[numeric].astype(float)
    changed.loc[row, numeric] = changed.loc[row, numeric] * 3.0 + 7.0
    keyed = canonical_pairs(pairs)["pair_key"]
    source = [column for column in PAIR_HISTORY_SOURCE if column in pairs.columns]
    pair_row = int(np.flatnonzero(keyed.groupby(keyed).transform("size") >= 3)[0])
    changed_pairs = pairs.copy()
    changed_pairs[source] = changed_pairs[source].astype(float)
    changed_pairs.loc[pair_row, source] += 50.0
    loo = [f"loo_style_{name}" for name in STYLE_NAMES]

    # when
    before, stats = player_context(participations)
    after, _ = player_context(changed, stats)
    history, later = pair_history_features(pairs), pair_history_features(changed_pairs)

    # then
    same = before["puuid"] == before.loc[row, "puuid"]
    same[row] = False
    assert np.allclose(before.loc[row, loo].to_numpy(dtype=float), after.loc[row, loo].to_numpy(dtype=float))
    assert not np.allclose(before.loc[same, loo].to_numpy(dtype=float), after.loc[same, loo].to_numpy(dtype=float))
    assert source and np.allclose(history.loc[pair_row], later.loc[pair_row])
    partners = (keyed == keyed[pair_row]).to_numpy()
    partners[pair_row] = False
    assert not np.allclose(history[partners], later[partners])


def test_pair_features_read_the_same_from_either_player():
    # given
    left, right = np.random.default_rng(1).normal(size=(2, 4, len(STYLE_NAMES)))

    # when
    forward, backward = phi_from_styles(left, right), phi_from_styles(right, left)

    # then
    assert forward.abs().to_numpy().sum() > 0
    pd.testing.assert_frame_equal(forward, backward)


def test_team_features_are_blue_less_red(tables):
    # given
    features, controls, _ = build_pair_dataset(tables["participations"], tables["pairs"])
    column = PHI_COLUMNS[0]

    # when
    X, won, _ = build_team_dataset(features, controls)

    # then
    match = X.index[0]
    rows = features[features["match_id"] == match]
    blue, red = (rows[rows["team_id"] == team] for team in (100, 200))
    assert np.isclose(X.loc[match, column], blue[column].sum() - red[column].sum())
    assert won[0] == int(blue["win"].iloc[0])


def _advantage_report(signal: float):
    rng = np.random.default_rng(6)
    index = pd.Index([f"m{row}" for row in range(300)])
    phi = pd.DataFrame(rng.normal(size=(300, 40)), index=index, columns=[f"phi{column}" for column in range(40)])
    side = pd.DataFrame(rng.normal(size=(300, 20)), index=index, columns=[f"side{column}" for column in range(20)])
    target = pd.Series(rng.normal(size=300) + signal * phi["phi0"], index=index)
    model, report = SynergyModel(), TrainingReport()
    model._fit_advantage(report, phi, phi, side, target, 5)
    return report


def test_gold_dealt_out_at_random_never_scores_above_zero_on_held_out_matches():
    # when
    nothing, real = _advantage_report(0.0), _advantage_report(1.0)

    # then
    assert nothing.advantage_base_r2 < 0.05 and nothing.advantage_full_r2 < 0.05
    assert real.advantage_gain > 0.2 and real.advantage_nulls_above == 0
