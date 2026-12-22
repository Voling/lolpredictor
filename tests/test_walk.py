import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from synergy.config import Settings
from synergy.deep import walk_train
from synergy.deep.walk import WALK_FILE, MatchWalk, batches, load_walk


def _batch(rows: int = 2, span: int = 8):
    rng = np.random.default_rng(0)
    top = rng.integers(0, 19, size=(rows, span, 3)).astype(np.int8)
    probability = rng.dirichlet([1.0, 1.0, 1.0, 1.0], size=(rows, span))[..., :3].astype(np.float16)
    return {
        "kind": rng.integers(0, 21, size=(rows, span)).astype(np.int16),
        "actor": rng.integers(0, 11, size=(rows, span)).astype(np.int16),
        "victim": rng.integers(0, 11, size=(rows, span)).astype(np.int16),
        "region": rng.integers(0, 19, size=(rows, span)).astype(np.int16),
        "seat_region_top": top,
        "seat_region_p": probability,
        "wave": rng.dirichlet([1.0, 1.0, 1.0], size=(rows, span)).astype(np.float16),
        "lead": rng.normal(size=(rows, span)).astype(np.float32),
        "clock": np.linspace(0.0, 1.0, span, dtype=np.float32)[None].repeat(rows, axis=0),
        "mask": np.ones((rows, span), bool),
        "seat_champion": rng.integers(0, 5, size=(rows, 10)).astype(np.int16),
        "seat_role": rng.integers(0, 6, size=(rows, 10)).astype(np.int16),
        "seat_side": np.array([[1] * 5 + [0] * 5] * rows, np.int8),
        "win": np.array([1, 0], np.int8),
    }


def test_the_walk_consumes_a_region_posterior_and_a_wave_channel():
    # given
    torch.manual_seed(0)
    data = _batch()
    model = MatchWalk(kinds=21, regions=19, champions=5, span=8, dim=16, heads=2, layers=1)

    # when
    *inputs, target = next(batches(data, np.arange(2), 2, "cpu", shuffle=False))
    logit = model(*inputs)
    seats = model.seat_encodings(*inputs)

    # then
    assert logit.shape == (2,) and torch.isfinite(logit).all()
    assert seats.shape == (2, 10, 16) and torch.isfinite(seats).all()
    assert target.tolist() == [1.0, 0.0]


def test_leftover_posterior_mass_falls_on_the_unknown_region():
    # given
    torch.manual_seed(0)
    model = MatchWalk(kinds=21, regions=19, champions=5, span=1, dim=8, heads=2, layers=1)
    data = _batch(rows=1, span=1)
    data["seat_region_top"][:] = 0
    data["seat_region_p"][:] = 0.0

    # when
    *inputs, _ = next(batches(data, np.arange(1), 1, "cpu", shuffle=False))
    top, probability = inputs[4], inputs[5]
    where = (model.seat_region(top) * probability.unsqueeze(-1)).sum(dim=2)
    where = where + model.seat_region.weight[0] * (1.0 - probability.sum(dim=-1, keepdim=True))

    # then
    assert torch.allclose(where[0, 0], model.seat_region.weight[0])


def test_shuffled_batches_follow_the_generator_they_are_given():
    # given
    data = _batch(rows=2)
    data = {key: np.concatenate([value] * 10) for key, value in data.items()}
    data["win"] = np.arange(20)

    # when
    first, second = (
        [target.tolist() for *_, target in batches(data, np.arange(20), 5, "cpu", rng=np.random.default_rng(1))] for _ in range(2)
    )

    # then
    assert first == second and sorted(sum(first, [])) == list(range(20)) and sum(first, []) != list(range(20))


def test_a_walk_saved_as_bare_weights_still_loads_and_is_read_without_the_gold_lead(tmp_path):
    # given
    model = MatchWalk(kinds=21, regions=19, champions=5, span=8, dim=16, heads=2, layers=1)
    torch.save(model.state_dict(), tmp_path / WALK_FILE)

    # when
    saved = load_walk(tmp_path / WALK_FILE)

    # then
    model.load_state_dict(saved["state_dict"])
    assert saved["use_lead"] is False and saved["train_match_ids"] is None


def test_the_walk_picks_its_epoch_on_validation_matches_and_scores_the_held_out_ones_once(tmp_path, monkeypatch):
    # given
    settings = Settings(data_dir=tmp_path, target_minute=20)
    settings.ensure_dirs()
    count = 50
    data = _batch(rows=count)
    data["win"] = np.zeros(count, np.int8)
    names = np.array([f"m{index}" for index in range(count)])
    np.savez(
        settings.processed_dir / "stream.npz", match_id=names, kinds=np.arange(21), regions=np.arange(19), champions=np.arange(5), **data
    )
    gold = pd.Series(np.random.default_rng(0).normal(size=count), index=names)
    monkeypatch.setattr(walk_train, "team_advantage", lambda settings: gold)
    monkeypatch.setattr(walk_train, "MatchWalk", lambda **sizes: MatchWalk(**sizes, dim=16, heads=2, layers=1))
    looked = []
    predict = walk_train._predict
    monkeypatch.setattr(walk_train, "_predict", lambda model, data, index, *rest: looked.append(set(index)) or predict(model, data, index, *rest))

    # when
    report = walk_train.train_walk(settings, epochs=2, batch=16)
    saved = load_walk(settings.model_dir / WALK_FILE)

    # then
    trained = {int(name[1:]) for name in saved["train_match_ids"]}
    held_out = set(range(count)) - trained
    assert len(held_out) == report["held_out"] == 10 and report["train"] + report["validation"] == 40
    assert all(seen <= trained and len(seen) == report["validation"] for seen in looked[:2])
    assert all(seen == held_out for seen in looked[2:])
    assert saved["use_lead"] is False
    assert "at 20" in json.loads((settings.model_dir / "walk_report.json").read_text(encoding="utf-8"))["target"]


def _streamed(settings, use_lead):
    data = _batch()
    data |= {
        "kinds": np.arange(21), "regions": np.arange(19), "champions": np.arange(5),
        "match_id": np.array(["m0", "m1"]), "seat_puuid": np.array([[f"p{row}_{seat}" for seat in range(10)] for row in range(2)]),
    }
    np.savez(settings.processed_dir / "stream.npz", **data)
    torch.manual_seed(3)
    model = MatchWalk(kinds=21, regions=19, champions=5, span=8)
    torch.save({"state_dict": model.state_dict(), "use_lead": use_lead, "train_match_ids": ["m0"]}, settings.model_dir / WALK_FILE)


def test_seat_encodings_follow_how_the_walk_was_trained_and_are_rebuilt_when_it_changes(tmp_path):
    # given
    from synergy.ml.interaction import seat_matrix

    settings = Settings(data_dir=tmp_path)
    settings.ensure_dirs()
    _streamed(settings, True)

    # when
    with_lead = seat_matrix(settings)
    kept = seat_matrix(settings)
    _streamed(settings, False)
    without = seat_matrix(settings)

    # then
    assert with_lead["train_match_ids"].tolist() == ["m0"] == without["train_match_ids"].tolist()
    assert np.array_equal(with_lead["encoding"], kept["encoding"])
    assert not np.allclose(with_lead["encoding"], without["encoding"])
