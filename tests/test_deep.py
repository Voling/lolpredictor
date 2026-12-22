import numpy as np
import pytest

torch = pytest.importorskip("torch")

from synergy.config import Settings
from synergy.deep import train as training
from synergy.deep.model import TimelineEncoder, centroid_loss, saved_encoder, saved_indices, supervised_contrastive_loss
from synergy.features.regions import REGIONS, region_of
from synergy.deep.train import _batches, active_subset, augment, champion_probe, make_splits, retrieval_metrics, train_encoder


def test_regions_are_mirrored_for_the_red_team():
    blue_jungle = (5200.0, 8200.0)
    assert REGIONS[region_of(*blue_jungle, 100)] == "JUNGLE_OWN_TOPSIDE"
    assert REGIONS[region_of(*blue_jungle, 200)] == "JUNGLE_ENEMY_TOPSIDE"


def test_lane_depth_is_relative_to_the_team():
    near_blue_base = (3000.0, 4600.0)
    assert REGIONS[region_of(*near_blue_base, 100)] == "LANE_MID_OWN"
    assert REGIONS[region_of(*near_blue_base, 200)] == "LANE_MID_ENEMY"


def test_pits_and_bases_are_distinct():
    assert REGIONS[region_of(4400.0, 10200.0, 100)] == "RIVER_BARON"
    assert REGIONS[region_of(9800.0, 4400.0, 100)] == "RIVER_DRAGON"
    assert REGIONS[region_of(1500.0, 1500.0, 100)] == "BASE_OWN"
    assert REGIONS[region_of(1500.0, 1500.0, 200)] == "BASE_ENEMY"


def test_missing_coordinates_fall_back_to_unknown():
    assert REGIONS[region_of(0.0, 0.0, 100)] == "UNKNOWN"


def test_contrastive_loss_rewards_matching_pairs():
    labels = torch.tensor([0, 0, 1, 1])
    close = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0], [0.99, 0.1], [0.0, 1.0], [0.1, 0.99]]), dim=-1
    )
    scattered = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.99, 0.1], [0.1, 0.99]]), dim=-1
    )
    assert supervised_contrastive_loss(close, labels) < supervised_contrastive_loss(scattered, labels)


def test_contrastive_loss_is_finite_without_positives():
    labels = torch.tensor([0, 1, 2])
    embeddings = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1)
    assert torch.isfinite(supervised_contrastive_loss(embeddings, labels))


def test_splits_hold_out_one_game_for_players_with_three_or_more():
    puuids = np.array(["a"] * 4 + ["b"] * 3 + ["c"] * 2 + ["d"])
    train, query = make_splits(puuids, seed=1)
    assert len(query) == 2
    assert sorted(puuids[query]) == ["a", "b"]
    assert len(train) == len(puuids) - len(query)
    assert set(train).isdisjoint(set(query))


def test_active_subset_keeps_only_well_observed_players():
    puuids = np.array(["a"] * 5 + ["b"] * 2)
    train, _ = make_splits(puuids, seed=1)
    active = active_subset(puuids, train, minimum=3)
    assert set(puuids[active]) == {"a"}


def test_retrieval_is_perfect_when_queries_match_their_gallery():
    puuids = np.array(["a", "a", "a", "b", "b", "b"])
    embeddings = np.array([[1.0, 0.0]] * 3 + [[0.0, 1.0]] * 3)
    train, query = make_splits(puuids, seed=3)
    recall1, recall5, mrr, chance = retrieval_metrics(embeddings, puuids, train, query)
    assert recall1 == 1.0
    assert recall5 == 1.0
    assert mrr == 1.0
    assert chance == pytest.approx(0.5)


def test_augment_never_widens_the_mask():
    mask = torch.zeros(8, 20, dtype=torch.bool)
    mask[:, :16] = True
    view = augment(mask, crop_minimum=0.6, step_dropout=0.1)
    assert bool((view & ~mask).sum() == 0)
    assert int(view.sum(dim=1).min()) >= 4


def test_augment_is_a_noop_when_disabled():
    mask = torch.zeros(4, 12, dtype=torch.bool)
    mask[:, :10] = True
    assert torch.equal(augment(mask, crop_minimum=1.0, step_dropout=0.0), mask)


def test_the_crop_covers_every_length_and_reaches_both_ends():
    # given
    torch.manual_seed(0)
    mask = torch.zeros(4000, 20, dtype=torch.bool)
    mask[:, :16] = True

    # when
    view = augment(mask, crop_minimum=0.6, step_dropout=0.0)

    # then
    lengths = view.sum(dim=1)
    assert set(lengths.tolist()) == set(range(9, 17))
    assert torch.bincount(lengths)[9:].min() > 400
    assert bool(view[lengths == 15, 15].any()) and bool(view[lengths == 15, 0].any())


def test_a_game_is_pulled_towards_its_players_other_games_by_its_own_embedding():
    # given
    embeddings = torch.nn.functional.normalize(torch.tensor([[1.0, 0.2], [0.8, 0.6], [0.1, 1.0], [0.4, 0.9], [-1.0, 0.1]]), dim=-1)
    labels = torch.tensor([0, 0, 1, 1, 2])

    # when
    loss = centroid_loss(embeddings, labels, temperature=0.5)

    # then
    expected = []
    for row in range(4):
        logits = []
        for label in range(3):
            members = [index for index in range(5) if labels[index] == label and index != row]
            centre = torch.nn.functional.normalize(embeddings[members].mean(dim=0), dim=-1)
            logits.append(embeddings[row] @ centre / 0.5)
        expected.append(torch.logsumexp(torch.stack(logits), dim=0) - logits[labels[row]])
    assert loss.item() == pytest.approx(torch.stack(expected).mean().item(), abs=1e-5)


def test_no_game_is_paired_with_itself_in_a_batch():
    # given
    puuids = np.array(["a"] * 2 + ["b"] * 6)

    # when
    batch = next(_batches(puuids, np.arange(8), 2, 4, np.random.default_rng(0)))

    # then
    assert len(batch) == 6 and len(set(batch.tolist())) == 6


def test_a_fresh_probe_finds_the_champion_only_where_the_embedding_carries_it():
    # given
    rng = np.random.default_rng(0)
    champions = rng.choice(3, size=1500, p=[0.5, 0.3, 0.2])
    puuids = np.array([f"p{index % 150}" for index in range(1500)])
    telling = np.eye(3)[champions] + rng.normal(0.0, 0.1, (1500, 3))

    # when
    found, majority = champion_probe(telling, champions, puuids)
    blind, _ = champion_probe(rng.normal(size=(1500, 3)), champions, puuids)

    # then
    assert found > 0.95 and 0.4 < majority < 0.6 and abs(blind - majority) < 0.08


def _sequences(players: int, games: int) -> dict:
    rng = np.random.default_rng(0)
    count = players * games
    return {
        "regions": rng.integers(0, 10, (count, 16)), "event_regions": rng.integers(0, 10, (count, 16)),
        "numeric": rng.normal(size=(count, 16, 6)).astype(np.float32), "mask": np.ones((count, 16), bool),
        "champion": np.arange(count) % 3, "position": np.arange(count) % 5,
        "puuid": np.repeat([f"p{index}" for index in range(players)], games), "match_id": np.array([f"m{index}" for index in range(count)]),
        "champion_names": np.array(["Ahri", "Annie", "Ashe"]), "position_names": np.array(["BOTTOM", "JUNGLE", "MIDDLE", "TOP", "UTILITY"]),
    }


def test_a_trained_encoder_follows_its_whole_schedule_and_reloads_as_it_was(tmp_path, monkeypatch):
    # given
    settings = Settings(data_dir=tmp_path)
    settings.ensure_dirs()
    data = _sequences(players=12, games=4)
    monkeypatch.setattr(training, "load_sequences", lambda settings: data)
    rates = []
    schedule = torch.optim.lr_scheduler.OneCycleLR

    class Recorded(schedule):
        def step(self, *args):
            super().step(*args)
            rates.append(self.get_last_lr()[0])

    monkeypatch.setattr(torch.optim.lr_scheduler, "OneCycleLR", Recorded)

    # when
    report = train_encoder(settings, epochs=5, dim=96, embed_dim=8, layers=1, players_per_batch=4, identity_conditioning=True, device="cpu")
    saved = torch.load(settings.model_dir / "timeline_encoder.pt", weights_only=False)
    encoder = saved_encoder(saved, len(REGIONS), len(REGIONS) + 1)

    # then
    assert len(rates) == 5 * 3 and rates[-1] < 1e-6 < max(rates)
    assert encoder.identity_conditioning is True
    assert saved_indices(saved, "champion_names", ["Ashe", "Nobody", "Annie"]).tolist() == [2, 0, 1]
    assert {"champion_probe_accuracy", "champion_majority_accuracy", "adversary_accuracy"} <= set(report)


def test_training_without_enough_players_leaves_the_saved_encoder_alone(tmp_path, monkeypatch):
    # given
    settings = Settings(data_dir=tmp_path)
    settings.ensure_dirs()
    (settings.model_dir / "timeline_encoder.pt").write_bytes(b"earlier")
    data = _sequences(players=3, games=4)
    monkeypatch.setattr(training, "load_sequences", lambda settings: data)

    # when
    with pytest.raises(ValueError):
        train_encoder(settings, epochs=1, players_per_batch=4, device="cpu")

    # then
    assert (settings.model_dir / "timeline_encoder.pt").read_bytes() == b"earlier"


def test_an_encoder_saved_before_the_new_keys_still_reloads():
    # given
    encoder = TimelineEncoder(regions=5, event_regions=6, numeric=6, minutes=16, champions=3, roles=5, dim=96, embed_dim=8, layers=1)
    saved = {"state_dict": encoder.state_dict(), "config": {"dim": 96, "embed_dim": 8, "layers": 1, "numeric": 6, "minutes": 16}}

    # when
    again = saved_encoder(saved, 5, 6)

    # then
    assert again.identity_conditioning is False
    assert saved_indices(saved, "champion_names", ["Ashe"]).tolist() == [0]
