import pytest

from synergy.config import Settings


@pytest.mark.parametrize("platform, region, account", [("euw1", "europe", "europe"), ("NA1", "americas", "americas"), ("oc1", "sea", "asia")])
def test_the_region_follows_the_platform_when_it_is_not_set(monkeypatch, platform, region, account):
    # given
    monkeypatch.setenv("RIOT_PLATFORM", platform)
    monkeypatch.setenv("RIOT_REGION", "")

    # when
    settings = Settings()

    # then
    assert settings.region == region
    assert settings.account_region == account


def test_a_region_set_by_hand_is_kept(monkeypatch):
    # given
    monkeypatch.setenv("RIOT_PLATFORM", "euw1")
    monkeypatch.setenv("RIOT_REGION", "asia")

    # when
    settings = Settings()

    # then
    assert settings.region == "asia"


@pytest.mark.parametrize("raw, wanted", [("1", True), ("true", True), ("", True), ("0", False), ("false", False)])
def test_the_timeline_switch_reads_words_as_well_as_digits(monkeypatch, raw, wanted):
    # given
    monkeypatch.setenv("CRAWL_TIMELINES", raw)

    # when
    settings = Settings()

    # then
    assert settings.fetch_timelines is wanted
