import asyncio

import httpx
import pytest

from synergy.config import Settings
from synergy.riot.client import RateLimited, RiotApiError, RiotClient
from synergy.riot.ratelimit import RateLimiter, SlidingWindow
from synergy.riot.routing import UnknownPlatform, join_riot_id, region_for, split_riot_id


def test_region_routing():
    assert region_for("NA1") == "americas"
    assert region_for("euw1") == "europe"
    with pytest.raises(UnknownPlatform):
        region_for("mars1")


def test_riot_id_round_trip():
    assert split_riot_id("bblskibs#gotg") == ("bblskibs", "gotg")
    assert join_riot_id(*split_riot_id(" name # tag ")) == "name#tag"


@pytest.mark.parametrize("value", ["bblskibs", "#gotg", "name#"])
def test_riot_id_rejects_malformed(value):
    with pytest.raises(ValueError):
        split_riot_id(value)


def test_sliding_window_delays_once_the_limit_is_reached():
    now = [0.0]
    window = SlidingWindow(2, 10.0, clock=lambda: now[0])
    assert window.delay() == 0.0
    window.record()
    window.record()
    assert window.delay() == pytest.approx(10.0)
    now[0] = 10.5
    assert window.delay() == 0.0


def test_rate_limiter_spaces_requests_across_windows():
    now = [0.0]
    limiter = RateLimiter([(2, 1.0)], clock=lambda: now[0])
    slept = []

    async def fake_sleep(duration):
        slept.append(duration)
        now[0] += duration

    async def run():
        original = asyncio.sleep
        asyncio.sleep = fake_sleep
        try:
            for _ in range(3):
                await limiter.acquire()
        finally:
            asyncio.sleep = original

    asyncio.run(run())
    assert slept and slept[0] == pytest.approx(1.0)


def test_rate_limiter_honours_a_penalty():
    now = [0.0]
    limiter = RateLimiter([(10, 1.0)], clock=lambda: now[0])
    slept = []

    async def fake_sleep(duration):
        slept.append(duration)
        now[0] += duration

    async def run():
        original = asyncio.sleep
        asyncio.sleep = fake_sleep
        try:
            limiter.penalise(5.0)
            await limiter.acquire()
        finally:
            asyncio.sleep = original

    asyncio.run(run())
    assert slept == [pytest.approx(5.0)]


def test_a_riot_id_with_a_second_hash_is_refused():
    # given
    typed = "a#b#c"

    # when
    with pytest.raises(ValueError) as refused:
        split_riot_id(typed)

    # then
    assert "name#tag" in str(refused.value)


def _client(handler, **fields) -> RiotClient:
    defaults = {"riot_api_key": "test-key", "rate_short_requests": 10_000, "rate_long_requests": 10_000}
    return RiotClient(Settings(**{**defaults, **fields}), transport=httpx.MockTransport(handler))


def _naps(monkeypatch) -> list[float]:
    slept = []
    now = [0.0]

    async def nap(seconds):
        slept.append(seconds)
        now[0] += seconds

    monkeypatch.setattr("synergy.riot.client.asyncio.sleep", nap)
    monkeypatch.setattr(RateLimiter, "_now", lambda self: now[0])
    return slept


@pytest.mark.parametrize("header", ["0", "10", "600", "Wed, 21 Oct 2026 07:28:00 GMT"])
def test_an_endless_rate_limit_ends_in_an_error_after_a_generous_wait(monkeypatch, header):
    # given
    slept, asked = _naps(monkeypatch), []

    def handler(request):
        asked.append(request)
        return httpx.Response(429, headers={"Retry-After": header})

    async def main():
        async with _client(handler) as client:
            await client.match("NA1_1")

    # when
    with pytest.raises(RateLimited) as gave_up:
        asyncio.run(main())

    # then
    assert isinstance(gave_up.value, RiotApiError) and gave_up.value.status == 429
    assert len(asked) <= 21
    assert 150 <= sum(slept) <= 900


def test_a_name_with_reserved_characters_stays_inside_its_path_segment():
    # given
    asked = []

    def handler(request):
        asked.append(request.url.raw_path.decode())
        return httpx.Response(200, json={})

    async def main():
        async with _client(handler) as client:
            for name in ("a?b", "a/b", "..", "Mr. T"):
                await client.account_by_riot_id(name, "x")

    # when
    asyncio.run(main())

    # then
    prefix = "/riot/account/v1/accounts/by-riot-id"
    assert asked == [f"{prefix}/{name}/x" for name in ("a%3Fb", "a%2Fb", "%2E%2E", "Mr%2E%20T")]


def test_accounts_are_asked_through_asia_while_matches_stay_on_sea():
    # given
    hosts = []

    def handler(request):
        hosts.append(request.url.host)
        return httpx.Response(200, json={})

    async def main():
        async with _client(handler, platform="oc1", region="") as client:
            await client.account_by_puuid("p")
            await client.account_by_riot_id("a", "b")
            await client.match("OC1_1")

    # when
    asyncio.run(main())

    # then
    assert hosts == ["asia.api.riotgames.com", "asia.api.riotgames.com", "sea.api.riotgames.com"]


def test_a_malformed_key_is_refused_before_any_request_and_never_printed():
    # given
    async def main():
        async with _client(lambda request: httpx.Response(200, json={}), riot_api_key="RGAPI-secret\x0bjunk"):
            pass

    # when
    with pytest.raises(ValueError) as refused:
        asyncio.run(main())

    # then
    assert "secret" not in str(refused.value)


def test_a_request_that_can_never_be_sent_is_not_retried_and_hides_its_text(monkeypatch):
    # given
    slept = _naps(monkeypatch)

    def handler(request):
        raise httpx.LocalProtocolError("Illegal header value b'RGAPI-secret'")

    async def main():
        async with _client(handler) as client:
            await client.match("NA1_1")

    # when
    with pytest.raises(RiotApiError) as refused:
        asyncio.run(main())

    # then
    assert slept == [] and "secret" not in str(refused.value)


def test_a_slow_first_request_does_not_push_later_ones_over_the_limit():
    # given
    now, opened, inside, refused = [0.0], [None], [0], [0]
    client = _client(lambda request: None, rate_short_requests=20, rate_long_requests=100, rate_long_seconds=10.0)
    client._limiter._clock = lambda: now[0]

    async def nap(seconds):
        now[0] += seconds

    async def main():
        for number in range(240):
            await client._limiter.acquire()
            arrival = now[0] + (0.12 if number < 8 else 0.03)
            if opened[0] is None or arrival >= opened[0] + 1.0:
                opened[0], inside[0] = arrival, 0
            inside[0] += 1
            refused[0] += inside[0] > 20

    # when
    original, asyncio.sleep = asyncio.sleep, nap
    try:
        asyncio.run(main())
    finally:
        asyncio.sleep = original

    # then
    assert refused[0] == 0
