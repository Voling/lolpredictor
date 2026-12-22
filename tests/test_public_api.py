import httpx
import pandas as pd
import pytest
from fake_tables import MemoryTable
from fastapi.testclient import TestClient

from synergy import config
from synergy.api import server
from synergy.api.accounts import LINK, RIOT_DOWN, UNREACHABLE, Accounts, AuthError, RiotAccounts, SignInUnavailable, request_key
from synergy.api.customs import SharedCustoms
from synergy.api.evaluate import EVAL, NAMES, READY, REQUESTED, Evaluations, name_key
from synergy.api.history import History
from synergy.api.limiter import RiotLimiter
from synergy.api.shares import Shares
from synergy.ml.score import SynergyService

SIGNED = [("GET", "/api/status"), ("GET", "/api/me"), ("GET", "/api/history"), ("GET", "/api/history/2026-01-01%23x"), ("POST", "/api/link/verify")]
LINKED, PLAIN = {"x-auth": "t-linked"}, {"x-auth": "t-plain"}


class _Verifier:
    def subject(self, token):
        if token == "t-outage":
            raise SignInUnavailable("We couldn't check your sign in. Try again in a moment.")
        if token not in ("t-linked", "t-plain"):
            raise AuthError("Sign in first.")
        return token.removeprefix("t-")


class _Site:
    def __init__(self, settings, monkeypatch):
        self.table, self.queued, self.asked = MemoryTable(), [], []
        self.answers = {"new#na1": "p-new", "other#na1": "p-other"}
        self.status = 200
        self.settings = settings
        settings.history_queue, settings.accounts_table, settings.model_store, settings.evaluated_store = "queue", "", "", ""
        monkeypatch.setattr(config, "_settings", settings)
        self.accounts = Accounts(self.table, self._riot(), daily=20, attempts=3, visitor_duos=20, anonymous_duos=3000)
        self.evaluations = Evaluations(self.table, self.accounts.riot, launch=self.queued.append, daily=50, per_user=10, per_visitor=10, visitor_budget=self.accounts.visitor_riot_calls)
        self.service = SynergyService(settings)
        self.service.model = object()
        self.service.profiles = pd.DataFrame(
            {"puuid": list("abcd"), "game_name": ["Ann", "Bob", "Cat", "Dan"], "tag_line": ["NA1"] * 4, "games": [5, 7, 2, 3], "winrate": [0.5] * 4, "main_position": ["TOP", "JUNGLE", "MIDDLE", "BOTTOM"]}
        ).set_index("puuid", drop=False)
        for name, value in {
            "_accounts": self.accounts,
            "_evaluations": self.evaluations,
            "_history": History(self.table),
            "_shares": Shares(self.table),
            "_customs": SharedCustoms(self.accounts.riot, self.table, 20),
            "_stored_customs": SharedCustoms(None, self.table, 20),
            "_verifier": _Verifier(),
        }.items():
            monkeypatch.setattr(server, name, value)
        monkeypatch.setattr(server, "get_service", lambda: self.service)
        self.table.put("user#linked", LINK, {"riot_id": "Ann#NA1", "puuid": "a", "verified": True})
        self.web = TestClient(server.create_app(public=True), raise_server_exceptions=False)

    def _riot(self):
        def answer(request):
            path = request.url.path
            self.asked.append(path)
            if self.status != 200:
                return httpx.Response(self.status)
            if path.endswith("/ids"):
                return httpx.Response(200, json=[])
            name, tag = path.rsplit("/", 2)[-2:]
            puuid = self.answers.get(f"{name}#{tag}".lower())
            return httpx.Response(200, json={"puuid": puuid, "gameName": name, "tagLine": tag}) if puuid else httpx.Response(404)

        return RiotAccounts(lambda: "key", "na1", "americas", RiotLimiter(MemoryTable(), "2000/1,20000/120"), httpx.Client(transport=httpx.MockTransport(answer)))

    def used(self, pk):
        return (self.table.get(pk, f"duos#{self.accounts.day()}") or {}).get("used", 0)

    def visitors(self):
        mine = [value["used"] for (pk, sk), value in self.table.items.items() if pk.startswith("visitor#") and sk.startswith("duos#")]
        return sum(mine), self.used("anonymous")

    def pair(self, b="Bob#NA1", headers=None, **params):
        return self.web.get("/api/pair", params={"b": b, **params}, headers=headers)

    def friends(self, *names, headers=None, **params):
        return self.web.get("/api/friends", params={"friends": list(names), **params}, headers=headers)


@pytest.fixture
def site(serving_settings, monkeypatch):
    return _Site(serving_settings, monkeypatch)


def test_the_public_app_mounts_exactly_the_public_routes():
    # given
    app = server.create_app(public=True)

    # when
    mounted = {(method, route.path) for route in app.routes for method in route.methods}

    # then
    assert mounted - {("HEAD", path) for _, path in mounted} == {
        ("GET", "/ready"),
        ("GET", "/api/status"),
        ("GET", "/api/me"),
        ("GET", "/api/evaluations"),
        ("GET", "/api/history"),
        ("GET", "/api/history/{check_id}"),
        ("POST", "/api/refresh"),
        ("GET", "/api/recent"),
        ("POST", "/api/link"),
        ("POST", "/api/link/verify"),
        ("GET", "/api/pair"),
        ("GET", "/api/shared/{share}"),
        ("GET", "/api/friends"),
    }


@pytest.mark.parametrize("headers, status", [({}, 401), ({"x-auth": "forged"}, 401), ({"x-auth": "t-outage"}, 503)])
def test_every_signed_route_refuses_a_missing_or_bad_token_and_says_unavailable_when_the_keys_cannot_be_read(site, headers, status):
    # given
    calls = [site.web.request(method, path, headers=headers) for method, path in SIGNED]

    # when
    calls.append(site.web.post("/api/link", json={"riot_id": "new#na1"}, headers=headers))
    if headers:
        calls += [site.pair(headers=headers), site.friends("Bob#NA1", headers=headers), site.web.post("/api/refresh", json={"riot_id": "Bob#NA1"}, headers=headers)]

    # then
    assert {response.status_code for response in calls} == {status} and site.asked == []


def test_a_signed_in_account_reads_only_its_own_history(site):
    # given
    site.pair(headers=LINKED)
    listed = site.web.get("/api/history", headers=LINKED).json()["checks"]

    # when
    path = f"/api/history/{listed[0]['id'].replace('#', '%23')}"
    mine, theirs = site.web.get(path, headers=LINKED), site.web.get(path, headers=PLAIN)

    # then
    assert len(listed) == 1 and mine.status_code == 200 and theirs.status_code == 404
    assert site.web.get("/api/history", headers=PLAIN).json()["checks"] == [] and site.web.get("/api/status", headers=PLAIN).json()["ready"] is True


def test_a_member_pays_one_for_a_duo_and_one_for_each_friend_and_repeats_are_free(site):
    # given
    pair = site.pair(headers=LINKED)
    after_pair = site.used("user#linked")

    # when
    friends = [site.friends("Bob#NA1", "Cat#NA1", "Dan#NA1", headers=LINKED) for _ in range(2)]
    site.pair(headers=LINKED)

    # then
    assert pair.status_code == 200 and pair.json()["score"] is not None and pair.json()["remaining"] == 19 and after_pair == 1
    assert [row["score"] is not None for row in friends[0].json()["friends"]] == [True] * 3
    assert [found.json()["remaining"] for found in friends] == [16, 16] and site.used("user#linked") == 4 and site.visitors() == (0, 0)


def test_a_signed_out_visitor_checks_duos_and_friends_within_the_visitor_limits(site):
    # given
    site.accounts.visitor_duos = 5

    # when
    pair = site.pair(a="Ann#NA1")
    friends = site.friends("Bob#NA1", "Cat#NA1", "Dan#NA1", me="Ann#NA1")
    counted = site.visitors()
    over = site.friends("Bob#NA1", "Cat#NA1", me="Ann#NA1")

    # then
    assert pair.status_code == friends.status_code == 200 and pair.json()["score"] is not None and "remaining" not in pair.json()
    assert counted == (4, 4) and over.status_code == 429 and "1 of 5 duo checks left today" in over.json()["detail"]
    assert site.visitors() == (4, 4) and site.asked == []


def test_a_friend_list_hidden_in_one_name_never_pays_for_the_real_list(site):
    # given
    names = ["ann#na1", "bob#na1", "cat#na1"]
    site.friends("|".join(names), headers=PLAIN, me="Dan#NA1")
    trick = site.used("user#plain")

    # when
    found = site.friends(*names, headers=PLAIN, me="Dan#NA1").json()

    # then
    assert trick == 0 and sum(row.get("score") is not None for row in found["friends"]) == 3 and found["remaining"] == 17
    assert request_key("friends", "d", "a|b") != request_key("friends", "d", "a", "b")


def test_a_linked_account_and_a_named_player_one_never_share_a_request(site):
    # given
    site.friends("Bob#NA1", "Cat#NA1", headers=LINKED)

    # when
    named = site.friends("Bob#NA1", headers=LINKED, me="Cat#NA1").json()

    # then
    assert named["remaining"] == 17 and len(site.web.get("/api/history", headers=LINKED).json()["checks"]) == 2


@pytest.mark.parametrize("headers", [PLAIN, None])
def test_a_friend_who_becomes_ready_later_the_same_day_is_paid_for_then_and_only_once(site, headers):
    # given
    def used():
        return site.used("user#plain") if headers else site.visitors()[0]

    asked = ("Bob#NA1", "new#na1")
    first = site.friends(*asked, headers=headers, me="Ann#NA1").json()
    waiting = [used(), site.friends(*asked, headers=headers, me="Ann#NA1") and used()]

    # when
    site.service.profiles.loc["c", ["game_name", "tag_line"]] = ["new", "na1"]
    later = [site.friends(*asked, headers=headers, me="Ann#NA1").json() for _ in range(2)]

    # then
    assert [row.get("pending", {}).get("status") for row in first["friends"]] == [None, REQUESTED] and waiting == [1, 1] and site.queued == ["p-new"]
    assert [row["score"] is not None for row in later[1]["friends"]] == [True, True] and used() == 2
    if headers:
        assert [found["remaining"] for found in later] == [18, 18]
    else:
        assert site.visitors() == (2, 2)


def test_a_late_friend_nobody_can_pay_for_is_refused_and_charges_nothing(site):
    # given
    site.accounts.daily = 2
    site.friends("Bob#NA1", "new#na1", headers=PLAIN, me="Ann#NA1")
    site.pair("Cat#NA1", headers=PLAIN, a="Ann#NA1")
    site.service.profiles.loc["d", ["game_name", "tag_line"]] = ["new", "na1"]

    # when
    refused = [site.friends("Bob#NA1", "new#na1", headers=PLAIN, me="Ann#NA1") for _ in range(2)]

    # then
    assert [found.status_code for found in refused] == [429, 429] and "0 of 2 duo checks left" in refused[0].json()["detail"]
    assert site.used("user#plain") == 2


def test_a_visitor_pays_for_a_name_riot_does_not_know_but_never_for_our_failure(site):
    # given
    unknown = site.pair("ghost#na1", a="Ann#NA1").json()
    after_unknown = site.visitors()

    # when
    site.status = 503
    outage = site.pair("new#na1", a="Ann#NA1").json()
    site.status = 401
    rejected = site.pair("new#na1", a="Ann#NA1").json()
    site.status = 200
    site.evaluations.store_size = lambda: 1 << 62
    full = site.pair("other#na1", a="Ann#NA1").json()

    # then
    assert "doesn't know" in unknown["pending"]["message"] and after_unknown == (1, 1)
    assert (outage["pending"]["message"], rejected["pending"]["message"]) == (UNREACHABLE, RIOT_DOWN) and "store is full" in full["pending"]["message"]
    assert site.visitors() == (1, 1)


def test_a_name_riot_does_not_know_is_not_looked_up_again_and_lookups_that_miss_run_out(site):
    # given
    for _ in range(3):
        site.friends("ghost#na1", "Bob#NA1", headers=PLAIN, me="Ann#NA1")
    looked_up = lambda: sum("/by-riot-id/" in path for path in site.asked)
    repeated = looked_up()

    # when
    for index in range(30):
        site.web.post("/api/refresh", json={"riot_id": f"ghost{index}#na1"}, headers=PLAIN)
    refused = site.pair("new#na1", headers=PLAIN, a="Ann#NA1").json()["pending"]
    other = site.pair("new#na1", headers=LINKED).json()["pending"]

    # then
    assert repeated == 1 and looked_up() == 21 and refused["status"] == "refused" and "new players a day" in refused["message"]
    assert other["status"] == REQUESTED and site.used("user#plain") == 1


def test_input_errors_keep_their_words_while_our_own_reach_the_server_log_and_answer_500(site, monkeypatch):
    # given
    position = site.pair(headers=LINKED, a_position="roof")
    clash = site.pair(headers=LINKED, a_position="jungle")
    broken_name = site.pair("Bob#", headers=LINKED)

    def broken(*args, **kwargs):
        raise ValueError("Expecting value: line 1 column 1 (char 0)")

    # when
    monkeypatch.setattr(site.service, "pair_score", broken)
    failed = site.pair(headers=LINKED)
    with pytest.raises(ValueError) as escaped:
        TestClient(site.web.app).get("/api/pair", params={"b": "Bob#NA1"}, headers=LINKED)

    # then
    assert [found.status_code for found in (position, clash, broken_name)] == [400] * 3
    assert "unknown position 'roof'" in position.json()["detail"] and "both play jungle" in clash.json()["detail"] and "name#tag" in broken_name.json()["detail"]
    assert failed.status_code == 500 and "Expecting value" not in failed.text and site.used("user#linked") == 0
    assert "Expecting value" in str(escaped.value)


@pytest.mark.parametrize("name", ["a#b#c", "#x", "x#"])
def test_a_riot_id_that_cannot_be_read_is_an_input_error_on_every_route(site, serving_settings, name):
    # given
    local = TestClient(server.create_app(public=False), raise_server_exceptions=False)
    path = name.replace("#", "%23")

    # when
    public = [
        site.pair(name, headers=LINKED),
        site.pair(headers=LINKED, a=name),
        site.pair(name, a="Ann#NA1"),
        site.pair(a=name),
        site.friends("Bob#NA1", headers=PLAIN, me=name),
        site.friends("Bob#NA1", me=name),
        site.web.post("/api/refresh", json={"riot_id": f"{name} "}),
        site.web.post("/api/link", json={"riot_id": f"{name} "}, headers=PLAIN),
    ]
    own = [
        local.get(f"/api/players/{path}"),
        local.get(f"/api/partners/{path}"),
        local.get("/api/pair", params={"a": "Ann#NA1", "b": name}),
        local.get("/api/friends", params={"me": name, "friends": ["Bob#NA1"]}),
        local.post("/api/team", json={"players": ["Ann#NA1", name]}),
        local.post("/api/lineup", json={"players": {"top": name, "jungle": "Bob#NA1", "mid": "Cat#NA1", "bot": "Dan#NA1", "support": "Ann#NA1"}}),
    ]

    # then
    assert [found.status_code for found in public + own] == [400] * 14 and all("name#tag" in found.json()["detail"] for found in public + own)
    assert site.asked == [] and site.visitors() == (0, 0) and site.used("user#linked") == 0


def test_an_unreadable_friend_is_a_row_of_its_own_and_costs_nothing(site):
    # given
    names = ("Bob#NA1", "a#b#c")

    # when
    found = site.friends(*names, headers=PLAIN, me="Ann#NA1")

    # then
    assert found.status_code == 200 and found.json()["remaining"] == 19
    assert [(row["riot_id"], row.get("score") is not None) for row in found.json()["friends"]] == [("Bob#NA1", True), ("a#b#c", False)]


def test_a_duo_scored_without_all_its_customs_is_checked_again_and_a_whole_one_until_a_new_custom_appears(site, monkeypatch):
    # given
    answers, scored, real = [([], False), ([], True), ([], True), ([], False), ([{"match_id": "NA1_9", "seats": []}], True)], [], site.service.pair_score

    class _Source:
        def between(self, left, right):
            return answers.pop(0) if answers else ([], True)

    def counted(*args, customs, **kwargs):
        customs("a", "b")
        scored.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(server, "_customs", _Source())
    monkeypatch.setattr(site.service, "pair_score", counted)

    # when
    runs = []
    for _ in range(5):
        found = site.pair(headers=LINKED).json()
        runs.append((len(scored), found["share"], found["remaining"]))

    # then
    assert [count for count, _, _ in runs] == [1, 2, 2, 2, 3] and len({share for _, share, _ in runs}) == 1
    assert {remaining for _, _, remaining in runs} == {19} and site.web.get(f"/api/shared/{runs[0][1]}").json()["score"] is not None


def test_a_share_link_outlives_a_new_model_a_failed_refresh_and_a_lapsed_result_and_ends_only_with_new_games(site, monkeypatch):
    # given
    now = int(site.accounts.clock())
    site.table.put(EVAL, "b", {"status": READY, "riot_id": "Bob#NA1", "started": now - 90, "updated": now, "finished": now - 60, "expires": now + 1000})
    token = site.pair(headers=LINKED).json()["share"]

    def opened():
        return site.web.get(f"/api/shared/{token}").json()

    # when
    monkeypatch.setattr(server, "CODE", "another build")
    after_deploy = opened()
    site.table.put(EVAL, "b", {"status": "failed", "started": now, "served": now - 60, "served_until": now + 1000})
    after_failure = opened()
    site.table.delete(EVAL, "b")
    after_expiry = opened()
    site.table.put(EVAL, "b", {"status": READY, "started": now, "finished": now + 60, "expires": now + 9000})
    after_new_games = opened()

    # then
    assert all(found["score"] is not None and "expired" not in found for found in (after_deploy, after_failure, after_expiry))
    assert after_new_games["expired"] is True and [player["riot_id"] for player in after_new_games["players"]] == ["Bob#NA1"]


def test_a_visitor_can_refresh_and_the_name_never_reaches_another_riot_path(site):
    # given
    site.table.put(NAMES, name_key("Bob#NA1"), {"puuid": "b"})
    site.answers["bob#na1"] = "b"

    # when
    dots = [site.pair("..#x", a="Ann#NA1"), site.pair("Bob#NA1", a="..#x"), site.web.post("/api/refresh", json={"riot_id": ".#.."})]
    asked = list(site.asked)
    refreshed = site.web.post("/api/refresh", json={"riot_id": "Bob#NA1"}).json()

    # then
    assert asked == [] and dots[0].json()["pending"]["message"] == dots[1].json()["detail"] == dots[2].json()["detail"] == "Enter your Riot ID as name#tag."
    assert refreshed["pending"]["status"] == REQUESTED and site.queued == ["b"]
    assert refreshed["message"].startswith("We're pulling Bob#NA1's newest games now.")
