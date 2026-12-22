from synergy.api.shares import SHARE_DAYS, Shares, code_version, pair_puuids, pulled_since, query_key, stamp

START = 1_790_000_000


class _Table:
    def __init__(self):
        self.items = {}

    def get(self, pk, sk):
        found = self.items.get((pk, sk))
        return dict(found) if found else None

    def put(self, pk, sk, values):
        self.items[(pk, sk)] = dict(values)


def _found(score):
    return {"score": score, "players": [{"puuid": "me", "riot_id": "Me#NA1"}, {"puuid": "friend", "riot_id": "Friend#NA1"}], "remaining": 7, "share": "old"}


def test_a_pair_keeps_one_link_per_query_and_the_link_carries_the_result_and_its_version():
    # given
    tokens = iter(["first", "second"])
    now = {"t": START}
    shares = Shares(_Table(), clock=lambda: now["t"], token=lambda: next(tokens))
    query = ("pair", "Friend#NA1", "top", "jungle", "me")

    # when
    first = shares.save("user-1", query, _found(55.0), {"run": "r1", "players": {"me": "", "friend": "ready@1"}})
    now["t"] += 60
    again = shares.save("user-1", ("pair", " friend#na1 ", "TOP", "jungle", "me"), _found(57.0), {"run": "r1", "players": {"me": "", "friend": "ready@2"}})
    other = shares.save("user-2", query, _found(50.0), {"run": "r1", "players": {}})
    loaded = shares.load(first)

    # then
    assert first == again == "first" and other == "second"
    assert loaded["payload"] == {"score": 57.0, "players": _found(0)["players"]} and loaded["owner"] == "user-1" and loaded["at"] == START + 60
    assert loaded["version"] == {"run": "r1", "players": {"me": "", "friend": "ready@2"}}
    assert shares.find("user-1", query)["token"] == "first" and pair_puuids(loaded["payload"]) == ["me", "friend"]


def test_a_link_lapses_after_its_days_and_an_unknown_link_finds_nothing():
    # given
    now = {"t": START}
    shares = Shares(_Table(), clock=lambda: now["t"], token=lambda: "tok")
    shares.save("user-1", ("pair", "b", None, None, "me"), _found(55.0), {"run": "r1", "players": {}})

    # when
    now["t"] += SHARE_DAYS * 86400
    lapsed = shares.load("tok")

    # then
    assert lapsed is None and shares.load("missing") is None and shares.find("user-9", ("pair",)) is None


def test_the_version_stamp_changes_when_new_games_are_pulled():
    # given
    ready = {"status": "ready", "started": 100, "finished": 160, "expires": 2000}
    first = {"status": "requested", "started": 900}
    again = {"status": "failed", "started": 900, "served": 160, "served_until": 2000}

    # when
    stamps = [stamp(state, 1000) for state in (None, ready, first, again, {"status": "ready", "started": 100, "expires": 2000})]
    gone = [stamp(ready, 2000), stamp(again, 2000)]

    # then
    assert stamps == ["", "ready@160", "", "ready@160", "ready@100"] and gone == ["", ""]
    assert query_key(("pair", "A#NA1", None)) == query_key(("PAIR", " a#na1 ", ""))


def test_only_a_newer_finished_pull_counts_as_new_games_and_old_stamps_still_read():
    # given
    then = {"a": "ready@100", "b": "", "c": "requested@900", "d": "failed@50"}

    # when
    same = pulled_since(then, {"a": "", "b": "", "c": "", "d": ""})
    newer = pulled_since(then, {"a": "ready@101", "b": "ready@1", "c": "ready@950", "d": ""})

    # then
    assert same == [] and newer == ["a", "b", "c"]


def test_the_code_version_moves_with_python_sources_and_nothing_else(tmp_path):
    # given
    (tmp_path / "words").mkdir()
    source = tmp_path / "words" / "describe.py"
    source.write_text("LEAD = 'after an ally plate'\n")
    notes = tmp_path / "notes.txt"
    notes.write_text("first")
    before = code_version(tmp_path)

    # when
    notes.write_text("second")
    unchanged = code_version(tmp_path)
    source.write_text("LEAD = 'after an ally takes a plate'\n")
    changed = code_version(tmp_path)

    # then
    assert before == unchanged and changed != before and len(changed) == 12
