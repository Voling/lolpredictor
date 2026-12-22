import pytest
from fake_tables import FakeDynamo, MemoryTable

from synergy.api.accounts import CHARGED, DUPLICATE, FULL, DynamoTable

NOW = 1_790_000_000


def _tables():
    return {"memory": MemoryTable, "dynamo": lambda: DynamoTable("accounts", FakeDynamo(), pause=lambda seconds: None)}


@pytest.fixture(params=sorted(_tables()))
def table(request):
    return _tables()[request.param]()


def test_an_owner_is_claimed_once_and_only_its_holder_can_claim_it_again_or_release_it(table):
    # given
    first = table.claim("puuid#a", "owner", "user-1")

    # when
    stolen = table.claim("puuid#a", "owner", "user-2")
    repeated = table.claim("puuid#a", "owner", "user-1")
    table.release("puuid#a", "owner", "user-2")
    after_a_stranger = table.get("puuid#a", "owner")["owner"]
    table.release("puuid#a", "owner", "user-1")

    # then
    assert (first, stolen, repeated, after_a_stranger) == (True, False, True, "user-1")
    assert table.get("puuid#a", "owner") is None and table.claim("puuid#a", "owner", "user-2")


def test_a_reservation_holds_against_others_until_it_expires(table):
    # given
    first = table.reserve("puuid#a", "pending#3", "user-1", NOW, NOW + 900)

    # when
    early = table.reserve("puuid#a", "pending#3", "user-2", NOW + 900, NOW + 1800)
    renewed = table.reserve("puuid#a", "pending#3", "user-1", NOW + 10, NOW + 910)
    late = table.reserve("puuid#a", "pending#3", "user-2", NOW + 911, NOW + 1811)

    # then
    assert (first, early, renewed, late) == (True, False, True, True) and table.get("puuid#a", "pending#3")["owner"] == "user-2"


def test_a_charge_takes_its_exact_amount_once_per_request_and_never_passes_the_limit(table):
    # given
    first = table.charge("user#1", "duos#d", "request#a", 7, 10, NOW)

    # when
    repeated = table.charge("user#1", "duos#d", "request#a", 7, 10, NOW)
    over = table.charge("user#1", "duos#d", "request#b", 4, 10, NOW)
    last = table.charge("user#1", "duos#d", "request#c", 3, 10, NOW)

    # then
    assert (first, repeated, over, last) == (CHARGED, DUPLICATE, FULL, CHARGED)
    assert table.get("user#1", "duos#d")["used"] == 10 and table.get("user#1", "request#b") is None


def test_a_counter_adds_up_to_its_limit_and_gives_back(table):
    # given
    added = [table.add("user#1", "duos#d", amount, 5, NOW) for amount in (3, 3, 2)]

    # when
    back = table.add("user#1", "duos#d", -5, 10, NOW)

    # then
    assert added == [3, None, 5] and back == 0


def test_an_item_is_swapped_only_while_it_is_as_it_was_read(table):
    # given
    table.put("eval", "me", {"status": "running", "updated": 5})

    # when
    swaps = [
        table.put_if("eval", "me", {"status": "running", "updated": 6, "task": "a"}, {"status": "running", "updated": 5, "task": None}),
        table.put_if("eval", "me", {"status": "failed"}, {"status": "running", "updated": 6, "task": None}),
        table.put_if("eval", "me", {"status": "failed"}, {"task": "b"}),
        table.put_if("eval", "nobody", {"status": "failed"}, {"task": None}),
    ]

    # then
    found = table.get("eval", "me")
    assert swaps == [True, False, False, False] and (found["status"], found["updated"], found["task"]) == ("running", 6, "a")
    assert table.get("eval", "nobody") is None


def test_members_flags_raises_and_windows_keep_their_conditions(table):
    # given
    table.put("history", "me", {"job": "job-1"})

    # when
    collected = [table.collect("history", "me", ["done", "lost"], "NA1_1", {"job": "job-1"}), table.collect("history", "me", ["done"], "NA1_2", {"job": "job-0"})]
    flags = [table.flag("history", "me", "launched", "m-1", unless="sent"), table.flag("history", "me", "launched", "m-2"), table.flag("history", "nobody", "launched", "m-1")]
    raised = [table.raise_to("history", "me", "sent", 5, {"job": "job-1"}, also={"seen": 1}), table.raise_to("history", "me", "sent", 5), table.raise_to("history", "me", "sent", 9, {"job": "job-0"})]
    late = table.flag("history", "me", "launched", "m-1", unless="sent")
    windows = [table.start_window("limits", "w", 2, 5.5, None, 99), table.start_window("limits", "w", 1, 6.5, None, 99), table.add_to_window("limits", "w", 1, 3, 5.5), table.add_to_window("limits", "w", 1, 3, 5.5), table.add_to_window("limits", "w", 1, 9, 4.0), table.start_window("limits", "w", 1, 7.5, 5.5, 99)]

    # then
    assert collected[0]["done"] == collected[0]["lost"] == ["NA1_1"] and collected[1] is None
    assert flags == [True, False, False] and raised == [True, False, False] and late is False and table.get("history", "me")["seen"] == 1
    assert windows == [True, False, True, False, False, True] and table.get("limits", "w")["used"] == 1


def test_a_partition_is_read_whole_in_order_and_its_latest_rows_first(table):
    # given
    for index in range(5):
        table.put("recent", f"{index}", {"score": index, "note": "x"})
    table.put("other", "9", {"score": 9})

    # when
    whole, latest, partial = table.every("recent"), table.latest("recent", 2), table.latest("recent", 1, ("score",))
    table.delete("recent", "4")

    # then
    assert [row["sk"] for row in whole] == ["0", "1", "2", "3", "4"] and [row["score"] for row in latest] == [4, 3]
    assert partial == [{"sk": "4", "score": 4}] and table.get("recent", "4") is None
