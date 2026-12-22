import json

import pytest
from fastapi.testclient import TestClient

from synergy.api import jobs
from synergy.api.accounts import UNREACHABLE, LinkError, LocalTable, RateLimited
from synergy.api.downloads import ATTEMPTS
from synergy.api.evaluate import EVAL, FAILED, JOBS, READY, REQUESTED, RUNNING
from synergy.config import Settings


class _Sqs:
    def __init__(self):
        self.sent, self.held, self.refuse = [], [], ()

    def send_message(self, QueueUrl, MessageBody):
        self.sent.append((QueueUrl, json.loads(MessageBody)))

    def send_message_batch(self, QueueUrl, Entries):
        self.sent += [(QueueUrl, json.loads(entry["MessageBody"])) for entry in Entries if entry["Id"] not in self.refuse]
        return {"Failed": [{"Id": entry["Id"]} for entry in Entries if entry["Id"] in self.refuse]}

    def change_message_visibility(self, QueueUrl, ReceiptHandle, VisibilityTimeout):
        self.held.append((QueueUrl, ReceiptHandle))


class _Riot:
    def __init__(self):
        self.ids, self.broken = ["NA1_1", "NA1_2"], {}

    def match_ids(self, puuid, kind, count=100):
        if "ids" in self.broken:
            raise self.broken["ids"]
        return self.ids

    def game(self, match_id):
        if match_id in self.broken:
            raise self.broken[match_id]
        return {}, {}


class _Store:
    cap_bytes = 1

    def __init__(self):
        self.games = set()

    def has(self, match_id):
        return match_id in self.games

    def write(self, match_id, match, timeline):
        self.games.add(match_id)


@pytest.fixture
def parts(monkeypatch):
    found = object.__new__(jobs.Parts)
    found.settings = Settings(history_queue="history", downloads_queue="downloads", evaluate_queue="evaluate", history_retries=2, game_retries=3, evaluated_store="s3://evaluated")
    found.sqs, found.table, found.riot, found.store = _Sqs(), LocalTable(), _Riot(), _Store()
    monkeypatch.setattr(jobs, "_parts", found)
    monkeypatch.setattr(jobs, "store_size", lambda settings, table: 0)
    found.table.put(EVAL, "me", {"status": REQUESTED, "riot_id": "Me#NA1", "started": 1, "updated": 1})
    found.web = TestClient(jobs.create_jobs_app(), raise_server_exceptions=False)
    return found


def _event(*bodies):
    return {"Records": [{"messageId": f"m-{index}", "receiptHandle": f"r-{index}", "body": json.dumps(body)} for index, body in enumerate(bodies)]}


def test_a_request_becomes_downloads_and_the_last_download_hands_the_player_to_the_evaluator(parts):
    # given
    listed = parts.web.post("/history", json=_event({"puuid": "me"})).json()
    queued = [body for url, body in parts.sqs.sent if url == "downloads"]

    # when
    done = parts.web.post("/downloads", json=_event(*queued)).json()

    # then
    assert listed == done == {"batchItemFailures": []} and [body["match_id"] for body in queued] == ["NA1_1", "NA1_2"]
    assert parts.sqs.sent[-1] == ("evaluate", {"puuid": "me"}) and parts.store.games == {"NA1_1", "NA1_2"}


def test_failed_downloads_are_handed_back_to_the_queue_and_held_there(parts):
    # given
    parts.web.post("/history", json=_event({"puuid": "me"}))
    queued = [body for _, body in parts.sqs.sent]
    parts.riot.broken = {"NA1_1": LinkError(UNREACHABLE), "NA1_2": RateLimited(9.0)}

    # when
    answer = parts.web.post("/downloads", json=_event(*queued))

    # then
    assert answer.json() == {"batchItemFailures": [{"itemIdentifier": "m-0"}, {"itemIdentifier": "m-1"}]}
    assert parts.sqs.held == [("downloads", "r-0"), ("downloads", "r-1")]


def test_downloads_that_were_not_all_queued_hand_the_request_back(parts):
    # given
    parts.sqs.refuse = ("1",)

    # when
    answer = parts.web.post("/history", json=_event({"puuid": "me"}))

    # then
    assert answer.json() == {"batchItemFailures": [{"itemIdentifier": "m-0"}]} and parts.sqs.held == [("history", "r-0")]
    with pytest.raises(RuntimeError):
        parts.send([{"puuid": "me"}, {"puuid": "me"}])


def test_each_route_gives_up_after_its_own_number_of_tries(parts):
    # given
    parts.table.put(EVAL, "you", {"status": RUNNING, "step": "fetching", "started": 1, "updated": 1})
    parts.table.put(JOBS, "you", {"job": "j", "started": 1, "total": 1, "expected": 1})
    parts.riot.broken = {"ids": LinkError(UNREACHABLE), "NA1_1": LinkError(UNREACHABLE)}
    game = _event({"puuid": "you", "job": "j", "match_id": "NA1_1"})
    game["Records"][0]["messageId"] = "g-0"

    # when
    histories = [len(parts.web.post("/history", json=_event({"puuid": "me"})).json()["batchItemFailures"]) for _ in range(2)]
    downloads = [len(parts.web.post("/downloads", json=game).json()["batchItemFailures"]) for _ in range(3)]

    # then
    assert histories == [1, 0] and downloads == [1, 1, 0]
    assert parts.table.get(EVAL, "me")["status"] == parts.table.get(EVAL, "you")["status"] == FAILED
    assert parts.table.get(ATTEMPTS, "m-0")["used"] == 2 and parts.table.get(ATTEMPTS, "g-0")["used"] == 3


def test_a_request_delivered_twice_is_queued_once_and_a_replay_after_the_result_changes_nothing(parts):
    # given
    parts.web.post("/history", json=_event({"puuid": "me"}))
    before = len(parts.sqs.sent)
    copy = _event({"puuid": "me"})
    copy["Records"][0]["messageId"] = "copy"

    # when
    parts.web.post("/history", json=copy)
    parts.table.put(EVAL, "me", {"status": READY, "started": 1, "finished": 9})
    replayed = parts.web.post("/history", json=copy).json()

    # then
    assert len(parts.sqs.sent) == before and replayed == {"batchItemFailures": []} and parts.table.get(EVAL, "me")["status"] == READY


def test_the_sweep_route_asks_for_a_quiet_player_on_the_history_queue(parts):
    # given
    quiet = parts.table.get(EVAL, "me")

    # when
    tally = parts.web.post("/sweep", json={}).json()

    # then
    assert quiet["updated"] == 1 and tally == {"live": 0, "asked_again": 1, "failed": 0} and parts.sqs.sent == [("history", {"puuid": "me"})]
