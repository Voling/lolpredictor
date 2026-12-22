import json
import logging
import math
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Path, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ..cache import get_cache
from ..config import get_settings
from ..features.outsider import corpus_quantiles, outsider_pair, outsider_profile
from ..features.positions import parse_position
from ..ml import score
from ..ml.score import UNKNOWN_NOTE, PairingError, UnknownPlayer, epoch_of, get_service, reload_service, riot_id
from ..ml.serving import champions_of, warm
from ..pipeline import served_summary
from ..riot.routing import split_riot_id
from .accounts import Accounts, AuthError, BadRiotId, Busy, DynamoTable, LinkError, QuotaExceeded, RiotBusy, RiotRefused, cognito_verifier, request_key, riot_id_of
from .artifacts import bucket_of, current_run, fetch_run
from .customs import SharedCustoms
from .evaluate import EVAL, GIB, READY, Evaluations, queued_state, shape, store_size, unchanged
from .history import History, duo_view, public, summary_of
from .limiter import riot_client
from .shares import Shares, code_version, pair_puuids, pulled_since, stamp

logger = logging.getLogger(__name__)
LIMIT = 40
POSITION = 12
CHECK_ID = 80
SHARE_ID = 24
RUN_SECONDS = 60
RECENT_CACHE = "public, max-age=30"
_accounts: Accounts | None = None
_customs: SharedCustoms | None = None
_stored_customs: SharedCustoms | None = None
_evaluations: Evaluations | None = None
_history: History | None = None
_shares: Shares | None = None
_run_seen: tuple[float, str | None] | None = None
_verifier = None


def finite(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    return value


class FiniteJSON(JSONResponse):
    def render(self, content) -> bytes:
        return json.dumps(finite(content), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


class TeamRequest(BaseModel):
    players: list[str] = Field(min_length=2, max_length=5)


class LineupRequest(BaseModel):
    players: dict[str, str] = Field(min_length=5, max_length=5)


class LinkRequest(BaseModel):
    riot_id: str = Field(min_length=3, max_length=LIMIT)


class RefreshRequest(BaseModel):
    riot_id: str = Field(min_length=3, max_length=LIMIT)


def get_accounts() -> Accounts:
    global _accounts
    if _accounts is None:
        settings = get_settings()
        table = DynamoTable(settings.accounts_table)
        _accounts = Accounts(
            table,
            riot_client(settings, table),
            settings.daily_duos,
            settings.link_attempts,
            visitor_duos=settings.visitor_duos,
            anonymous_duos=settings.anonymous_duos,
            visitor_riot_budget=settings.visitor_riot_budget,
        )
    return _accounts


def get_customs() -> SharedCustoms:
    global _customs
    if _customs is None:
        settings = get_settings()
        accounts = get_accounts()
        _customs = SharedCustoms(accounts.riot, DynamoTable(settings.accounts_table), settings.target_minute)
    return _customs


def get_stored_customs() -> SharedCustoms:
    global _stored_customs
    if _stored_customs is None:
        settings = get_settings()
        _stored_customs = SharedCustoms(None, DynamoTable(settings.accounts_table), settings.target_minute)
    return _stored_customs


class _Customs:
    def __init__(self, source):
        self.source, self.found = source, None

    def __call__(self, left: str, right: str) -> list[dict]:
        self.found = None
        try:
            games, complete = self.source().between(left, right)
        except Exception:
            logger.exception("customs lookup failed")
            return []
        if complete:
            self.found = [str(game["match_id"]) for game in games]
        else:
            logger.info("customs between %s and %s are incomplete this time", left[:8], right[:8])
        return games

    def same(self, version: dict, puuids: list[str]) -> bool:
        if "customs" not in version:
            return True
        if version["customs"] is None or len(puuids) != 2:
            return False
        self(*puuids)
        return self.found is None or self.found == version["customs"]


def _queue_evaluation(puuid: str) -> None:
    import json

    import boto3

    boto3.client("sqs").send_message(QueueUrl=get_settings().history_queue, MessageBody=json.dumps({"puuid": puuid}))


def get_evaluations() -> Evaluations:
    global _evaluations
    if _evaluations is None:
        settings = get_settings()
        accounts = get_accounts()
        table = DynamoTable(settings.accounts_table)
        _evaluations = Evaluations(
            table,
            accounts.riot,
            launch=_queue_evaluation if settings.history_queue else None,
            store_size=(lambda: store_size(settings, table)) if settings.evaluated_store else (lambda: 0),
            cap_bytes=settings.evaluated_cap_gb * GIB,
            daily=settings.daily_evaluations,
            per_user=settings.user_evaluations,
            per_visitor=settings.visitor_evaluations,
            visitors_daily=settings.anonymous_evaluations,
            visitor_budget=accounts.visitor_riot_calls,
        )
    return _evaluations


def _pending(user: str, name: str) -> dict | None:
    if not get_settings().history_queue:
        return None
    message, unknown = None, {}
    try:
        get_evaluations().refuse(user, name)
    except (LinkError, QuotaExceeded) as exc:
        message = str(exc)
        if isinstance(exc, (RiotRefused, BadRiotId)):
            unknown = {"unknown": True}
    except RiotBusy:
        raise
    except Exception:
        logger.exception("could not request an evaluation")
        return None
    return {**shape(get_evaluations().lookup(name), name, message), **unknown}


def _refresh(user: str, name: str) -> dict:
    if "#" in name:
        name = riot_id_of(name)
    service = _ready()
    latest = None
    try:
        profile = service.resolve(name)
        latest, name = epoch_of(profile.get("latest_game")), riot_id(profile)
    except UnknownPlayer:
        pass
    message = None
    try:
        get_evaluations().refresh(user, name, latest)
    except (LinkError, QuotaExceeded) as exc:
        message = str(exc)
    return {"message": message, "pending": shape(get_evaluations().lookup(name), name, message)}


def get_history() -> History:
    global _history
    if _history is None:
        _history = History(DynamoTable(get_settings().accounts_table))
    return _history


def get_shares() -> Shares:
    global _shares
    if _shares is None:
        _shares = Shares(DynamoTable(get_settings().accounts_table))
    return _shares


def _current_run() -> str | None:
    global _run_seen
    settings = get_settings()
    run = settings.served_run()
    if run or not settings.model_store:
        return run
    if _run_seen is None or time.time() - _run_seen[0] > RUN_SECONDS:
        import boto3

        _run_seen = (time.time(), current_run(boto3.client("s3"), bucket_of(settings.model_store)))
    return _run_seen[1]


CODE = code_version(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _version(puuids: list[str]) -> dict:
    return {"run": _current_run(), "code": CODE, "players": {puuid: stamp(get_evaluations().status(puuid), time.time()) for puuid in puuids}}


def _pair_names(payload: dict) -> str:
    return " + ".join(str(player.get("riot_id")) for player in payload.get("players", []))


def _viewer(x_auth: str | None, owner: str) -> str:
    if not x_auth:
        return "anonymous"
    try:
        return "owner" if get_verifier().subject(x_auth) == owner else "account"
    except (AuthError, Busy):
        return "anonymous"


def _shared_pair(x_auth: str | None, query: tuple, check, name: str | None = None, customs: _Customs | None = None) -> dict:
    user = get_verifier().subject(x_auth)
    linked = get_accounts().linked_puuid(user)
    one = linked if linked and not name else riot_id_of(name or "")
    return _saved_pair(user, (*query, one), check, _Member(user, linked).left, customs)


def _fresh(saved: dict | None, customs: _Customs | None) -> bool:
    if saved is None:
        return False
    puuids, version = pair_puuids(saved["payload"]), dict(saved["version"])
    same = {name: value for name, value in version.items() if name != "customs"} == _version(puuids)
    return same and (customs is None or customs.same(version, puuids))


def _saved_pair(owner: str, query: tuple, check, left=dict, customs: _Customs | None = None) -> dict:
    shares = get_shares()
    try:
        saved = shares.find(owner, query)
        fresh = _fresh(saved, customs)
    except Exception:
        logger.exception("could not read the saved pair")
        saved, fresh = None, False
    if fresh:
        logger.info("share served share=%s viewer=owner pair=%s age=%ds", saved["token"], _pair_names(saved["payload"]), int(time.time()) - saved["at"])
        return {**saved["payload"], "share": saved["token"], **left()}
    found = check()
    if found.get("interaction"):
        try:
            version = {**_version(pair_puuids(found)), **({} if customs is None else {"customs": customs.found})}
            found["share"] = shares.save(owner, query, found, version)
        except Exception:
            logger.exception("could not save the pair for sharing")
    return found


def _open_share(share: str, x_auth: str | None) -> dict:
    saved = get_shares().load(share)
    if saved is None:
        raise HTTPException(404, "This link has expired. Ask for a new one.")
    payload = saved["payload"]
    pulled = pulled_since(saved["version"].get("players", {}), _version(pair_puuids(payload))["players"])
    if pulled:
        logger.info("share expired share=%s pair=%s", share, _pair_names(payload))
        return {"expired": True, "players": [player for player in payload["players"] if player["puuid"] in pulled], "positions": payload.get("positions"), "shared_at": saved["at"]}
    logger.info("share served share=%s viewer=%s pair=%s age=%ds", share, _viewer(x_auth, saved["owner"]), _pair_names(payload), int(time.time()) - saved["at"])
    return {**payload, "shared_at": saved["at"]}


def _save_check(user: str, kind: str, request: str, found: dict, duos: list[dict], mine: bool | None = None) -> None:
    try:
        get_history().save(user, kind, request, found, duos, mine)
    except Exception:
        logger.exception("could not save the check")


def _past_checks(user: str) -> dict:
    link = get_accounts().link(user)
    linked = link.get("riot_id") if link.get("verified") else None
    return {"checks": get_history().list(user, linked=linked), "linked": bool(linked)}


def _duos(remember, found: dict, me: str, service) -> list[dict]:
    try:
        return remember(found, me, service)
    except Exception:
        logger.exception("could not describe the duo")
        return []


def _requeue_stale(puuid: str) -> None:
    settings = get_settings()
    if not settings.history_queue:
        return
    table = DynamoTable(settings.accounts_table)
    state = table.get(EVAL, puuid) or {}
    if state.get("status") != READY:
        return
    now = int(time.time())
    if table.put_if(EVAL, puuid, queued_state(state, now, ("by", "attempts", "refunded"), started=now), unchanged(state)):
        _queue_evaluation(puuid)
        logger.info("queued %s again for the served model", puuid[:8])


def get_verifier():
    global _verifier
    if _verifier is None:
        _verifier = cognito_verifier(get_settings())
    return _verifier


def _ready():
    try:
        service = _load_service()
    except Exception:
        logger.exception("could not load the model")
        raise HTTPException(503, "The model is not ready yet. Try again later.")
    if not service.ready:
        raise HTTPException(503, "The model is not ready yet. Try again later.")
    settings = get_settings()
    if getattr(service, "evaluated", None) is None and settings.evaluated_store and settings.accounts_table:
        import boto3

        from ..ml.evaluated import EvaluatedPlayers

        service.evaluated = EvaluatedPlayers(DynamoTable(settings.accounts_table), boto3.client("s3"), settings.evaluated_store.removeprefix("s3://").split("/", 1)[0])
        service.on_stale = _requeue_stale
    return service


def _handle(call):
    try:
        return call()
    except AuthError as exc:
        raise HTTPException(401, str(exc)) from exc
    except QuotaExceeded as exc:
        raise HTTPException(429, str(exc)) from exc
    except Busy as exc:
        raise HTTPException(503, str(exc)) from exc
    except LinkError as exc:
        raise HTTPException(400, str(exc)) from exc
    except UnknownPlayer as exc:
        raise HTTPException(404, f"We can't find {exc} in our data. Check the name and tag.") from exc
    except PairingError as exc:
        raise HTTPException(400, str(exc)) from exc


def _readable(names=(), positions=()) -> None:
    try:
        for name in names:
            if "#" in (name or ""):
                split_riot_id(name)
        for position in positions:
            if position:
                parse_position(position)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


class _Member:
    def __init__(self, user: str, linked: str | None = None):
        self.owner, self.linked = user, linked

    def spend(self, count: int, request: str, day: str) -> tuple[int, bool]:
        return get_accounts().spend(self.owner, count, request, day)

    def refund(self, count: int, request: str, day: str, paid: int = 0) -> None:
        get_accounts().refund(self.owner, count, request, day, paid)

    def pay_rest(self, owed: int, request: str, day: str) -> int:
        return get_accounts().pay_rest(self.owner, owed, request, day)

    def keep(self, kind: str, request: str, found: dict, duos: list[dict], me: str) -> None:
        _save_check(self.owner, kind, request, found, duos, None if self.linked is None else self.linked in {me, *pair_puuids(found)})

    def left(self, remaining: int | None = None) -> dict:
        return {"remaining": get_accounts().status(self.owner)["remaining"] if remaining is None else remaining}

    def kept(self, pendings: list) -> int:
        return 0


class _Visitor:
    def __init__(self, visitor: str):
        self.owner = visitor

    def spend(self, count: int, request: str, day: str) -> tuple[int, bool]:
        return 0, get_accounts().visitor_spend(self.owner, count, request, day)

    def refund(self, count: int, request: str, day: str, paid: int = 0) -> None:
        get_accounts().visitor_refund(self.owner, count, request, day, paid)

    def pay_rest(self, owed: int, request: str, day: str) -> int:
        return get_accounts().visitor_pay_rest(self.owner, owed, request, day)

    def keep(self, kind: str, request: str, found: dict, duos: list[dict], me: str) -> None:
        logger.info("visitor check kind=%s players=%s", kind, " + ".join(str(name) for name in summary_of(kind, found)["names"]))

    def left(self, remaining: int | None = None) -> dict:
        return {}

    def kept(self, pendings: list) -> int:
        return sum(1 for pending in pendings if pending and pending.get("unknown"))


def _metered(token: str | None, query: tuple, count: int, call, unscored=lambda found: 0, remember=lambda found, me, service: [], name: str | None = None) -> dict:
    user = get_verifier().subject(token)
    accounts = get_accounts()
    linked = accounts.linked_puuid(user)
    member = _Member(user, linked)
    service = _ready()
    if name or linked is None:
        name = riot_id_of(name or "")
        return _scored(member, _resolved(name), service, (*query, name), count, call, unscored, remember)
    if linked not in service.profiles.index and service.adopt_puuid(linked) is None:
        pending = _pending(user, accounts.link(user).get("riot_id") or linked)
        if pending:
            return {"score": None, "pending": pending, "remaining": accounts.status(user)["remaining"]}
        raise LinkError("Your Riot account isn't in our data yet.")
    return _scored(member, lambda service: linked, service, (*query, linked), count, call, unscored, remember)


def _visited(visitor: str, name: str | None, query: tuple, count: int, call, unscored=lambda found: 0, remember=lambda found, me, service: []) -> dict:
    name = riot_id_of(name or "")
    return _scored(_Visitor(visitor), _resolved(name), _ready(), query, count, call, unscored, remember)


def _resolved(name: str):
    return lambda service: service.resolve(name)["puuid"]


def _pending_refunded(asker, name: str, charged: int, request: str, day: str) -> dict | None:
    pending = None
    try:
        pending = _pending(asker.owner, name)
        return pending
    finally:
        if charged:
            asker.refund(charged - asker.kept([pending]), request, day)


def _scored(asker, anchor, service, query: tuple, count: int, call, unscored, remember) -> dict:
    day = get_accounts().day()
    request = request_key(query[0], day, *query[1:])
    left, charged = asker.spend(count, request, day)
    try:
        me = anchor(service)
        found = call(me, service)
    except UnknownPlayer as exc:
        pending = _pending_refunded(asker, str(exc), count if charged else 0, request, day)
        if pending:
            return {"score": None, "pending": pending, **asker.left()}
        raise
    except Exception:
        if charged:
            asker.refund(count, request, day)
        raise
    pendings = []
    try:
        if get_settings().history_queue:
            for row in found.get("friends", []):
                if row.get("note") == UNKNOWN_NOTE and row.get("riot_id"):
                    pending = _pending(asker.owner, row["riot_id"])
                    if pending:
                        pendings.append(pending)
                        row["pending"] = pending
                        row["note"] = pending.get("message") or row["note"]
    except Exception:
        if charged:
            asker.refund(count - asker.kept(pendings), request, day)
        raise
    back = unscored(found) - asker.kept(pendings)
    if not charged:
        left -= asker.pay_rest(count - back, request, day)
    elif back:
        asker.refund(back, request, day, count - back)
        left += back
    duos = _duos(remember, found, me, service)
    asker.keep(query[0], request, found, duos, me)
    if charged and duos:
        try:
            get_accounts().remember([public(duo) for duo in duos])
        except Exception:
            logger.exception("could not remember the duo")
    return {**found, **asker.left(left)}


_unstamped = False


def _address(request: Request) -> str:
    global _unstamped
    stamped = request.headers.get("x-viewer-ip")
    if stamped:
        return stamped
    if not _unstamped:
        _unstamped = True
        logger.warning("no x-viewer-ip header, visitors are counted by the connection address")
    return request.client.host if request.client else "unknown"


def _visitor(request: Request) -> str:
    return get_accounts().visitor(_address(request))


def _visitor_pair(visitor: str, a: str | None, b: str, a_position: str | None, b_position: str | None) -> dict:
    query, customs = ("pair", a, b, a_position, b_position), _Customs(get_stored_customs)

    def check() -> dict:
        return _visited(visitor, a, query, 1, lambda me, service: service.pair_score(me, b, a_position, b_position, details=False, customs=customs), remember=_remember_pair)

    return _saved_pair(visitor, query, check, customs=customs)


def _unscored_friends(found: dict) -> int:
    return sum(1 for row in found["friends"] if row.get("score") is None)


def seat_memory(profile, position: str, prefix: str, settings) -> dict:
    return {
        f"{prefix}_name": riot_id(profile),
        f"{prefix}_champions": ",".join(champions_of(profile["puuid"], position, settings)) or None,
        f"{prefix}_tier": profile.get("tier"),
        f"{prefix}_division": profile.get("division"),
        f"{prefix}_position": position,
    }


def _memory(me_profile, me_position: str, friend_profile, friend_position: str, score: float, gold: float, minute: int) -> dict:
    settings = get_settings()
    return {
        **seat_memory(me_profile, me_position, "left", settings),
        **seat_memory(friend_profile, friend_position, "right", settings),
        "score": round(float(score), 1),
        "gold": round(float(gold), 1),
        "minute": int(minute),
    }


def _remember_pair(found: dict, me: str, service) -> list[dict]:
    interaction = found.get("interaction")
    if not interaction:
        return []
    friend = service.resolve(found["players"][1]["riot_id"])
    return [_memory(service.profiles.loc[me], interaction["positions"]["left"], friend, interaction["positions"]["right"], interaction["score"], interaction["edge"]["total"], interaction["minute"])]


def _remember_friends(found: dict, me: str, service) -> list[dict]:
    own = found["me"]
    return [
        _memory(service.profiles.loc[me], own["position"], service.resolve(row["riot_id"]), row["position"], row["score"], row["total"], own["minute"])
        for row in found["friends"]
        if row.get("score") is not None
    ]


def _public_routes(app: FastAPI) -> None:
    @app.get("/api/me")
    def me(x_auth: str | None = Header(None)):
        return _handle(lambda: get_accounts().status(get_verifier().subject(x_auth)))

    @app.get("/api/evaluations")
    def evaluations(names: str = Query("", max_length=LIMIT * 12)):
        def read():
            wanted = [name.strip() for name in names.split(",") if name.strip()][: get_settings().max_friends + 1]
            return {"players": [shape(get_evaluations().lookup(name), name) for name in wanted]}

        return _handle(read)

    @app.get("/api/history")
    def history(x_auth: str | None = Header(None)):
        return _handle(lambda: _past_checks(get_verifier().subject(x_auth)))

    @app.get("/api/history/{check_id}")
    def saved_check(check_id: str = Path(max_length=CHECK_ID), x_auth: str | None = Header(None)):
        def read():
            found = get_history().load(get_verifier().subject(x_auth), check_id)
            if found is None:
                raise HTTPException(404, "That check isn't saved any more.")
            return found

        return _handle(read)

    @app.post("/api/refresh")
    def refresh(body: RefreshRequest, request: Request, x_auth: str | None = Header(None)):
        return _handle(lambda: _refresh(get_verifier().subject(x_auth) if x_auth else _visitor(request), body.riot_id))

    @app.get("/api/recent")
    def recent(response: Response):
        response.headers["Cache-Control"] = RECENT_CACHE
        return _handle(lambda: {"duos": [duo_view(duo) for duo in get_accounts().recent()]})

    @app.post("/api/link")
    def link(request: LinkRequest, x_auth: str | None = Header(None)):
        return _handle(lambda: get_accounts().start_link(get_verifier().subject(x_auth), request.riot_id))

    @app.post("/api/link/verify")
    def verify(x_auth: str | None = Header(None)):
        return _handle(lambda: get_accounts().verify_link(get_verifier().subject(x_auth)))

    @app.get("/api/pair")
    def pair(
        request: Request,
        b: str = Query(max_length=LIMIT),
        a: str | None = Query(None, max_length=LIMIT),
        a_position: str | None = Query(None, max_length=POSITION),
        b_position: str | None = Query(None, max_length=POSITION),
        x_auth: str | None = Header(None),
    ):
        _readable((b,), (a_position, b_position))
        if not x_auth:
            return _handle(lambda: _visitor_pair(_visitor(request), a, b, a_position, b_position))
        query, customs = ("pair", b, a_position, b_position), _Customs(get_customs)

        def check() -> dict:
            return _metered(x_auth, query, 1, lambda me, service: service.pair_score(me, b, a_position, b_position, details=False, customs=customs), remember=_remember_pair, name=a)

        return _handle(lambda: _shared_pair(x_auth, query, check, a, customs))

    @app.get("/api/shared/{share}")
    def shared(share: str = Path(max_length=SHARE_ID), x_auth: str | None = Header(None)):
        return _handle(lambda: _open_share(share, x_auth))

    @app.get("/api/friends")
    def friends(
        request: Request,
        friends: list[str] = Query(...),
        me: str | None = Query(None, max_length=LIMIT),
        me_position: str | None = Query(None, max_length=POSITION),
        x_auth: str | None = Header(None),
    ):
        most = get_settings().max_friends
        if len(friends) > most or any(len(friend) > LIMIT for friend in friends):
            raise HTTPException(400, f"Rank up to {most} friends at a time.")
        names = sorted(" ".join(friend.lower().split()) for friend in friends)
        if not x_auth:
            return _handle(
                lambda: _visited(
                    _visitor(request),
                    me,
                    ("friends", me, me_position, *names),
                    len(friends),
                    lambda anchor, service: service.friends(anchor, friends, me_position, details=False, customs=_Customs(get_stored_customs)),
                    _unscored_friends,
                    remember=_remember_friends,
                )
            )
        return _handle(
            lambda: _metered(
                x_auth,
                ("friends", me_position, *names),
                len(friends),
                lambda anchor, service: service.friends(anchor, friends, me_position, details=False, customs=_Customs(get_customs)),
                _unscored_friends,
                remember=_remember_friends,
                name=me,
            )
        )


def _local_routes(app: FastAPI) -> None:
    @app.post("/api/reload")
    def reload():
        get_cache().drop("quantiles")
        get_cache().drop("outsider")
        return reload_service().status()

    @app.get("/api/players")
    def players(q: str = Query("", max_length=32), limit: int = Query(25, ge=1, le=200)):
        return {"players": _ready().search(q, limit)}

    @app.get("/api/players/{query}")
    def player(query: str):
        service = _ready()
        _readable((query,))
        return _handle(lambda: service.player_report(query))

    @app.get("/api/partners/{query}")
    def partners(query: str, limit: int = Query(10, ge=1, le=50)):
        service = _ready()
        _readable((query,))
        return _handle(lambda: service.best_partners(query, limit=limit))

    @app.get("/api/pair")
    def pair(a: str, b: str, a_position: str | None = None, b_position: str | None = None):
        service = _ready()
        _readable((a, b), (a_position, b_position))
        return _handle(lambda: service.pair_score(a, b, a_position, b_position))

    @app.get("/api/friends")
    def friends(me: str, friends: list[str] = Query(...), me_position: str | None = None):
        service = _ready()
        _readable((me,))
        return _handle(lambda: service.friends(me, friends, me_position))

    @app.post("/api/team")
    def team(request: TeamRequest):
        service = _ready()
        _readable(request.players)
        return _handle(lambda: service.team_report(request.players))

    @app.post("/api/lineup")
    def lineup(request: LineupRequest):
        service = _ready()
        _readable(request.players.values(), request.players)
        return _handle(lambda: service.lineup(request.players))

    @app.get("/api/outsider/{riot_id}")
    def outsider(riot_id: str, refresh: bool = False):
        return _handle(lambda: outsider_profile(riot_id, refresh=refresh))

    @app.get("/api/outsider-pair")
    def outsiders(a: str, b: str):
        return _handle(lambda: outsider_pair(a, b))

    @app.get("/api/corpus")
    def corpus():
        payload = corpus_quantiles()
        return {"rows": payload["rows"], "columns": payload["columns"]}


def _load_service():
    with score._service_lock:
        service = get_service()
        if service.ready:
            return service
        settings = get_settings()
        if settings.model_store:
            fetch_run(settings)
        return get_service()


def _warm_up():
    clock = time.time()
    try:
        _load_service()
        warm(get_settings())
        logger.info("warm up done in %.1fs", time.time() - clock)
    except Exception:
        logger.exception("warm up failed")


@asynccontextmanager
async def _lifespan(app: FastAPI):
    if app.state.public:
        threading.Thread(target=_warm_up, name="warm-up", daemon=True).start()
    yield


def create_app(public: bool | None = None) -> FastAPI:
    logging.basicConfig(level=logging.INFO)
    public = get_settings().public_api if public is None else public
    app = FastAPI(
        title="lolpredictor",
        version="1.0",
        docs_url=None if public else "/docs",
        redoc_url=None,
        openapi_url=None if public else "/openapi.json",
        lifespan=_lifespan,
        default_response_class=FiniteJSON,
    )
    app.state.public = public
    origins = [origin for origin in os.environ.get("CORS_ORIGINS", "http://localhost:3000").split(",") if origin]
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["Content-Type", "x-auth"])

    @app.get("/ready")
    def ready():
        return {"ok": True}

    if public:

        @app.get("/api/status")
        def signed_status(x_auth: str | None = Header(None)):
            _handle(lambda: get_verifier().subject(x_auth))
            ready = _handle(_load_service).ready
            run = served_summary()
            return {"ready": ready, "run": {"id": run["id"]} if run else None}

    else:

        @app.get("/api/health")
        def health():
            return {"ok": True}

        @app.get("/api/recent")
        def recent():
            return {"duos": []}

        @app.get("/api/status")
        def status():
            return {**get_service().status(), "cache": get_cache().ready, "run": served_summary()}

    if public:
        _public_routes(app)
    else:
        _local_routes(app)
    return app


app = create_app()
