import gzip
import json
import logging
import re
import zlib
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row

from ..config import Settings, get_settings

logger = logging.getLogger(__name__)

SCHEMA = Path(__file__).resolve().parent.parent / "db" / "schema.sql"
CRAWL = "crawl"
EVERYTHING = "all"
BATCH_NAME = re.compile(r"^batch-\d{8}-\d{6}$")
MIGRATIONS = {
    ("matches", "end_result"): "ALTER TABLE matches ADD COLUMN IF NOT EXISTS end_result TEXT;",
    ("matches", "source"): "ALTER TABLE matches ADD COLUMN IF NOT EXISTS source TEXT NOT NULL DEFAULT 'crawl';",
    ("matches", "batch"): """
ALTER TABLE matches ADD COLUMN IF NOT EXISTS batch TEXT;
CREATE INDEX IF NOT EXISTS matches_batch ON matches (batch);
""",
    ("batches", "batch"): """
CREATE TABLE IF NOT EXISTS batches (
    batch           TEXT PRIMARY KEY,
    source          TEXT NOT NULL,
    location        TEXT,
    matches         INTEGER NOT NULL DEFAULT 0,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at     TIMESTAMPTZ
);
""",
    ("player_names", "puuid"): """
CREATE TABLE IF NOT EXISTS player_names (
    puuid       TEXT NOT NULL REFERENCES players (puuid) ON DELETE CASCADE,
    game_name   TEXT NOT NULL,
    tag_line    TEXT NOT NULL,
    PRIMARY KEY (puuid, game_name, tag_line)
);
CREATE INDEX IF NOT EXISTS player_names_lookup ON player_names (lower(game_name), lower(tag_line));
""",
    ("frames", "game_creation"): "ALTER TABLE frames ADD COLUMN IF NOT EXISTS game_creation TIMESTAMPTZ;",
    ("events", "game_creation"): "ALTER TABLE events ADD COLUMN IF NOT EXISTS game_creation TIMESTAMPTZ;",
    ("players", "rank_checked_at"): "ALTER TABLE players ADD COLUMN IF NOT EXISTS rank_checked_at TIMESTAMPTZ;",
    ("frontier", "attempts"): "ALTER TABLE frontier ADD COLUMN IF NOT EXISTS attempts INTEGER NOT NULL DEFAULT 0;",
    ("frontier", "checked_at"): "ALTER TABLE frontier ADD COLUMN IF NOT EXISTS checked_at TIMESTAMPTZ DEFAULT now();",
    ("rejected_matches", "match_id"): """
CREATE TABLE IF NOT EXISTS rejected_matches (
    match_id    TEXT PRIMARY KEY,
    season      INTEGER NOT NULL,
    queue_id    INTEGER NOT NULL
);
""",
}
UNREADABLE = (OSError, EOFError, zlib.error, KeyError, ValueError)
MAX_ATTEMPTS = 5
RECHECK_DAYS = 30


def parse_batches(selection: str) -> list[str]:
    chosen = [part.strip() for part in str(selection or EVERYTHING).split(",") if part.strip()]
    for part in chosen:
        if part not in (EVERYTHING, CRAWL) and not BATCH_NAME.match(part):
            raise ValueError(f"unknown corpus batch {part!r}, use all, crawl or batch-YYYYMMDD-HHMMSS")
    return chosen or [EVERYTHING]


def batch_filter(selection: str, alias: str = "m") -> tuple[str, list]:
    chosen = parse_batches(selection)
    if EVERYTHING in chosen:
        return "TRUE", []
    crawl = f"{alias}.source = 'crawl'" if CRAWL in chosen else "FALSE"
    return f"({crawl} OR {alias}.batch = ANY(%s))", [[part for part in chosen if part != CRAWL]]


def season_of(patch: str) -> int | None:
    head = str(patch or "").split(".")[0]
    return int(head) if head.isdigit() else None


def in_season(patch: str, season: int) -> bool:
    found = season_of(patch)
    return found is not None and found == season


def conclusive(info: dict) -> bool:
    if str(info.get("endOfGameResult") or COMPLETE) != COMPLETE:
        return False
    return not any(
        person.get("gameEndedInEarlySurrender") for person in info.get("participants") or ()
    )
TIMESCALE = Path(__file__).resolve().parent.parent / "db" / "timescale.sql"
COMPLETE = "GameComplete"
ACTOR_KEYS = ("killerId", "creatorId", "participantId")
POSITIONS = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]


COMPRESS_LEVEL = 6


def _write_json_gz(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=COMPRESS_LEVEL) as handle:
        json.dump(payload, handle, separators=(",", ":"))
    tmp.replace(path)


def _read_json_gz(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _moment(milliseconds: Any) -> datetime | None:
    if not milliseconds:
        return None
    return datetime.fromtimestamp(int(milliseconds) / 1000, timezone.utc)


def _position(participant: dict) -> str:
    raw = (participant.get("teamPosition") or participant.get("individualPosition") or "").upper()
    return raw if raw in POSITIONS else "UNKNOWN"


def event_people(event: dict, puuids: dict[int, str]) -> tuple[str | None, str | None, list[str]]:
    actor = next((int(event[key]) for key in ACTOR_KEYS if event.get(key)), None)
    victim = puuids.get(int(event["victimId"])) if event.get("victimId") else None
    assists = [puuids[int(pid)] for pid in event.get("assistingParticipantIds") or [] if int(pid) in puuids]
    return puuids.get(actor), victim, assists


class Store:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()
        self.conn = psycopg.connect(self.settings.database_url, row_factory=dict_row, autocommit=False)
        if not self._schema_ready():
            with self._tx() as cursor:
                cursor.execute(SCHEMA.read_text(encoding="utf-8"))
            self._apply_timescale()
        self._migrate()

    def _migrate(self) -> None:
        with self._tx() as cursor:
            cursor.execute(
                "SELECT table_name, column_name FROM information_schema.columns"
                " WHERE table_schema = ANY(current_schemas(false)) AND table_name = ANY(%s)",
                ([table for table, _ in MIGRATIONS],),
            )
            present = {(row["table_name"], row["column_name"]) for row in cursor.fetchall()}
            for wanted, statement in MIGRATIONS.items():
                if wanted not in present:
                    cursor.execute(statement)

    def _apply_timescale(self) -> None:
        if not self.settings.timescale:
            return
        try:
            with self._tx() as cursor:
                cursor.execute(TIMESCALE.read_text(encoding="utf-8"))
        except psycopg.Error as exc:
            level = logging.WARNING if self._timescale_available() else logging.INFO
            logger.log(level, "timescale setup skipped: %s", exc)

    def _timescale_available(self) -> bool:
        with self._tx() as cursor:
            cursor.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'timescaledb'")
            return cursor.fetchone() is not None

    def _schema_ready(self) -> bool:
        with self._tx() as cursor:
            cursor.execute("SELECT to_regclass('matches') AS present")
            return cursor.fetchone()["present"] is not None

    def _reconnect(self) -> None:
        try:
            self.conn.close()
        except psycopg.Error:
            pass
        self.conn = psycopg.connect(
            self.settings.database_url, row_factory=dict_row, autocommit=False
        )
        logger.warning("database connection lost, reconnected")

    @contextmanager
    def _tx(self):
        try:
            with self.conn.cursor() as cursor:
                yield cursor
        except psycopg.OperationalError:
            self._reconnect()
            raise
        except Exception:
            try:
                self.conn.rollback()
            except psycopg.OperationalError:
                self._reconnect()
            raise
        else:
            self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def match_path(self, match_id: str) -> Path:
        return self.settings.match_dir / f"{match_id}.json.gz"

    def timeline_path(self, match_id: str) -> Path:
        return self.settings.timeline_dir / f"{match_id}.json.gz"

    def window_path(self, match_id: str) -> Path:
        return self.settings.window_dir / f"{match_id}.json.gz"

    def has_match(self, match_id: str) -> bool:
        return self.match_path(match_id).exists()

    def has_timeline(self, match_id: str) -> bool:
        return self.timeline_path(match_id).exists()

    def has_window(self, match_id: str) -> bool:
        return self.window_path(match_id).exists()

    def load_match(self, match_id: str) -> dict:
        return _read_json_gz(self.match_path(match_id))

    def load_timeline(self, match_id: str) -> dict:
        return _read_json_gz(self.timeline_path(match_id))

    def load_window(self, match_id: str) -> dict:
        return _read_json_gz(self.window_path(match_id))

    def save_window(self, match_id: str, timeline: dict) -> None:
        _write_json_gz(self.window_path(match_id), timeline)
        with self._tx() as cursor:
            cursor.execute(
                "UPDATE matches SET window_minutes=%s WHERE match_id=%s",
                (timeline.get("info", {}).get("windowMinutes"), match_id),
            )

    def save_match(self, match: dict, source: str | None = None, batch: str | None = None) -> bool:
        info = match["info"]
        match_id = match["metadata"]["matchId"]
        patch = ".".join(str(info.get("gameVersion", "")).split(".")[:2])
        if not in_season(patch, self.settings.season):
            logger.debug("skipping %s, patch %s is outside season %s",
                         match_id, patch, self.settings.season)
            return False
        result = info.get("endOfGameResult")
        if not conclusive(info):
            logger.debug("skipping %s, riot ended it as %s", match_id, result)
            return False
        origin = "" if source is None else ", source=EXCLUDED.source, batch=EXCLUDED.batch"
        _write_json_gz(self.match_path(match_id), match)
        with self._tx() as cursor:
            cursor.execute(
                "INSERT INTO matches (match_id, platform, queue_id, game_creation, game_duration,"
                " patch, end_result, source, batch)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (match_id) DO UPDATE SET"
                " platform=EXCLUDED.platform, queue_id=EXCLUDED.queue_id,"
                " game_creation=EXCLUDED.game_creation, game_duration=EXCLUDED.game_duration,"
                " patch=EXCLUDED.patch, end_result=EXCLUDED.end_result" + origin,
                (
                    match_id,
                    info.get("platformId"),
                    info.get("queueId"),
                    _moment(info.get("gameCreation")),
                    info.get("gameDuration"),
                    patch,
                    result,
                    source or CRAWL,
                    batch,
                ),
            )
            self._record_identities(cursor, info["participants"])
            cursor.execute("DELETE FROM participations WHERE match_id=%s", (match_id,))
            cursor.executemany(
                "INSERT INTO participations (match_id, puuid, participant_id, team_id, position,"
                " champion_id, champion_name, win) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                [
                    (
                        match_id,
                        p["puuid"],
                        p.get("participantId"),
                        p.get("teamId"),
                        _position(p),
                        p.get("championId"),
                        p.get("championName"),
                        bool(p.get("win")),
                    )
                    for p in info["participants"]
                ],
            )
        return True

    def save_timeline(self, match_id: str, timeline: dict) -> None:
        if not self.has_match(match_id):
            logger.debug("skipping the timeline for %s, the match was not stored", match_id)
            return
        _write_json_gz(self.timeline_path(match_id), timeline)
        self.ingest_timeline(match_id, timeline)

    def ingest_timeline(self, match_id: str, timeline: dict) -> tuple[int, int]:
        with self._tx() as cursor:
            cursor.execute(
                "SELECT game_creation FROM matches WHERE match_id=%s", (match_id,)
            )
            found = cursor.fetchone()
        if not found or found["game_creation"] is None:
            raise KeyError(f"{match_id} has no game_creation, cannot partition its rows")
        created = found["game_creation"]
        info = timeline.get("info", {})
        puuids = {
            int(entry["participantId"]): entry["puuid"]
            for entry in info.get("participants") or []
            if entry.get("puuid")
        }
        if not puuids:
            listed = timeline.get("metadata", {}).get("participants") or []
            puuids = {index + 1: puuid for index, puuid in enumerate(listed)}
        frames, events = [], []
        for minute, frame in enumerate(info.get("frames") or []):
            for key, payload in (frame.get("participantFrames") or {}).items():
                pid = int(payload.get("participantId", key))
                puuid = puuids.get(pid)
                if puuid is None:
                    continue
                position = payload.get("position") or {}
                damage = payload.get("damageStats") or {}
                stats = payload.get("championStats") or {}
                frames.append(
                    (
                        match_id,
                        created,
                        puuid,
                        minute,
                        position.get("x"),
                        position.get("y"),
                        payload.get("totalGold"),
                        payload.get("currentGold"),
                        payload.get("xp"),
                        payload.get("minionsKilled"),
                        payload.get("jungleMinionsKilled"),
                        payload.get("level"),
                        damage.get("totalDamageDoneToChampions"),
                        damage.get("totalDamageTaken"),
                        stats.get("health"),
                        stats.get("healthMax"),
                        stats.get("movementSpeed"),
                    )
                )
            for event in frame.get("events") or []:
                index = len(events)
                position = event.get("position") or {}
                actor, victim, assists = event_people(event, puuids)
                events.append(
                    (
                        match_id,
                        created,
                        index,
                        int(event.get("timestamp", 0)) // 60000,
                        event.get("timestamp"),
                        event.get("type"),
                        actor,
                        victim,
                        assists,
                        position.get("x"),
                        position.get("y"),
                        event.get("wardType"),
                        event.get("monsterType"),
                        event.get("buildingType"),
                        event.get("laneType"),
                        event.get("itemId"),
                        event.get("towerType"),
                        event.get("killerTeamId"),
                        event.get("killType"),
                        event.get("monsterSubType"),
                    )
                )
        with self._tx() as cursor:
            cursor.execute("DELETE FROM frames WHERE match_id=%s", (match_id,))
            cursor.execute("DELETE FROM events WHERE match_id=%s", (match_id,))
            if frames:
                cursor.executemany(
                    "INSERT INTO frames (match_id, game_creation, puuid, minute, x, y,"
                    " total_gold, current_gold, xp,"
                    " minions, jungle_minions, level, damage_done, damage_taken,"
                    " health, health_max, movement_speed)"
                    " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    frames,
                )
            if events:
                cursor.executemany(
                    "INSERT INTO events (match_id, game_creation, event_index, minute,"
                    " timestamp_ms, type, actor,"
                    " victim, assists, x, y, ward_type, monster_type, building_type, lane_type,"
                    " item_id, tower_type, killer_team_id, kill_type, monster_sub_type)"
                    " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    events,
                )
        return len(frames), len(events)

    def match_ids(self) -> list[str]:
        clause, params = batch_filter(self.settings.corpus_batches)
        with self._tx() as cursor:
            cursor.execute(f"SELECT m.match_id FROM matches m WHERE {clause} ORDER BY m.game_creation NULLS LAST, m.match_id", params)
            return [row["match_id"] for row in cursor.fetchall()]

    def corpus_ids(self) -> list[str]:
        clause, params = batch_filter(self.settings.corpus_batches)
        with self._tx() as cursor:
            cursor.execute(f"SELECT m.match_id FROM matches m WHERE {clause} ORDER BY m.match_id", params)
            return [row["match_id"] for row in cursor.fetchall()]

    def stored_matches(self, match_ids: list[str]) -> dict[str, bool]:
        with self._tx() as cursor:
            cursor.execute(
                "SELECT m.match_id, EXISTS (SELECT 1 FROM frames f WHERE f.match_id = m.match_id) AS framed"
                " FROM matches m WHERE m.match_id = ANY(%s)",
                (list(match_ids),),
            )
            return {row["match_id"]: row["framed"] for row in cursor.fetchall()}

    def reject_match(self, match_id: str) -> None:
        with self._tx() as cursor:
            cursor.execute(
                "INSERT INTO rejected_matches (match_id, season, queue_id) VALUES (%s,%s,%s)"
                " ON CONFLICT (match_id) DO UPDATE SET season=EXCLUDED.season, queue_id=EXCLUDED.queue_id",
                (match_id, self.settings.season, self.settings.queue_id),
            )

    def rejected_matches(self, match_ids: list[str]) -> set[str]:
        with self._tx() as cursor:
            cursor.execute(
                "SELECT match_id FROM rejected_matches WHERE match_id = ANY(%s) AND season = %s AND queue_id = %s",
                (list(match_ids), self.settings.season, self.settings.queue_id),
            )
            return {row["match_id"] for row in cursor.fetchall()}

    def finished_matches(self, match_ids: list[str]) -> set[str]:
        with self._tx() as cursor:
            cursor.execute(
                "SELECT m.match_id FROM matches m LEFT JOIN batches b ON b.batch = m.batch"
                f" WHERE m.match_id = ANY(%s) AND (b.finished_at IS NOT NULL"
                f" OR (m.source = '{CRAWL}' AND EXISTS (SELECT 1 FROM frames f WHERE f.match_id = m.match_id)))",
                (list(match_ids),),
            )
            return {row["match_id"] for row in cursor.fetchall()}

    def player_ranks(self, puuids: list[str]) -> dict[str, int]:
        with self._tx() as cursor:
            cursor.execute("SELECT puuid, lp_value FROM players WHERE puuid = ANY(%s) AND lp_value IS NOT NULL", (list(puuids),))
            return {row["puuid"]: int(row["lp_value"]) for row in cursor.fetchall()}

    def batch_counts(self) -> dict[str, int]:
        clause, params = batch_filter(self.settings.corpus_batches)
        with self._tx() as cursor:
            cursor.execute(
                f"SELECT COALESCE(m.batch, '{CRAWL}') AS batch, COUNT(*) AS matches FROM matches m WHERE {clause} GROUP BY 1 ORDER BY 1",
                params,
            )
            return {row["batch"]: int(row["matches"]) for row in cursor.fetchall()}

    def open_batch(self, batch: str, source: str, location: str) -> None:
        with self._tx() as cursor:
            cursor.execute("INSERT INTO batches (batch, source, location) VALUES (%s, %s, %s) ON CONFLICT (batch) DO NOTHING", (batch, source, location))

    def close_batch(self, batch: str, matches: int) -> None:
        with self._tx() as cursor:
            cursor.execute("UPDATE batches SET matches = %s, finished_at = now() WHERE batch = %s", (matches, batch))

    def _record_identities(self, cursor, participants: list[dict]) -> int:
        cursor.executemany(
            "INSERT INTO players (puuid) VALUES (%s) ON CONFLICT (puuid) DO NOTHING",
            [(p["puuid"],) for p in participants],
        )
        known = [
            (p["riotIdGameName"], p["riotIdTagline"], p["puuid"])
            for p in participants
            if p.get("riotIdGameName") and p.get("riotIdTagline")
        ]
        if known:
            cursor.executemany(
                "UPDATE players SET game_name=%s, tag_line=%s WHERE puuid=%s AND game_name IS NULL",
                known,
            )
            cursor.executemany(
                "INSERT INTO player_names (puuid, game_name, tag_line) VALUES (%s,%s,%s)"
                " ON CONFLICT DO NOTHING",
                [(puuid, name, tag) for name, tag, puuid in known],
            )
        return len(known)

    def record_identities(self, participants: list[dict]) -> int:
        with self._tx() as cursor:
            count = self._record_identities(cursor, participants)
        return count

    def match_ids_missing_identities(self) -> list[str]:
        with self._tx() as cursor:
            cursor.execute(
                "SELECT m.match_id FROM matches m"
                " WHERE NOT EXISTS (SELECT 1 FROM participations p WHERE p.match_id = m.match_id)"
                " OR EXISTS (SELECT 1 FROM participations p"
                " LEFT JOIN players pl ON pl.puuid = p.puuid"
                " WHERE p.match_id = m.match_id AND (pl.puuid IS NULL OR pl.game_name IS NULL))"
                " ORDER BY m.game_creation NULLS LAST, m.match_id"
            )
            return [row["match_id"] for row in cursor.fetchall()]

    def backfill_identities(self) -> int:
        wanted = self.match_ids_missing_identities()
        if not wanted:
            return 0
        named = 0
        with self._tx() as cursor:
            for match_id in wanted:
                try:
                    match = self.load_match(match_id)
                except FileNotFoundError:
                    continue
                named += self._record_identities(cursor, match["info"]["participants"])
        return named

    def upsert_player(self, puuid: str, **fields: Any) -> None:
        with self._tx() as cursor:
            cursor.execute(
                "INSERT INTO players (puuid) VALUES (%s) ON CONFLICT (puuid) DO NOTHING", (puuid,)
            )
            if fields:
                columns = ", ".join(f"{key}=%s" for key in fields)
                cursor.execute(
                    f"UPDATE players SET {columns} WHERE puuid=%s", (*fields.values(), puuid)
                )

    def get_player(self, puuid: str) -> dict | None:
        with self._tx() as cursor:
            cursor.execute("SELECT * FROM players WHERE puuid=%s", (puuid,))
            return cursor.fetchone()

    def find_player_by_riot_id(self, name: str, tag: str) -> dict | None:
        with self.conn.cursor() as cursor:
            cursor.execute(
                "SELECT p.* FROM players p WHERE lower(p.game_name)=lower(%s)"
                " AND lower(p.tag_line)=lower(%s)",
                (name, tag),
            )
            found = cursor.fetchone()
            if found:
                return found
            cursor.execute(
                "SELECT p.* FROM players p JOIN player_names n ON n.puuid = p.puuid"
                " WHERE lower(n.game_name)=lower(%s) AND lower(n.tag_line)=lower(%s)",
                (name, tag),
            )
            return cursor.fetchone()

    def riot_ids(self) -> list[dict]:
        with self.conn.cursor() as cursor:
            cursor.execute(
                "SELECT puuid, game_name, tag_line, TRUE AS current FROM players"
                " WHERE game_name IS NOT NULL AND tag_line IS NOT NULL"
                " UNION ALL SELECT puuid, game_name, tag_line, FALSE AS current FROM player_names"
                " WHERE game_name IS NOT NULL AND tag_line IS NOT NULL"
            )
            return cursor.fetchall()

    def players(self) -> list[dict]:
        with self.conn.cursor() as cursor:
            cursor.execute("SELECT * FROM players")
            return cursor.fetchall()

    def matches_without_frames(self) -> list[str]:
        with self._tx() as cursor:
            cursor.execute(
                "SELECT m.match_id FROM matches m"
                " WHERE NOT EXISTS (SELECT 1 FROM frames f WHERE f.match_id = m.match_id)"
                " ORDER BY m.game_creation NULLS LAST, m.match_id"
            )
            return [row["match_id"] for row in cursor.fetchall()]

    def match_rank_summary(self) -> list[dict]:
        with self.conn.cursor() as cursor:
            cursor.execute(
                "SELECT c.match_id, m.game_creation, m.patch, COUNT(p.lp_value) AS ranked,"
                " AVG(p.lp_value) AS average_lp"
                " FROM participations c JOIN matches m ON m.match_id = c.match_id"
                " LEFT JOIN players p ON p.puuid = c.puuid"
                " GROUP BY c.match_id, m.game_creation, m.patch"
            )
            return cursor.fetchall()

    def unranked_players(self, min_games: int = 1) -> list[str]:
        with self.conn.cursor() as cursor:
            cursor.execute(
                "SELECT p.puuid FROM players p JOIN participations c ON c.puuid = p.puuid"
                " WHERE p.tier IS NULL GROUP BY p.puuid HAVING COUNT(*) >= %s"
                " ORDER BY p.rank_checked_at NULLS FIRST, COUNT(*) DESC",
                (min_games,),
            )
            return [row["puuid"] for row in cursor.fetchall()]

    def unnamed_players(self, min_games: int) -> list[str]:
        with self.conn.cursor() as cursor:
            cursor.execute(
                "SELECT p.puuid FROM players p JOIN participations c ON c.puuid = p.puuid"
                " WHERE p.game_name IS NULL GROUP BY p.puuid HAVING COUNT(*) >= %s"
                " ORDER BY COUNT(*) DESC",
                (min_games,),
            )
            return [row["puuid"] for row in cursor.fetchall()]

    def push_frontier(
        self, puuid: str, depth: int, priority: float, requeue: bool = False, reorder: bool = False
    ) -> None:
        chosen = "EXCLUDED.priority" if reorder else "GREATEST(frontier.priority, EXCLUDED.priority)"
        update = (
            " depth=LEAST(frontier.depth, EXCLUDED.depth),"
            f" priority={chosen}, state='pending', attempts=0"
            if requeue
            else " depth=LEAST(frontier.depth, EXCLUDED.depth), priority=frontier.priority + 1,"
            " state=CASE WHEN frontier.state='out_of_scope'"
            f" AND frontier.checked_at < now() - INTERVAL '{RECHECK_DAYS} days'"
            " THEN 'pending' ELSE frontier.state END"
        )
        with self._tx() as cursor:
            cursor.execute(
                "INSERT INTO frontier (puuid, depth, priority, state) VALUES (%s,%s,%s,'pending')"
                " ON CONFLICT (puuid) DO UPDATE SET" + update,
                (puuid, depth, priority),
            )

    def pop_frontier(self, limit: int = 1) -> list[dict]:
        with self._tx() as cursor:
            cursor.execute(
                "WITH picked AS ("
                " SELECT puuid FROM frontier WHERE state='pending'"
                " ORDER BY depth ASC, priority DESC LIMIT %s FOR UPDATE SKIP LOCKED),"
                " taken AS (UPDATE frontier SET state='active'"
                " WHERE puuid IN (SELECT puuid FROM picked)"
                " RETURNING puuid, depth, priority, state)"
                " SELECT * FROM taken ORDER BY depth ASC, priority DESC",
                (limit,),
            )
            rows = cursor.fetchall()
        return rows

    def mark_frontier(self, puuid: str, state: str) -> None:
        with self._tx() as cursor:
            cursor.execute(
                "UPDATE frontier SET state=%(state)s, checked_at=now(),"
                " attempts=CASE %(state)s WHEN 'error' THEN attempts + 1 WHEN 'done' THEN 0 ELSE attempts END,"
                " priority=CASE %(state)s WHEN 'done' THEN 0 ELSE priority END WHERE puuid=%(puuid)s",
                {"state": state, "puuid": puuid},
            )

    def reset_active(self) -> None:
        with self._tx() as cursor:
            cursor.execute("UPDATE frontier SET state='pending' WHERE state='active'")

    def retry_errors(self) -> None:
        with self._tx() as cursor:
            cursor.execute("UPDATE frontier SET state='pending' WHERE state='error' AND attempts < %s", (MAX_ATTEMPTS,))

    def frontier_counts(self) -> dict[str, int]:
        with self.conn.cursor() as cursor:
            cursor.execute("SELECT state, COUNT(*) AS total FROM frontier GROUP BY state")
            return {row["state"]: row["total"] for row in cursor.fetchall()}

    def counts(self) -> dict[str, int]:
        with self.conn.cursor() as cursor:
            cursor.execute(
                "SELECT (SELECT COUNT(*) FROM matches) AS matches,"
                " (SELECT COUNT(DISTINCT match_id) FROM frames) AS timelines,"
                " (SELECT COUNT(*) FROM matches WHERE window_minutes IS NOT NULL) AS windows,"
                " (SELECT COUNT(*) FROM players) AS players,"
                " (SELECT COUNT(*) FROM participations) AS participations,"
                " (SELECT COUNT(*) FROM frames) AS frames,"
                " (SELECT COUNT(*) FROM events) AS events"
            )
            return dict(cursor.fetchone())
