import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from .riot.routing import account_region, region_for

REPO_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(REPO_ROOT / ".env")


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


TIER_ORDER = [
    "IRON",
    "BRONZE",
    "SILVER",
    "GOLD",
    "PLATINUM",
    "EMERALD",
    "DIAMOND",
    "MASTER",
    "GRANDMASTER",
    "CHALLENGER",
]


@dataclass
class Settings:
    riot_api_key: str = field(default_factory=lambda: _str("RIOT_API_KEY", ""), repr=False)
    platform: str = field(default_factory=lambda: _str("RIOT_PLATFORM", "na1"))
    region: str = field(default_factory=lambda: _str("RIOT_REGION", ""))
    seed_riot_id: str = field(default_factory=lambda: _str("SEED_RIOT_ID", "bblskibs#gotg"))

    queue_id: int = field(default_factory=lambda: _int("CRAWL_QUEUE_ID", 420))
    season: int = field(default_factory=lambda: _int("CRAWL_SEASON", 16))
    timescale: bool = field(default_factory=lambda: _bool("USE_TIMESCALE", True))
    redis_url: str = field(default_factory=lambda: _str("REDIS_URL", "redis://127.0.0.1:6380/0"))
    broker_url: str = field(default_factory=lambda: _str("BROKER_URL", "redis://127.0.0.1:6381/0"))
    result_url: str = field(default_factory=lambda: _str("RESULT_URL", "redis://127.0.0.1:6381/1"))
    task_eager: bool = field(default_factory=lambda: _bool("TASK_EAGER", False))
    contributed_store: str = field(default_factory=lambda: _str("CONTRIBUTED_STORE", ""))
    corpus_batches: str = field(default_factory=lambda: _str("CORPUS_BATCHES", "all"))
    public_api: bool = field(default_factory=lambda: _bool("PUBLIC_API", False))
    cognito_pool_id: str = field(default_factory=lambda: _str("COGNITO_POOL_ID", ""))
    cognito_region: str = field(default_factory=lambda: _str("COGNITO_REGION", "us-west-2"))
    accounts_table: str = field(default_factory=lambda: _str("ACCOUNTS_TABLE", ""))
    riot_key_parameter: str = field(default_factory=lambda: _str("RIOT_KEY_PARAMETER", ""))
    daily_duos: int = field(default_factory=lambda: _int("DAILY_DUOS", 20))
    visitor_duos: int = field(default_factory=lambda: _int("VISITOR_DUOS", 20))
    anonymous_duos: int = field(default_factory=lambda: _int("ANONYMOUS_DUOS", 3000))
    max_friends: int = field(default_factory=lambda: _int("MAX_FRIENDS", 10))
    link_attempts: int = field(default_factory=lambda: _int("LINK_ATTEMPTS", 10))
    riot_limits: str = field(default_factory=lambda: _str("RIOT_LIMITS", "20/1,100/120"))
    visitor_riot_budget: int = field(default_factory=lambda: _int("VISITOR_RIOT_BUDGET", 20))
    model_store: str = field(default_factory=lambda: _str("MODEL_STORE", ""))
    evaluated_store: str = field(default_factory=lambda: _str("EVALUATED_STORE", ""))
    evaluated_cap_gb: int = field(default_factory=lambda: _int("EVALUATED_CAP_GB", 10))
    daily_evaluations: int = field(default_factory=lambda: _int("DAILY_EVALUATIONS", 20))
    user_evaluations: int = field(default_factory=lambda: _int("USER_EVALUATIONS", 3))
    visitor_evaluations: int = field(default_factory=lambda: _int("VISITOR_EVALUATIONS", 3))
    anonymous_evaluations: int = field(default_factory=lambda: _int("ANONYMOUS_EVALUATIONS", 150))
    evaluate_queue: str = field(default_factory=lambda: _str("EVALUATE_QUEUE", ""))
    history_queue: str = field(default_factory=lambda: _str("HISTORY_QUEUE", ""))
    downloads_queue: str = field(default_factory=lambda: _str("DOWNLOADS_QUEUE", ""))
    history_retries: int = field(default_factory=lambda: _int("HISTORY_RETRIES", 5))
    game_retries: int = field(default_factory=lambda: _int("GAME_RETRIES", 5))
    compute_retries: int = field(default_factory=lambda: _int("COMPUTE_RETRIES", 3))
    compute_stall_seconds: int = field(default_factory=lambda: _int("COMPUTE_STALL_SECONDS", 600))
    sweep_seconds: int = field(default_factory=lambda: _int("SWEEP_SECONDS", 1800))
    riot_breaker_seconds: float = field(default_factory=lambda: _float("RIOT_BREAKER_SECONDS", 600.0))
    cache_ttl: int = field(default_factory=lambda: _int("CACHE_TTL_SECONDS", 86400))
    min_tier: str = field(default_factory=lambda: _str("CRAWL_MIN_TIER", "DIAMOND"))
    max_tier: str = field(default_factory=lambda: _str("CRAWL_MAX_TIER", "MASTER"))
    matches_per_player: int = field(default_factory=lambda: _int("CRAWL_MATCHES_PER_PLAYER", 100))
    max_matches: int = field(default_factory=lambda: _int("CRAWL_MAX_MATCHES", 2000))
    max_players: int = field(default_factory=lambda: _int("CRAWL_MAX_PLAYERS", 400))
    max_depth: int = field(default_factory=lambda: _int("CRAWL_MAX_DEPTH", 3))
    fetch_timelines: bool = field(default_factory=lambda: _bool("CRAWL_TIMELINES", True))
    max_requests: int = field(default_factory=lambda: _int("CRAWL_MAX_REQUESTS", 2600))
    identify_reserve: int = field(default_factory=lambda: _int("CRAWL_IDENTIFY_RESERVE", 200))
    crawl_since_days: int = field(default_factory=lambda: _int("CRAWL_SINCE_DAYS", 0))
    crawl_discover: bool = field(default_factory=lambda: _bool("CRAWL_DISCOVER", True))
    apex_min_league_points: int = field(default_factory=lambda: _int("CRAWL_APEX_MIN_LP", 500))
    apex_tiers: str = field(default_factory=lambda: _str("CRAWL_APEX_TIERS", "challenger,grandmaster,master"))
    min_average_lp: int = field(default_factory=lambda: _int("CORPUS_MIN_AVERAGE_LP", 2800))
    min_ranked_participants: int = field(default_factory=lambda: _int("CORPUS_MIN_RANKED", 2))

    rate_short_requests: int = field(default_factory=lambda: _int("RIOT_RATE_SHORT_REQUESTS", 20))
    rate_short_seconds: float = field(default_factory=lambda: _float("RIOT_RATE_SHORT_SECONDS", 1.0))
    rate_long_requests: int = field(default_factory=lambda: _int("RIOT_RATE_LONG_REQUESTS", 100))
    rate_long_seconds: float = field(default_factory=lambda: _float("RIOT_RATE_LONG_SECONDS", 120.0))
    max_retries: int = field(default_factory=lambda: _int("RIOT_MAX_RETRIES", 4))
    concurrency: int = field(default_factory=lambda: _int("RIOT_CONCURRENCY", 8))

    data_dir: Path = field(default_factory=lambda: Path(_str("DATA_DIR", str(REPO_ROOT / "data"))))
    database_url: str = field(
        default_factory=lambda: _str(
            "DATABASE_URL", "postgresql://synergy:synergy@127.0.0.1:5432/synergy"
        ),
        repr=False,
    )

    cell_prior_scale: float = field(default_factory=lambda: _float("CELL_PRIOR_SCALE", 1.0))
    target_minute: int = field(default_factory=lambda: _int("TARGET_MINUTE", 20))
    feature_minutes: int = field(default_factory=lambda: _int("FEATURE_MINUTES", 15))
    shrinkage_k: float = field(default_factory=lambda: _float("SYNERGY_SHRINKAGE_K", 12.0))
    style_shrinkage_k: float = field(default_factory=lambda: _float("STYLE_SHRINKAGE_K", 5.0))
    min_profile_games: int = field(default_factory=lambda: _int("MIN_PROFILE_GAMES", 3))

    def __post_init__(self) -> None:
        self.region = self.region or region_for(self.platform)

    @property
    def account_region(self) -> str:
        return account_region(self.region)

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def match_dir(self) -> Path:
        return self.raw_dir / "matches"

    @property
    def timeline_dir(self) -> Path:
        return self.raw_dir / "timelines"

    @property
    def window_dir(self) -> Path:
        return self.data_dir / "early"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def model_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def pointer_path(self) -> Path:
        return self.data_dir / "serve" / "current.json"

    def served_run(self) -> str | None:
        try:
            return json.loads(self.pointer_path.read_text(encoding="utf-8")).get("run")
        except (OSError, ValueError, AttributeError):
            return None

    def served_since(self) -> float | None:
        try:
            pointer = json.loads(self.pointer_path.read_text(encoding="utf-8"))
            if "since" in pointer:
                return float(pointer["since"])
            return datetime.fromisoformat(pointer["promoted"]).timestamp()
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def _served(self, kind: str, fallback: Path) -> Path:
        run = self.served_run()
        if run:
            path = self.runs_dir / run / "serve" / kind
            if path.is_dir():
                return path
        return fallback

    @property
    def served_model_dir(self) -> Path:
        return self._served("models", self.model_dir)

    @property
    def served_processed_dir(self) -> Path:
        return self._served("processed", self.processed_dir)

    @property
    def tier_floor(self) -> int:
        return TIER_ORDER.index(self.min_tier.upper())

    @property
    def tier_ceiling(self) -> int:
        return TIER_ORDER.index(self.max_tier.upper())

    def ensure_dirs(self) -> None:
        for path in (self.match_dir, self.timeline_dir, self.window_dir, self.processed_dir, self.model_dir):
            path.mkdir(parents=True, exist_ok=True)


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
