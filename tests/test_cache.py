import fnmatch

import pytest

from synergy.cache import Cache
from synergy.config import Settings
from synergy.pipeline import write_pointer


class _Redis:
    def __init__(self):
        self.held = {}

    def get(self, key):
        return self.held.get(key)

    def set(self, key, value, ex=None):
        self.held[key] = value.encode()

    def delete(self, key):
        return self.held.pop(key, None) is not None

    def scan_iter(self, pattern):
        return [key for key in self.held if fnmatch.fnmatch(key, pattern)]


def unreachable() -> Cache:
    return Cache(Settings(redis_url="redis://127.0.0.1:65344/0"))


def test_a_missing_server_degrades_to_no_cache():
    cache = unreachable()
    assert not cache.ready
    assert cache.get("ns", "key") is None
    cache.set("ns", "key", {"a": 1})
    assert cache.get("ns", "key") is None
    assert cache.drop("ns") == 0


def test_values_round_trip_when_a_server_is_present():
    cache = Cache()
    if not cache.ready:
        pytest.skip("no Redis is running")
    cache.drop("unit")
    cache.set("unit", "thing", {"a": 1, "b": [2, 3]}, ttl=60)
    assert cache.get("unit", "thing") == {"a": 1, "b": [2, 3]}
    assert cache.drop("unit") == 1
    assert cache.get("unit", "thing") is None


def test_what_one_run_cached_is_not_read_back_once_another_is_served(tmp_path):
    # given
    settings = Settings(data_dir=tmp_path, redis_url="disabled")
    cache = Cache(settings)
    cache.client = _Redis()
    cache.set("quantiles", "participations", {"rows": 1})
    before = cache.get("quantiles", "participations")

    # when
    write_pointer(settings, "20261201-000000")
    after = cache.get("quantiles", "participations")
    cache.set("quantiles", "participations", {"rows": 2})

    # then
    assert before == {"rows": 1} and after is None
    assert cache.get("quantiles", "participations") == {"rows": 2}
    assert cache.drop("quantiles") == 2 and cache.get("quantiles", "participations") is None
