"""Pytest conftest — patches Redis via the lazy client before any test runs."""
from unittest.mock import patch, MagicMock, AsyncMock
import os
os.environ["API_KEY"] = "dummy"
os.environ["NVIDIA_API_KEY"] = "dummy"
os.environ["GROQ_API_KEY"] = "dummy"
os.environ["DATABASE_URL"] = "postgresql+asyncpg://user:password@localhost:5432/buddhi"
os.environ["REDIS_URL"] = "redis://localhost:6379/0"
os.environ["LLM_MODE"] = "nvidia"

# No test may use the internet: only this computer can be looked up.
import socket
_real_getaddrinfo = socket.getaddrinfo


def _local_only(host, *args, **kwargs):
    if host not in (None, "", "localhost", "127.0.0.1", "::1", "testserver"):
        raise OSError(f"Tests are offline; blocked a connection to {host}")
    return _real_getaddrinfo(host, *args, **kwargs)


socket.getaddrinfo = _local_only



def _make_mock_redis():
    """Create a mock Redis client with in-memory storage."""
    storage = {}
    sorted_sets = {}
    mock = MagicMock()

    def mock_lpush(key, val):
        if key not in storage:
            storage[key] = []
        storage[key].insert(0, val)

    def mock_lrange(key, start, end):
        return storage.get(key, [])

    def mock_ltrim(key, start, end):
        if key in storage:
            storage[key] = storage[key][start:end + 1]

    def mock_set(key, val, ex=None):
        storage[key] = val

    def mock_get(key):
        return storage.get(key)

    def mock_zadd(key, mapping):
        if key not in sorted_sets:
            sorted_sets[key] = {}
        sorted_sets[key].update(mapping)

    def mock_zrangebyscore(key, min_score, max_score):
        data = sorted_sets.get(key, {})
        return [k for k, v in sorted(data.items(), key=lambda x: x[1])]

    def mock_ping():
        return True

    def mock_scan(cursor, match=None):
        return (0, [])

    def mock_delete(*keys):
        for k in keys:
            storage.pop(k, None)

    mock.lpush.side_effect = mock_lpush
    mock.lrange.side_effect = mock_lrange
    mock.ltrim.side_effect = mock_ltrim
    mock.set.side_effect = mock_set
    mock.get.side_effect = mock_get
    mock.zadd.side_effect = mock_zadd
    mock.zrangebyscore.side_effect = mock_zrangebyscore
    mock.ping.side_effect = mock_ping
    mock.scan.side_effect = mock_scan
    mock.delete.side_effect = mock_delete

    return mock


# Create global mock
_global_mock_redis = _make_mock_redis()

# Patch the lazy Redis client getter so all modules use our mock
# This patches app.db.redis_client.get_redis_client to return our mock
_redis_getter_patch = patch(
    "app.db.redis_client.get_redis_client",
    return_value=_global_mock_redis,
)
_redis_getter_patch.start()

# Also patch redis.from_url for any direct usage (e.g., lifespan health check)
_redis_from_url_patch = patch("redis.from_url", return_value=_global_mock_redis)
_redis_from_url_patch.start()

# Patch Celery task dispatch to prevent broker connection attempts
import app.tasks
_celery_apply_patch = patch(
    "app.tasks.run_simulation_celery.apply_async",
    return_value=MagicMock(id="mock-task-id"),
)
_celery_apply_patch.start()

# A model call that a test did not replace fails at once, so the fallback code runs
_openai_patch = patch("app.llm.get_openai_client", side_effect=RuntimeError("No model calls in tests"))
_openai_patch.start()

# Patch Groq globally
_groq_mock = MagicMock()
_groq_mock.chat.completions.create = AsyncMock(return_value=MagicMock(choices=[MagicMock(message=MagicMock(content="general"))]))
_groq_patch = patch("groq.AsyncGroq", return_value=_groq_mock)
_groq_patch.start()
