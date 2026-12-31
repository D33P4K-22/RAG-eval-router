"""Settings and limits for the public demo, read from environment variables."""

import logging
from datetime import UTC, datetime
from functools import lru_cache

import redis
from pydantic import Field
from pydantic_settings import BaseSettings

from app.cache import connect

logger = logging.getLogger(__name__)


class DemoSettings(BaseSettings):
    demo_mode: bool = False  # set DEMO_MODE=true on the public site
    demo_daily_limit: int = Field(default=100, ge=1)  # questions, all visitors


@lru_cache
def get_demo_settings() -> DemoSettings:
    return DemoSettings()


def within_daily_limit() -> bool:
    """Count one question and say whether the public demo may still answer it."""
    settings = get_demo_settings()
    if not settings.demo_mode:
        return True
    key = f"demo:count:{datetime.now(UTC):%Y-%m-%d}"
    try:
        client = connect()
        count = client.incr(key)  # atomic, so two visitors can't share a number
        client.expire(key, 2 * 24 * 60 * 60)
    except (ValueError, redis.RedisError) as error:
        # If we can't count, we don't spend quota.
        logger.warning("Demo limit unavailable: %s", error)
        return False
    return count <= settings.demo_daily_limit
