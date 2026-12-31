"""Settings for the public demo, read from environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings


class DemoSettings(BaseSettings):
    demo_mode: bool = False  # set DEMO_MODE=true on the public site


@lru_cache
def get_demo_settings() -> DemoSettings:
    return DemoSettings()
