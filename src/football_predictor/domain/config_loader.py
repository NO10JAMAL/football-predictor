"""Configuration loader for YAML model parameters, derby registry, team aliases, and .env settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def find_project_root() -> Path:
    """Locate repository root containing `config/model_params.yaml`."""
    candidates = [
        Path.cwd(),
        Path(__file__).resolve().parents[3],
        Path(__file__).resolve().parents[2],
    ]
    for path in candidates:
        if (path / "config" / "model_params.yaml").exists():
            return path
    return Path.cwd()


class AppSettings(BaseSettings):
    """Runtime environment settings loaded from `.env` or OS environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    db_path: str = Field(default="data/football.db", alias="DB_PATH")

    # Optional OpenAI-compatible LLM
    llm_base_url: str = Field(default="https://api.deepseek.com/v1", alias="LLM_BASE_URL")
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_model: str = Field(default="deepseek-chat", alias="LLM_MODEL")

    # Optional football data APIs
    api_football_key: str = Field(default="", alias="API_FOOTBALL_KEY")
    football_data_key: str = Field(default="", alias="FOOTBALL_DATA_KEY")

    # Optional odds API
    odds_api_key: str = Field(default="", alias="ODDS_API_KEY")

    # Optional web search APIs
    tavily_api_key: str = Field(default="", alias="TAVILY_API_KEY")
    serper_api_key: str = Field(default="", alias="SERPER_API_KEY")

    @property
    def has_llm_key(self) -> bool:
        return bool(self.llm_api_key.strip())

    def resolve_db_path(self, root: Path | None = None) -> Path:
        p = Path(self.db_path)
        if p.is_absolute():
            return p
        base = root or find_project_root()
        return base / p


def load_yaml_file(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


@lru_cache(maxsize=8)
def load_model_params(path_str: str | None = None) -> dict[str, Any]:
    root = find_project_root()
    target = Path(path_str) if path_str else (root / "config" / "model_params.yaml")
    return load_yaml_file(target)


@lru_cache(maxsize=4)
def load_derbies_config(path_str: str | None = None) -> list[dict[str, Any]]:
    root = find_project_root()
    target = Path(path_str) if path_str else (root / "config" / "derbies.yaml")
    data = load_yaml_file(target)
    return list(data.get("derbies", []))


@lru_cache(maxsize=4)
def load_team_aliases(path_str: str | None = None) -> list[dict[str, Any]]:
    root = find_project_root()
    target = Path(path_str) if path_str else (root / "config" / "team_aliases.yaml")
    if not target.exists():
        return []
    data = load_yaml_file(target)
    return list(data.get("teams", []))


def get_settings() -> AppSettings:
    return AppSettings()
