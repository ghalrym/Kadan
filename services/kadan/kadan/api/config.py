from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="KADAN_", env_file=".env", extra="ignore"
    )

    # Standalone defaults; the combined API sets the /tsuchi and /hikari URLs.
    tsuchi_url: str = "http://127.0.0.1:8620"
    hikari_url: str = "http://127.0.0.1:8000"
    agent_instruction_file: str = str(Path(__file__).resolve().parents[2] / "AGENT.md")
    app_version: str = ""
    machine_id: str | None = None
    machine_role: Literal["host", "remote"] = "host"
    machine_hostname: str | None = None
    machine_os: Literal["linux", "windows", "macos"] | None = None
    computer_name: str | None = None
    kadan_server_url: str | None = None
    local_api_url: str | None = None
    local_host_auth_token: str | None = None
    device_token: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "device_token", "KADAN_WORK_DEVICE_TOKEN", "KADAN_DEVICE_TOKEN"
        ),
    )
    server_control_url: str | None = None
    server_control_token: str | None = None
    local_auth_token: str | None = None
    session_cookie: str | None = None
    server_port: int | None = None
    local_work_dir: str | None = None
    chatgpt_import_staging_dir: str | None = None
    offline_mode: bool = False
    update_repo: str = "ghalrym/Kadan"
    update_api_url: str | None = None

    @field_validator("machine_id")
    @classmethod
    def valid_machine_id(cls, value: str | None) -> str | None:
        return str(UUID(value.strip())) if value and value.strip() else None

    @field_validator("server_port")
    @classmethod
    def valid_server_port(cls, value: int | None) -> int | None:
        if value is None:
            return None
        if not 1 <= value <= 65535:
            raise ValueError("Server port must be between 1 and 65535")
        return value

    @field_validator("tsuchi_url", "hikari_url")
    @classmethod
    def service_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Use an HTTP or HTTPS service URL")
        if parsed.port == 0:
            raise ValueError("A service port must be between 1 and 65535")
        return value.rstrip("/")

    @field_validator(
        "server_control_url", "update_api_url", "kadan_server_url", "local_api_url"
    )
    @classmethod
    def optional_http_url(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        parsed = urlsplit(value.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Use an HTTP or HTTPS URL")
        return value.strip().rstrip("/")


class ServiceError(Exception):
    def __init__(
        self, message: str, status: int = 503, code: str = "service_unavailable"
    ):
        super().__init__(message)
        self.status = status
        self.code = code
