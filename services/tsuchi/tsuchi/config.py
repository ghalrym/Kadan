from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TSUCHI_", env_file=".env", extra="ignore"
    )

    data_dir: Path = Path("data")
    max_upload_bytes: int | None = Field(default=None, gt=0)
    site_max_file_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    site_max_total_bytes: int = Field(default=50 * 1024 * 1024, gt=0)
    site_max_file_count: int = Field(default=500, gt=0)
    site_max_retained_versions: int = Field(default=20, ge=1)

    @field_validator("max_upload_bytes", mode="before")
    @classmethod
    def _empty_upload_limit_is_unlimited(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value


class StorageError(Exception):
    def __init__(self, detail: str, status_code: int = 400, code: str | None = None):
        self.detail = detail
        self.status_code = status_code
        self.code = code
        super().__init__(detail)
