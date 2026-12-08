"""Shared pytest configuration for fast ephemeral SQLite unit tests."""

import sqlite3

import pytest


@pytest.fixture(autouse=True)
def _disable_ephemeral_sqlite_fsync(monkeypatch):
    """Skip hardware fsync on throwaway tmp_path test databases without altering SQL semantics."""
    original_connect = sqlite3.connect

    def fast_connect(*args, **kwargs):
        conn = original_connect(*args, **kwargs)
        conn.execute("PRAGMA synchronous = OFF")
        return conn

    monkeypatch.setattr(sqlite3, "connect", fast_connect)
