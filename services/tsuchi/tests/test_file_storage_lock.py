"""FileStorage locking and upload behavior across POSIX and Windows platforms."""

import io
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
from tsuchi import services as tsuchi_services
from tsuchi.models import Metadata
from tsuchi.services import FileStorage


class _UploadRepository:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.assets = []

    def get_agent(self, key):
        assert key == "alpha"

    def create_asset(self, asset):
        self.assets.append(asset)
        return asset


class _WindowsLikeOs:
    def __getattr__(self, name: str):
        if name == "O_DIRECTORY":
            raise AttributeError(name)
        return getattr(os, name)


def test_upload_lock_excludes_other_handles_and_releases_after_exception(tmp_path):
    files = FileStorage(SimpleNamespace(data_dir=tmp_path), max_upload_bytes=1024)
    files.initialize()
    job = uuid4()

    with (
        pytest.raises(RuntimeError, match="interrupted upload"),
        files._image_upload_lock(job) as held,
    ):
        assert held
        with files._image_upload_lock(job, blocking=False) as competing:
            assert not competing
        raise RuntimeError("interrupted upload")

    with files._image_upload_lock(job, blocking=False) as reacquired:
        assert reacquired


def test_upload_succeeds_without_posix_directory_fsync(tmp_path, monkeypatch):
    repository = _UploadRepository(tmp_path)
    files = FileStorage(repository, max_upload_bytes=1024)
    files.initialize()
    monkeypatch.setattr(tsuchi_services, "os", _WindowsLikeOs())

    asset = files.upload(
        "alpha", io.BytesIO(b"hello windows"), "hello.txt", Metadata(title="Hello")
    )

    assert files.blob_path(asset.id).read_bytes() == b"hello windows"
    assert repository.assets == [asset]
