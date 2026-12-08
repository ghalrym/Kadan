import unittest
from unittest.mock import AsyncMock, patch

from api.pydantic_models.model_store import ModelStoreStatus
from api.routes.v1 import models


class ModelDownloadRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_download_queues_without_license_body(self):
        snapshot = ModelStoreStatus(models=[])
        with (
            patch.object(models.inference, "download", new=AsyncMock()) as download,
            patch.object(models.inference, "models_status", return_value=snapshot),
        ):
            result = await models.download_model("flux.2-klein-4b")
        download.assert_awaited_once_with("flux.2-klein-4b")
        self.assertEqual(result.models, [])
