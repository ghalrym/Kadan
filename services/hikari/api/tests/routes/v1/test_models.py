import unittest
from unittest.mock import AsyncMock, patch

from api.pydantic_models.model_store import ModelStoreStatus
from api.routes.v1 import models


class ModelDownloadRouteTests(unittest.IsolatedAsyncioTestCase):
    def test_list_models_forwards_selected_model_and_slot_limits(self):
        snapshot = ModelStoreStatus(
            models=[],
            selected_model_id="qwen4-35b-q4-engram-q8",
            recommended_parallel_slots=3,
            max_concurrent_llm_slots=5,
        )
        with (
            patch.object(models.inference, "models_status", return_value=snapshot),
            patch.object(models.inference, "submit", new=AsyncMock()) as submit,
        ):
            result = models.list_models()
        submit.assert_not_called()
        self.assertEqual(result.models, [])
        self.assertEqual(result.selected_model_id, "qwen4-35b-q4-engram-q8")
        self.assertEqual(result.recommended_parallel_slots, 3)
        self.assertEqual(result.max_concurrent_llm_slots, 5)

    async def test_download_queues_without_license_body(self):
        snapshot = ModelStoreStatus(models=[])
        with (
            patch.object(models.inference, "download", new=AsyncMock()) as download,
            patch.object(models.inference, "models_status", return_value=snapshot),
        ):
            result = await models.download_model("flux.2-klein-4b")
        download.assert_awaited_once_with("flux.2-klein-4b")
        self.assertEqual(result.models, [])
