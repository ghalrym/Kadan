import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from api.pydantic_models.model_store import ModelStoreStatus
from api.routes.v1 import models
from api.services.worker_hub import GIB, recommended_llm_parallel_slots


class ModelListingTests(unittest.TestCase):
    def test_listing_reports_fixed_language_assignment_without_loading(self):
        snapshot = ModelStoreStatus(
            models=[],
            recommended_parallel_slots=3,
            max_concurrent_llm_slots=4,
        )
        with (
            patch.object(models.inference, "models_status", return_value=snapshot),
            patch.object(models.inference, "submit", new=AsyncMock()) as submit,
        ):
            result = models.list_models()
        self.assertEqual(result.selected_model_id, "inkling-2-mini-iq4-nl")
        self.assertEqual(result.recommended_parallel_slots, 3)
        self.assertEqual(result.max_concurrent_llm_slots, 4)
        submit.assert_not_awaited()

    def test_recommended_parallel_slots_scales_by_vram_and_model(self):
        def fake_worker(vram_gib: int):
            return SimpleNamespace(
                devices=[1],
                computer=SimpleNamespace(
                    ledger=SimpleNamespace(capacity=[64 * GIB, vram_gib * GIB])
                ),
            )

        # 24 GiB GPU (e.g. RTX 4090): Inkling IQ4 is full-resident -> 3 bg / 4 total;
        # Qwen 4 Q4 is hybrid -> 2 bg / 3 total; Qwen 4 Q2 fits -> 3 bg / 4 total.
        self.assertEqual(
            recommended_llm_parallel_slots("inkling-2-mini-iq4-nl", [fake_worker(24)]),
            (3, 4),
        )
        self.assertEqual(
            recommended_llm_parallel_slots("qwen4-35b-q4-engram-q4", [fake_worker(24)]),
            (2, 3),
        )
        self.assertEqual(
            recommended_llm_parallel_slots("qwen4-35b-q2-engram-q4", [fake_worker(24)]),
            (3, 4),
        )
        # Tight 8 GiB GPU stays conservative (1 bg + 1 interactive = 2 total).
        self.assertEqual(
            recommended_llm_parallel_slots("qwen4-35b-q2-engram-q4", [fake_worker(8)]),
            (1, 2),
        )
        # 48 GiB GPU gives full 3 bg / 4 total even on Qwen 4 Q8.
        self.assertEqual(
            recommended_llm_parallel_slots("qwen4-35b-q8-engram-q8", [fake_worker(48)]),
            (3, 4),
        )
        self.assertEqual(
            recommended_llm_parallel_slots("inkling-2-mini-iq4-nl", []), (None, None)
        )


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
