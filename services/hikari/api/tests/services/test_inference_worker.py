import unittest
from types import SimpleNamespace
from unittest.mock import patch

from api.services import inference_worker
from api.services.inference_errors import InferenceFailure
from api.services.inference_worker import (
    InferenceJob,
    InferenceTask,
    encode_request,
)


class _SizedPayload:
    def __init__(self, size: int) -> None:
        self._size = size

    def __len__(self) -> int:
        return self._size


def _fake_dumps(size: int):
    return lambda *_args, **_kwargs: SimpleNamespace(encode=lambda: _SizedPayload(size))


class RequestBoundTests(unittest.IsolatedAsyncioTestCase):
    def test_image_upload_has_a_larger_bounded_transport(self):
        with patch.object(
            inference_worker.json, "dumps", side_effect=_fake_dumps(64 * 1024 * 1024)
        ):
            encode_request({"input": {"feature": "image", "image": "data"}})
        with (
            patch.object(
                inference_worker.json,
                "dumps",
                side_effect=_fake_dumps(64 * 1024 * 1024 + 1),
            ),
            self.assertRaisesRegex(InferenceFailure, "transport limit") as caught,
        ):
            encode_request({"input": {"feature": "image", "image": "data"}})
        self.assertEqual(caught.exception.status_code, 413)
        with patch.object(
            inference_worker.json, "dumps", side_effect=_fake_dumps(3 * 1024 * 1024)
        ):
            encode_request({"input": {"feature": "llm", "text": "data"}})
        with (
            patch.object(
                inference_worker.json,
                "dumps",
                side_effect=_fake_dumps(3 * 1024 * 1024 + 1),
            ),
            self.assertRaisesRegex(InferenceFailure, "transport limit") as caught,
        ):
            encode_request({"input": {"feature": "llm", "text": "data"}})
        self.assertEqual(caught.exception.status_code, 413)

    def test_ordered_chat_image_gets_media_transport_limit(self):
        payload = {
            "input": {
                "feature": "llm",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64,AA=="},
                            }
                        ],
                    }
                ],
            }
        }
        encoded = encode_request(payload)
        self.assertIn(b'"image_url"', encoded)
        self.assertIn(b"data:image/png;base64,AA==", encoded)

        with patch.object(
            inference_worker.json, "dumps", side_effect=_fake_dumps(64 * 1024 * 1024)
        ):
            encode_request(payload)
        with (
            patch.object(
                inference_worker.json,
                "dumps",
                side_effect=_fake_dumps(64 * 1024 * 1024 + 1),
            ),
            self.assertRaisesRegex(InferenceFailure, "transport limit") as caught,
        ):
            encode_request(payload)
        self.assertEqual(caught.exception.status_code, 413)

    async def test_image_progress_is_initialized_with_the_job(self):
        job = InferenceJob(
            InferenceTask(
                input={"feature": "image", "prompt": "test", "count": 2, "steps": 20}
            ),
            False,
        )
        self.assertEqual(job.image_progress.image_count, 2)
        self.assertEqual(job.image_progress.steps_total, 20)
