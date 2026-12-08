import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from pydantic import ValidationError

from api.routes.v1.audio import transcriptions
from api.routes.v1.audio.transcriptions import TranscriptionRequest
from api.services import transcription as transcription_service
from api.services.inference import InferenceService


class TranscriptionTests(unittest.TestCase):
    def test_only_fixed_qwen3_asr_checkpoint_is_accepted(self):
        self.assertEqual(
            TranscriptionRequest(
                audio="data:audio/wav;base64,AAAA", model="qwen3-asr-1.7b"
            ).model,
            "qwen3-asr-1.7b",
        )
        with self.assertRaises(ValidationError):
            TranscriptionRequest(audio="data:audio/wav;base64,AAAA", model="medium")


class TranscriptionRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_non_wav_data_url_is_rejected_with_422(self):
        body = TranscriptionRequest(audio="https://example.com/audio.wav")
        with self.assertRaises(HTTPException) as caught:
            await transcriptions.transcribe_audio(body, object())
        self.assertEqual(caught.exception.status_code, 422)

    async def test_route_submits_stt_task_with_and_without_language(self):
        async def infer(_request, submission):
            return await submission

        service = InferenceService()
        captured = []

        async def fake_submit(task, *, streaming=False):
            captured.append((task, streaming))
            future = asyncio.get_running_loop().create_future()
            future.set_result(
                {
                    "text": "Pay $1.25, not $125.",
                    "language": task.input.language,
                    "model": "qwen3-asr-1.7b",
                }
            )
            return SimpleNamespace(request=task, result=future)

        with (
            patch.object(transcriptions, "infer", new=infer),
            patch.object(transcription_service, "inference", service),
            patch.object(
                service.worker, "submit", new=AsyncMock(side_effect=fake_submit)
            ),
        ):
            with_lang = await transcriptions.transcribe_audio(
                TranscriptionRequest(audio="data:audio/wav;base64,AAAA", language="en"),
                object(),
            )
            without_lang = await transcriptions.transcribe_audio(
                TranscriptionRequest(audio="data:audio/wav;base64,BBBB"),
                object(),
            )

        self.assertEqual(with_lang.text, "Pay $1.25, not $125.")
        self.assertEqual(with_lang.language, "en")
        self.assertEqual(with_lang.model, "qwen3-asr-1.7b")
        self.assertIsNone(without_lang.language)
        self.assertEqual(without_lang.model, "qwen3-asr-1.7b")
        self.assertEqual(len(captured), 2)
        self.assertEqual(
            [(task.input.feature, stream) for task, stream in captured],
            [("stt", False), ("stt", False)],
        )
        self.assertEqual(captured[0][0].input.audio, "data:audio/wav;base64,AAAA")
        self.assertEqual(captured[0][0].input.language, "en")
        self.assertEqual(captured[1][0].input.audio, "data:audio/wav;base64,BBBB")
        self.assertNotIn("language", captured[1][0].input.model_fields_set)
