import unittest

from pydantic import ValidationError

from api.pydantic_models.inference_task import (
    QWEN4_LLM_MODELS,
    InferenceTask,
    is_inkling_model,
    is_qwen4_model,
    llm_model_family,
    normalize_reasoning_effort,
)


class InferenceTaskTests(unittest.TestCase):
    def test_every_feature_round_trips(self):
        inputs = [
            {"feature": "llm", "messages": [{"role": "user", "text": "Hello"}]},
            {"feature": "image", "prompt": "Mountain"},
            {"feature": "decisions", "state": "Example", "questions": []},
            {
                "feature": "tts",
                "script": "Hello",
                "voice": {"mode": "custom", "speaker": "Ryan"},
            },
            {"feature": "stt", "audio": "data:audio/wav;base64,AAAA"},
        ]
        for value in inputs:
            with self.subTest(feature=value["feature"]):
                task = InferenceTask(input=value)
                self.assertEqual(
                    InferenceTask.model_validate_json(task.model_dump_json()), task
                )
        for body in (
            {"feature": "model_context", "model_id": "small", "context_limit": None},
            {"feature": "llm_selection", "model_id": "inkling-2-mini-q8-0"},
        ):
            with self.subTest(configure=body["feature"]):
                task = InferenceTask(operation="configure", input=body)
                self.assertEqual(
                    InferenceTask.model_validate_json(task.model_dump_json()), task
                )

    def test_download_round_trips(self):
        task = InferenceTask(
            operation="download",
            input={
                "feature": "models",
                "model_id": "small",
            },
        )
        self.assertEqual(
            InferenceTask.model_validate_json(task.model_dump_json()), task
        )
        for operation, body in (
            ("generate", {"feature": "models", "model_id": "small"}),
            ("download", {"feature": "llm"}),
        ):
            with self.assertRaises(ValidationError):
                InferenceTask(operation=operation, input=body)

    def test_context_omitted_and_explicit_null_remain_distinct(self):
        for fields in ({}, {"context_limit": None}, {"context_limit": 4096}):
            task = InferenceTask(operation="load", input={"feature": "llm", **fields})
            restored = InferenceTask.model_validate_json(task.model_dump_json())
            self.assertEqual(
                "context_limit" in restored.input.model_fields_set,
                "context_limit" in fields,
            )

    def test_invalid_feature_operation_and_input_are_rejected(self):
        for value in (
            {"input": {"feature": "unknown"}},
            {
                "input": {
                    "feature": "image",
                    "prompt": "test",
                    "checkpoint": "/tmp/weights",
                }
            },
            {"operation": "load", "input": {"feature": "image", "prompt": "test"}},
            {"operation": "completion", "input": {"feature": "llm"}},
        ):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                InferenceTask.model_validate(value)

    def test_qwen4_models_capabilities_and_effort_clamping(self):
        expected = {
            "qwen4-35b-q2-engram-q4",
            "qwen4-35b-q2-engram-q8",
            "qwen4-35b-q4-engram-q4",
            "qwen4-35b-q4-engram-q8",
            "qwen4-35b-q8-engram-q4",
            "qwen4-35b-q8-engram-q8",
        }
        self.assertEqual(QWEN4_LLM_MODELS, expected)
        for model_id in expected:
            self.assertTrue(is_qwen4_model(model_id))
            self.assertFalse(is_inkling_model(model_id))
            self.assertEqual(llm_model_family(model_id), "qwen4-35b")
            selection = InferenceTask(
                operation="configure",
                input={"feature": "llm_selection", "model_id": model_id},
            )
            self.assertEqual(selection.input.model_id, model_id)

        self.assertEqual(llm_model_family("inkling-2-mini-iq4-nl"), "inkling-2-mini")

        # Reasoning effort clamping for Qwen 4 vs unchanged for Inkling
        for raw, clamped in (
            ("none", "none"),
            ("minimal", "low"),
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("max", "xhigh"),
        ):
            self.assertEqual(
                normalize_reasoning_effort(raw, "qwen4-35b-q4-engram-q8"), clamped
            )
            self.assertEqual(
                normalize_reasoning_effort(raw, "inkling-2-mini-iq4-nl"), raw
            )
            chat = InferenceTask(
                operation="completion",
                input={
                    "feature": "llm",
                    "model": "qwen4-35b-q4-engram-q8",
                    "messages": [{"role": "user", "text": "Hello"}],
                    "reasoning_effort": raw,
                },
            )
            self.assertEqual(chat.input.reasoning_effort, clamped)

        # Removed abliterated model IDs and adapter/variant fields are rejected
        for removed in (
            {
                "operation": "configure",
                "input": {
                    "feature": "llm_selection",
                    "model_id": "inkling-2-mini-abliterated-iq4-nl",
                },
            },
            {
                "operation": "completion",
                "input": {
                    "feature": "llm",
                    "messages": [{"role": "user", "text": "Hello"}],
                    "weight_variant": "abliterated",
                },
            },
            {
                "operation": "completion",
                "input": {
                    "feature": "llm",
                    "messages": [{"role": "user", "text": "Hello"}],
                    "adapter_slot": "active",
                },
            },
            {
                "operation": "generate",
                "input": {
                    "feature": "train_adapter",
                    "examples": [{"tokens": [1, 2], "assistant_mask": [0, 1]}],
                },
            },
        ):
            with self.subTest(removed=removed), self.assertRaises(ValidationError):
                InferenceTask.model_validate(removed)
