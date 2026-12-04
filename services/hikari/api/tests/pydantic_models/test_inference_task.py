import unittest

from pydantic import ValidationError

from api.pydantic_models.inference_task import (
    QWEN4_LLM_MODELS,
    InferenceTask,
    is_inkling_model,
    is_qwen4_model,
    llm_model_family,
    llm_supports_abliterated,
    llm_supports_adapters,
    normalize_reasoning_effort,
    resolve_inkling_variant_model,
    same_inkling_precision_family,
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

    def test_download_round_trips(self):
        task = InferenceTask(
            operation="download",
            input={
                "feature": "models",
                "model_id": "small",
                "license_acknowledged": True,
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

    def test_weight_variant_round_trips_and_resolves_precision_family(self):
        chat_task = InferenceTask(
            operation="completion",
            input={
                "feature": "llm",
                "messages": [{"role": "user", "text": "Hello"}],
                "weight_variant": "base",
            },
        )
        restored = InferenceTask.model_validate_json(chat_task.model_dump_json())
        self.assertEqual(restored.input.weight_variant, "base")

        dec_task = InferenceTask(
            input={
                "feature": "decisions",
                "state": "Example",
                "questions": [],
                "weight_variant": "abliterated",
            }
        )
        self.assertEqual(
            InferenceTask.model_validate_json(
                dec_task.model_dump_json()
            ).input.weight_variant,
            "abliterated",
        )

        with self.assertRaises(ValidationError):
            InferenceTask(
                operation="completion",
                input={
                    "feature": "llm",
                    "messages": [{"role": "user", "text": "Hello"}],
                    "model": "inkling-2-mini-abliterated-iq4-nl",
                    "weight_variant": "base",
                },
            )

        self.assertEqual(
            resolve_inkling_variant_model("inkling-2-mini-abliterated-iq4-nl", "base"),
            "inkling-2-mini-iq4-nl",
        )
        self.assertEqual(
            resolve_inkling_variant_model("inkling-2-mini-q8-0", "abliterated"),
            "inkling-2-mini-abliterated-q8-0",
        )
        self.assertTrue(
            same_inkling_precision_family(
                "inkling-2-mini-iq4-nl", "inkling-2-mini-abliterated-iq4-nl"
            )
        )
        self.assertFalse(
            same_inkling_precision_family(
                "inkling-2-mini-iq4-nl", "inkling-2-mini-q8-0"
            )
        )

    def test_qwen4_models_capabilities_effort_clamping_and_gating(self):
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
            self.assertFalse(llm_supports_adapters(model_id))
            self.assertFalse(llm_supports_abliterated(model_id))
            with self.assertRaises(ValueError):
                resolve_inkling_variant_model(model_id, "abliterated")
            selection = InferenceTask(
                operation="configure",
                input={"feature": "llm_selection", "model_id": model_id},
            )
            self.assertEqual(selection.input.model_id, model_id)

        self.assertEqual(llm_model_family("inkling-2-mini-iq4-nl"), "inkling-2-mini")
        self.assertTrue(llm_supports_adapters("inkling-2-mini-iq4-nl"))
        self.assertTrue(llm_supports_abliterated("inkling-2-mini-iq4-nl"))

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

        # Inkling-only features rejected on explicit Qwen 4 tasks
        with self.assertRaises(ValidationError):
            InferenceTask(
                operation="completion",
                input={
                    "feature": "llm",
                    "model": "qwen4-35b-q4-engram-q8",
                    "messages": [{"role": "user", "text": "Hello"}],
                    "weight_variant": "abliterated",
                },
            )
        with self.assertRaises(ValidationError):
            InferenceTask(
                operation="completion",
                input={
                    "feature": "llm",
                    "model": "qwen4-35b-q4-engram-q8",
                    "messages": [{"role": "user", "text": "Hello"}],
                    "adapter_slot": "active",
                    "cognitive_adapter_id": "cog-1",
                },
            )
        with self.assertRaises(ValidationError):
            InferenceTask(
                operation="generate",
                input={
                    "feature": "train_adapter",
                    "model": "qwen4-35b-q4-engram-q8",
                    "examples": [{"tokens": [1, 2], "assistant_mask": [0, 1]}],
                },
            )
