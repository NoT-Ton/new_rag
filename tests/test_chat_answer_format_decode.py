from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from raglab.api import OpenRouter
from raglab.core import Config, digest, read_json, write_json
from raglab.study_types import ChatAnswer, QueryResolution, checked_call
from scripts import chat_answer_format_decode as decoder


def answer():
    return {"answer": "unchanged", "citations": [], "history_citations": [],
            "insufficient_evidence": False, "missing_information": [], "needs_clarification": False}


class ChatAnswerFormatDecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actual = read_json(Path(__file__).parent / "fixtures/study_v2_chatanswer_c0_s056.json")

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.original_structured = OpenRouter.structured
        lock = {"run_id": "unchanged-parent", "workers": 4}
        write_json(self.root / "data/study_v2/run_lock.json", lock)
        write_json(self.root / "data/study_v2/test_lock.json", lock)

    def tearDown(self):
        OpenRouter.structured = self.original_structured
        self.temp.cleanup()

    def test_actual_outputs_reject_truncation_and_preserve_every_c0_and_field(self):
        responses = self.actual["responses_in_original_attempt_order"]
        self.assertEqual(responses[0]["finish_reason"], "length")
        with self.assertRaises((ValidationError, json.JSONDecodeError)):
            decoder.decode_chat_answer(responses[0]["raw_content"])
        for response in responses[1:]:
            raw = response["raw_content"]
            with self.assertRaises(ValidationError):
                ChatAnswer.model_validate_json(raw)
            result, proof = decoder.decode_chat_answer(raw)
            self.assertEqual(result.model_dump(), json.loads(raw, strict=False))
            self.assertEqual(proof["raw_content_hash"], response["raw_content_hash"])
            self.assertIn("\f", result.answer)
            self.assertIn("\frac", result.answer)
            self.assertNotIn("\\frac", result.answer)
            self.assertFalse(proof["content_characters_replaced"])
            self.assertEqual(result.citations, json.loads(raw, strict=False)["citations"])

    def test_other_syntax_schema_and_outside_string_control_errors_still_reject(self):
        valid = json.dumps(answer())
        for raw in (valid[:-1], valid + "\x00", valid.replace('"unchanged"', '"bad\\q"'),
                    valid.replace('"unchanged"', '"bad\ftext"').replace('"citations": []', '"citations": "bad"'),
                    valid.replace('"unchanged"', '"bad\ftext"').replace('"needs_clarification": false', '"needs_clarification": false, "foreign": 1')):
            with self.subTest(raw=repr(raw)):
                with self.assertRaises((ValidationError, json.JSONDecodeError)):
                    decoder.decode_chat_answer(raw)
        result, proof = decoder.decode_chat_answer(valid)
        self.assertEqual(result.model_dump(), answer())
        self.assertIsNone(proof)

    def test_original_checked_call_chooses_first_acceptable_cached_attempt_not_last(self):
        saved = self.actual["responses_in_original_attempt_order"]
        responses = []
        for row in saved:
            responses.append({"choices": [{"finish_reason": row["finish_reason"], "message": {"content": row["raw_content"]}}],
                              "provider": "fixture", "model": "frozen-model", "usage": {"cost": 0}})
        calls = []
        def transport(endpoint, payload):
            calls.append(deepcopy(payload))
            return deepcopy(responses[len(calls)-1])
        client = OpenRouter(self.root, Config(), "offline", "fixture", transport=transport)
        manifest = decoder.install_decode(self.root)
        result = checked_call(client, "same original question", ChatAnswer)
        self.assertEqual(len(calls), 2)
        self.assertEqual(result.model_dump(), json.loads(saved[1]["raw_content"], strict=False))
        self.assertNotEqual(result.model_dump(), json.loads(saved[2]["raw_content"], strict=False))
        event = client.events[-1]
        proof = event["format_only_decoding"]
        self.assertEqual(proof["extension_manifest_hash"], digest(manifest))
        self.assertEqual(proof["request_payload_hash"], digest(calls[-1]))
        cached = client.store.cached(event["cache_key"])
        self.assertEqual(cached["choices"][0]["message"]["content"], saved[1]["raw_content"])
        self.assertNotIn("format_only_decoding", cached["_meta"])
        # Actual citation/content validators still run through unchanged checked_call.
        validator_client = OpenRouter(self.root, Config(), "offline", "fixture", namespace="validator-check",
                                      transport=lambda *args: deepcopy(responses[1]))
        with self.assertRaisesRegex(ValueError, "fixture citation rejection"):
            checked_call(validator_client, "same original question", ChatAnswer,
                         lambda value: (_ for _ in ()).throw(ValueError("fixture citation rejection")), attempts=1)

    def test_frozen_extension_rejects_source_or_parent_lock_changes(self):
        decoder.freeze_extension(self.root)
        with patch.object(decoder, "source_hash", return_value="changed-source"):
            with self.assertRaisesRegex(ValueError, "Frozen serialization extension changed"):
                decoder.freeze_extension(self.root)
        write_json(self.root / "data/study_v2/test_lock.json", {"run_id": "other"})
        with self.assertRaisesRegex(ValueError, "unchanged parent test lock"):
            decoder.install_decode(self.root)

    def test_runtime_extension_does_not_relax_other_response_schemas(self):
        raw = '{"standalone_query":"bad\fquery","needs_clarification":false,"history_only":false,"reason":"unchanged"}'
        client = OpenRouter(self.root, Config(), "offline", "fixture", transport=lambda *args: {
            "choices": [{"finish_reason": "stop", "message": {"content": raw}}], "usage": {"cost": 0}})
        decoder.install_decode(self.root)
        with self.assertRaises(ValidationError):
            client.structured("unchanged query", QueryResolution)


if __name__ == "__main__":
    unittest.main()
