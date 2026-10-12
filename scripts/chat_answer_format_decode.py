"""Tolerate literal C0 characters in ChatAnswer JSON strings, without edits.

This explicit runtime extension leaves frozen model requests and modules alone.
The original checked_call still determines attempt order and all answer/citation
validation remains in the original conversation code.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pydantic import ValidationError

from raglab.api import OpenRouter
from raglab.core import digest, read_json, write_json
from raglab.study_types import ChatAnswer

VERSION = "chat-answer-literal-c0-format-decode-v1"
SOURCE_PATH = "scripts/chat_answer_format_decode.py"


def source_hash():
    return digest(Path(__file__).read_text(encoding="utf-8"))


def _inside_string_controls(content):
    inside, escaped, result = False, False, []
    for position, character in enumerate(content):
        if inside:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                inside = False
            elif ord(character) < 32:
                result.append({"position": position, "codepoint": ord(character)})
        elif character == '"':
            inside = True
    return result


def decode_chat_answer(content):
    """Return the identical JSON string values, or reject non-C0/schema errors."""
    try:
        return ChatAnswer.model_validate_json(content), None
    except ValidationError as original:
        if not all(error["type"] == "json_invalid" for error in original.errors()):
            raise
        controls = _inside_string_controls(content)
        if not controls:
            raise
        try:
            json.loads(content)
        except json.JSONDecodeError as error:
            if not error.msg.startswith("Invalid control character") or error.pos not in {c["position"] for c in controls}:
                raise original
        else:
            raise original
        # This parser changes no character. Other malformed JSON still raises,
        # and the unchanged strict ChatAnswer schema checks the resulting dict.
        parsed = json.loads(content, strict=False)
        result = ChatAnswer.model_validate(parsed)
        return result, {
            "version": VERSION,
            "decoder_source_hash": source_hash(),
            "raw_content_hash": digest(content),
            "decoded_answer_hash": digest(result.model_dump()),
            "literal_inside_string_controls": controls,
            "content_characters_replaced": False,
            "original_chatanswer_schema_unchanged": True,
            "attempt_selection": "unchanged checked_call order; earliest acceptable response, no scoring",
        }


def freeze_extension(root):
    root = Path(root)
    lock = read_json(root / "data/study_v2/run_lock.json")
    if read_json(root / "data/study_v2/test_lock.json") != lock:
        raise ValueError("Require unchanged parent test lock for decoding extension")
    manifest = {
        "version": VERSION, "parent_run_id": lock["run_id"],
        "parent_lock_hash": digest(lock), "source_path": SOURCE_PATH,
        "decoder_source_hash": source_hash(),
        "scope": "ChatAnswer JSON literal C0 tolerance only; no content, model, request, citation, score or gold edits",
        "first_acceptable_attempt_policy": True,
    }
    folder = root / "data/study_v2/serialization_extensions" / VERSION
    target, snapshot = folder / "manifest.json", folder / "source_snapshot" / SOURCE_PATH
    if target.exists():
        if read_json(target) != manifest or not snapshot.exists() or digest(snapshot.read_text(encoding="utf-8")) != manifest["decoder_source_hash"]:
            raise ValueError("Frozen serialization extension changed")
    else:
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
        write_json(target, manifest)
    return manifest


def install_decode(root):
    """Install only after the extension source and unchanged lock are frozen."""
    manifest = freeze_extension(root)
    original = OpenRouter.structured
    if getattr(original, "_literal_c0_version", None):
        if original._literal_c0_version != VERSION or original._literal_c0_manifest_hash != digest(manifest):
            raise ValueError("Another runtime serialization extension is already active")
        return manifest

    def structured(client, prompt, response_type, **kwargs):
        try:
            return original(client, prompt, response_type, **kwargs)
        except ValidationError as error:
            if response_type is not ChatAnswer or not client.events or not all(e["type"] == "json_invalid" for e in error.errors()):
                raise
            event = client.events[-1]
            response = client.store.cached(event["cache_key"])
            if not response or response["choices"][0].get("finish_reason") == "length":
                raise
            request = response.get("_request", {}).get("payload", {})
            if (request.get("response_format", {}).get("json_schema", {}).get("name") != ChatAnswer.__name__
                    or request.get("messages", [{}, {}])[1].get("content") != prompt):
                raise error
            result, proof = decode_chat_answer(response["choices"][0]["message"]["content"])
            if proof is None:
                raise error
            event["format_only_decoding"] = {
                **proof, "cache_key": event["cache_key"],
                "extension_manifest_hash": digest(manifest),
                "request_payload_hash": digest(request),
            }
            return result

    structured._literal_c0_version = VERSION
    structured._literal_c0_manifest_hash = digest(manifest)
    OpenRouter.structured = structured
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "prepare":
        if args.command:
            parser.error("prepare takes no command")
        print(freeze_extension(ROOT))
        return
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    allowed = {"scripts/run_study_v2.py": "test", "scripts/run_fresh_baselines_v2.py": "new50"}
    if len(command) < 2 or command[0] not in allowed or command[1] != allowed[command[0]]:
        parser.error("Run only the unchanged parent test or fresh new50 stage")
    install_decode(ROOT)
    sys.argv = command
    runpy.run_path(str(ROOT / command[0]), run_name="__main__")


if __name__ == "__main__":
    main()
