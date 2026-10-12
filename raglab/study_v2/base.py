from __future__ import annotations

import copy
import json
from pathlib import Path
from threading import local

from pydantic import ValidationError

from ..api import OpenRouter
from ..core import digest, read_json, read_jsonl, write_json

VERSION = "conversation-study-v2"
MAIN_METHODS = ["B0", "M1", "M2", "M3"]
M3_CONTROLS = ["M3_no_rerank", "M3_seed_context"]


def decode_structured(response_type, content):
    """Recover JSON whitespace controls without changing any source string.

    Some provider math annotations contain literal form feed characters. These
    remain unchanged and cannot become valid source quotations by decoding.
    """
    try:
        return response_type.model_validate_json(content)
    except ValidationError as original_error:
        if not any(e.get("type") == "json_invalid" for e in original_error.errors()):
            raise
        if any(ord(ch) < 32 and ch not in "\n\r\t\f" for ch in content):
            raise
        try:
            parsed = json.loads(content, strict=False)
        except (ValueError, TypeError):
            raise original_error
        return response_type.model_validate(parsed)


class ResearchClient(OpenRouter):
    """Book audit/ranking/judge serialization recovery; generation stays v1."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._decode_state = local()

    def _request(self, *args, **kwargs):
        response = super()._request(*args, **kwargs)
        self._decode_state.response = response
        return response

    def structured(self, prompt, response_type, **kwargs):
        try:
            return super().structured(prompt, response_type, **kwargs)
        except ValidationError as error:
            if not any(e.get("type") == "json_invalid" for e in error.errors()) or not self.events:
                raise
            # M3 issues two requests concurrently on this client. Recover the
            # response belonging to this thread, never another request's event.
            response = getattr(self._decode_state, "response", None)
            if not response:
                raise
            result = decode_structured(response_type, response["choices"][0]["message"]["content"])
            key = response["_meta"]["cache_key"]
            for event in reversed(self.events):
                if event["cache_key"] == key:
                    event["serialization_recovery"] = "unescaped JSON whitespace controls; source strings preserved"
                    break
            return result


def paths(root):
    return Path(root) / "data/study_v2", Path(root) / "outputs/study_v2"


def client_for(root, config, phase, namespace):
    client_type = OpenRouter if phase == "v2_answer" else ResearchClient
    return client_type(root, config, "preparation-v1", phase, namespace=VERSION + ":" + str(namespace))


def original_snapshot(root):
    snapshot = read_json(Path(root) / "data/study_v1/snapshot.json")
    if snapshot["study_hash"] != digest({k: v for k, v in snapshot.items() if k != "study_hash"}):
        raise ValueError("Original gold snapshot changed")
    corpus = read_json(Path(root) / "data/corpus.json")
    if corpus["corpus_hash"] != snapshot["corpus_hash"]:
        raise ValueError("Corpus changed since v1")
    return snapshot


def load_effective_cases(root):
    data, _ = paths(root)
    originals = original_snapshot(root)["questions"]
    overlay_path = data / "resolved_original.jsonl"
    if not overlay_path.exists():
        overlay_path = data / "audited_original.jsonl"
    audited = read_jsonl(overlay_path)
    if audited:
        if len(audited) != 150 or {q["question_id"] for q in audited} != {q["question_id"] for q in originals}:
            raise ValueError("Audit overlay does not match original 150")
        by_id = {q["question_id"]: q for q in originals}
        for q in audited:
            for key in ("question", "category", "conversation_id", "turn_index", "split", "group_id"):
                if q[key] != by_id[q["question_id"]][key]:
                    raise ValueError("Audit changed a locked question identity")
        originals = audited
    return copy.deepcopy(originals + read_jsonl(data / "new_questions.jsonl"))


def load_snapshot(root):
    data, _ = paths(root)
    snapshot = read_json(data / "snapshot.json")
    if snapshot["study_hash"] != digest({k: v for k, v in snapshot.items() if k != "study_hash"}):
        raise ValueError("v2 snapshot hash changed")
    if snapshot["questions"] != load_effective_cases(root):
        raise ValueError("Effective gold changed after freeze")
    original_snapshot(root)
    return snapshot


def protect_original(root):
    data, _ = paths(root)
    target = data / "protected_original.json"
    if target.exists():
        # Freeze the original artifact inventory as well as its bytes. Newly
        # created v2 workbooks are separate deliverables, not v1 artifacts.
        protected = read_json(target)
        for name, expected in protected.items():
            source = Path(root) / name
            if not source.is_file() or digest(source.read_bytes().hex()) != expected:
                raise ValueError("An original protected artifact changed: " + name)
        return protected
    files = [Path(root) / "data/corpus.json", Path(root) / "data/index.json",
             Path(root) / "data/study_v1/snapshot.json", Path(root) / "data/study_v1/run_lock.json",
             Path(root) / "outputs/study_v1/results.jsonl"]
    files += list((Path(root) / "outputs/01a100ad-bcd6-7540-8734-1b1dfa58e045").glob("*.xlsx"))
    hashes = {p.relative_to(root).as_posix(): digest(p.read_bytes().hex()) for p in files}
    write_json(target, hashes)
    return hashes
