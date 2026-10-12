from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

PROMPT_VERSION = "2026-10-03.v1"


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _replace_saved_file(temp: Path, path: Path):
    # Windows readers may briefly deny rename while reading the old file.
    # Keep replacement atomic; never truncate the live file as a fallback.
    for attempt in range(7):
        try:
            temp.replace(path)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 6:
                raise
            time.sleep(.025 * 2 ** attempt)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    _replace_saved_file(temp, path)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    _replace_saved_file(temp, path)


@dataclass
class Config:
    embedding_model: str = "qwen/qwen3-embedding-8b"
    answer_model: str = "qwen/qwen3-30b-a3b-instruct-2507"
    vision_model: str = "qwen/qwen3-vl-30b-a3b-instruct"
    embedding_dimensions: int = 4096
    query_instruction: str = "Given a question about Thai research methodology textbooks, retrieve passages that provide evidence to answer the question."
    temperature: float = 0.0
    chunk_tokens: int = 512
    overlap_tokens: int = 64
    context_tokens: int = 4096
    candidate_k: int = 50
    m2_candidates: int = 100
    rrf_constant: int = 60
    m1_term_weight: float = 0.2
    m2_coverage_weight: float = 0.6
    m2_relevance_weight: float = 0.3
    m2_redundancy_weight: float = 0.1
    mmr_lambda: float = 0.7
    max_facets: int = 4
    max_batch_usd: float = 10.0
    seed: int = 20261003
    render_dpi: int = 144
    support_batch_size: int = 5
    rates_usd_per_million: dict = field(default_factory=lambda: {
        "embedding": {"input": .1, "output": 0},
        "answer": {"input": 1, "output": 5},
        "vision": {"input": 2, "output": 10}})

    @classmethod
    def load(cls, root: Path):
        import math
        c = cls(**read_json(root / "config.json"))
        if os.environ.get("RAGLAB_MAX_BATCH_USD"):
            c.max_batch_usd = float(os.environ["RAGLAB_MAX_BATCH_USD"])
        if not 0 <= c.overlap_tokens < c.chunk_tokens:
            raise ValueError("overlap_tokens must be less than chunk_tokens")
        if c.embedding_dimensions != 4096:
            raise ValueError("This experiment fixes embedding dimensions at 4096")
        if not 1 <= c.max_facets <= 4 or c.context_tokens <= 0 or c.max_batch_usd <= 0:
            raise ValueError("Invalid facet, context or budget settings")
        if not math.isfinite(c.max_batch_usd):
            raise ValueError("Batch budget must be finite")
        if any(not isinstance(v, int) or v <= 0 for v in (c.candidate_k, c.m2_candidates, c.support_batch_size, c.rrf_constant)):
            raise ValueError("Candidate counts, support batch size and RRF constant must be positive integers")
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in (c.m1_term_weight, c.m2_coverage_weight,
            c.m2_relevance_weight, c.m2_redundancy_weight, c.mmr_lambda)):
            raise ValueError("Retrieval weights must be finite and between zero and one")
        for role in ("embedding", "answer", "vision"):
            for direction in ("input", "output"):
                rate = float(c.rates_usd_per_million[role][direction])
                if not math.isfinite(rate) or rate < 0:
                    raise ValueError("Token rate ceilings must be finite and nonnegative")
                c.rates_usd_per_million[role][direction] = rate
        return c

    @property
    def fingerprint(self):
        return digest(asdict(self))


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExtractionBlock(StrictModel):
    local_id: str
    kind: Literal["text", "heading", "formula", "definition", "table", "figure", "caption", "note"]
    text: str
    latex: str = ""
    variables: list[str] = Field(default_factory=list)
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    units: str = ""
    caption: str = ""
    dependencies: list[str] = Field(default_factory=list)
    uncertain: bool = False
    issue: str = ""


class VisionPage(StrictModel):
    printed_page: str | None = None
    blocks: list[ExtractionBlock]
    issues: list[str] = Field(default_factory=list)


class FacetPlan(StrictModel):
    facets: list[str] = Field(min_length=1, max_length=4)


class EvidenceQuote(StrictModel):
    chunk_id: str
    quote: str = Field(min_length=1)


class FacetSupport(StrictModel):
    facet_index: int
    level: Literal["none", "partial", "sufficient"]
    quotes: list[EvidenceQuote]


class BundleSupport(StrictModel):
    bundle_id: str
    support: list[FacetSupport]


class SupportResponse(StrictModel):
    bundles: list[BundleSupport]


class AnswerResponse(StrictModel):
    answer: str
    citations: list[str]
    insufficient_evidence: bool
    missing_information: list[str]


class GoldEvidence(StrictModel):
    unit_id: str
    quotes: list[str] = Field(min_length=1)


class GoldFacet(StrictModel):
    description: str
    evidence: list[GoldEvidence] = Field(min_length=1)


class GoldQuestion(StrictModel):
    question_id: str
    question: str
    category: Literal["definition", "term", "comparison", "formula", "table", "figure", "unanswerable"]
    group_id: str
    answerable: bool
    reference_answer: str
    facets: list[GoldFacet]
    reviewed: bool = False
    reviewer_note: str = ""


class DraftResponse(StrictModel):
    questions: list[GoldQuestion]


class GlossaryTerm(StrictModel):
    term_id: str
    canonical: str
    aliases: list[str]
    source_units: list[str]
    reviewed: bool = False
    verification_status: Literal["pending", "ai_verified", "human_verified"] = "pending"


class GlossaryResponse(StrictModel):
    terms: list[GlossaryTerm]


@dataclass
class Chunk:
    chunk_id: str
    unit_id: str
    document_id: str
    filename: str
    pdf_page: int
    printed_page: str | None
    kind: str
    text: str
    start: int
    end: int
    dependencies: list[str] = field(default_factory=list)

    @property
    def reference(self):
        printed = f", printed page {self.printed_page}" if self.printed_page else ""
        return f"{self.filename}, PDF page {self.pdf_page}{printed}"


@dataclass
class RetrievalResult:
    method: str
    query: str
    chunks: list[Chunk]
    ranking: list[dict]
    context: str
    context_tokens: int
    trace: dict


def context_text(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{c.chunk_id}] {c.reference}\n{c.text}" for c in chunks)


class TokenCounter:
    """Use actual Qwen tokenizers, without loading model weights."""

    def __init__(self, model: str, cache_dir: Path | None = None):
        from tokenizers import Tokenizer
        from huggingface_hub import hf_hub_download
        hf_id = {"qwen/qwen3-embedding-8b": "Qwen/Qwen3-Embedding-8B",
                 "qwen/qwen3-30b-a3b-instruct-2507": "Qwen/Qwen3-30B-A3B-Instruct-2507"}[model]
        directory = cache_dir or Path.cwd() / "data/tokenizers"
        from huggingface_hub.errors import LocalEntryNotFoundError
        try:
            path = hf_hub_download(hf_id, "tokenizer.json", cache_dir=str(directory), local_files_only=True)
        except LocalEntryNotFoundError:
            path = hf_hub_download(hf_id, "tokenizer.json", cache_dir=str(directory))
        self.tokenizer = Tokenizer.from_file(path)
        self.model = model
        self.fingerprint = hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def windows(self, text: str, size: int, overlap: int):
        offsets = self.tokenizer.encode(text, add_special_tokens=False).offsets
        if not offsets:
            return []
        result = []
        for pos in range(0, len(offsets), size - overlap):
            a = offsets[pos][0]
            b = offsets[min(pos + size, len(offsets)) - 1][1]
            result.append((a, b))
            if pos + size >= len(offsets):
                break
        return result
