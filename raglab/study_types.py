"""Versioned schemas for the AI-verified conversational pilot study."""
from __future__ import annotations

import json
from typing import Literal

from pydantic import Field, ValidationError, create_model

from .api import APIError, BudgetExceeded
from .core import StrictModel, GoldFacet, GlossaryTerm

STUDY_VERSION = "conversation-study-v1"
MAIN_METHODS = ["B0", "M1", "M2"]
ABLATIONS = ["M1_no_adaptive", "M1_no_terms", "M2_rank", "M2_mmr", "M2_no_dependencies"]
CATEGORY = Literal["definition", "term", "comparison", "formula", "table", "figure", "unanswerable", "memory"]
SINGLE_TARGETS = {"definition": 15, "term": 15, "comparison": 15, "formula": 15, "table": 10, "figure": 10, "unanswerable": 10}
CHAT_TARGETS = {"definition": 5, "term": 5, "comparison": 10, "formula": 5, "table": 10, "figure": 5, "unanswerable": 5, "memory": 15}
PATTERNS = ["reference"] * 6 + ["correction"] * 4 + ["comparison"] * 4 + ["topic_switch"] * 3 + ["insufficient_context"] * 3


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class HistoryQuote(StrictModel):
    turn_id: str
    quote: str = Field(min_length=1)


class CaseDraft(StrictModel):
    question: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    category: CATEGORY
    grounding: Literal["corpus", "history", "mixed", "unanswerable"]
    facets: list[GoldFacet]
    history_evidence: list[HistoryQuote]
    expected_behavior: str


class CaseSet(StrictModel):
    cases: list[CaseDraft] = Field(min_length=1, max_length=3)


def case_schema(categories):
    """Constrain category/grounding per turn, avoiding an ambiguous heterogeneous array."""
    def typed_case(category, position):
        fields = {"category": (Literal[category], ...)}
        if category == "memory":
            fields.update(grounding=(Literal["history"], ...), facets=(list[GoldFacet], Field(max_length=0)),
                history_evidence=(list[HistoryQuote], Field(min_length=1)))
        elif category == "unanswerable":
            fields.update(grounding=(Literal["unanswerable"], ...), facets=(list[GoldFacet], Field(max_length=0)))
        else:
            fields.update(grounding=(Literal["corpus", "mixed"], ...), facets=(list[GoldFacet], Field(min_length=2 if category == "comparison" else 1,max_length=4)))
        if position == 0:
            fields["history_evidence"] = (list[HistoryQuote], Field(max_length=0))
        return create_model(f"Case_{position}_{category}", __base__=CaseDraft, **fields)
    if len(categories) == 1:
        case = typed_case(categories[0],0)
        return create_model("CaseSet_"+categories[0], __base__=StrictModel,
            cases=(list[case], Field(min_length=1,max_length=1)))
    class ConversationSet(StrictModel):
        @property
        def cases(self):
            return [self.turn_1, self.turn_2, self.turn_3]
    return create_model("CaseSet_"+"_".join(categories), __base__=ConversationSet,
        **{f"turn_{i+1}": (typed_case(cat,i), ...) for i,cat in enumerate(categories)})


class CheckItem(StrictModel):
    item_id: str
    approved: bool
    reason: str


class Checks(StrictModel):
    checks: list[CheckItem]


class Verdict(StrictModel):
    approved: bool
    reason: str


class TermSet(StrictModel):
    terms: list[GlossaryTerm]


class MemoryFact(StrictModel):
    source_turn_id: str
    role: Literal["user", "assistant"]
    quote: str


class MemorySelection(StrictModel):
    facts: list[MemoryFact]


class QueryResolution(StrictModel):
    standalone_query: str
    needs_clarification: bool
    history_only: bool
    reason: str


class ChatAnswer(StrictModel):
    # Finite schema bounds prevent guided decoders from repeating citation IDs indefinitely.
    # These common limits apply to every method and do not change the evidence budget.
    answer: str = Field(max_length=4000)
    citations: list[str] = Field(max_length=20)
    history_citations: list[str] = Field(max_length=12)
    insufficient_evidence: bool
    missing_information: list[str] = Field(max_length=8)
    needs_clarification: bool


class AnswerGrade(StrictModel):
    correctness_completeness_0_4: int = Field(ge=0, le=4)
    citation_support_fraction: float = Field(ge=0, le=1)
    unsupported_claims: int = Field(ge=0)
    history_accuracy: float | None = Field(ge=0, le=1)
    insufficient_response_correct: bool | None
    reason: str


def checked_call(client, prompt, schema, check=None, *, max_tokens=4096, attempts=3):
    """Retry malformed output with a new repair prompt, never replay bad cache forever."""
    base = STUDY_VERSION + "\n" + prompt
    feedback = ""
    output_limit = max_tokens
    for attempt in range(attempts):
        result = None
        try:
            result = client.structured(base + feedback, schema, max_tokens=output_limit)
            if check:
                check(result)
            return result
        except BudgetExceeded:
            raise
        except APIError as exc:
            if "JSON output truncated" not in str(exc):
                raise
            error = str(exc)
            output_limit = min(12000, output_limit * 2)
        except (ValueError, ValidationError, AssertionError) as exc:
            error = str(exc)
        if attempt == attempts - 1:
            raise ValueError(f"Validated {schema.__name__} failed after {attempts} attempts: {error}")
        feedback = (f"\nREPAIR ATTEMPT {attempt + 1}: Previous output was rejected: {error[:1800]}. "
            "Return a corrected complete response, keeping the required counts and grounded quotations.")
        if result is not None:
            feedback += "\nPREVIOUS OUTPUT:\n" + result.model_dump_json()
    raise AssertionError("Unreachable")
