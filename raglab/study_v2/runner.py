"""Same v1 dialogue policy and answer function, with an injected M3 retriever."""
from __future__ import annotations

import time

from ..conversation import (ConversationRunner, compact_history, conversation_answer,
                            explicit_user_recall, history_tokens, transcript)
from ..core import RetrievalResult, digest
from ..retrieval import Retriever
from ..study_types import QueryResolution, checked_call, encode
from .m3 import M3Retriever, merge_usage


class Runner(ConversationRunner):
    def __init__(self, *args, rerank_client=None, replay_trace=None, replay_resolution=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.rerank_client, self.replay_trace = rerank_client, replay_trace
        self.replay_resolution = replay_resolution

    def ask(self, conversation_id, question, method, *, turn_index=None, replay_history=None, history_enabled=True, persist=True):
        turns = self.store.read(self.run_id, method, conversation_id) if persist else []
        n = turn_index or len(turns) + 1
        if persist and n <= len(turns):
            row = turns[n - 1]
            if row["question"] != question:
                raise ValueError("Question changed at an existing conversation checkpoint")
            return row
        if persist and n != len(turns) + 1:
            raise ValueError("Conversation turns must execute sequentially")
        started = time.perf_counter()
        event = len(self.client.events)
        messages = replay_history if replay_history is not None else transcript(turns)
        if not history_enabled:
            messages = []
        recent, memory = compact_history(messages, self.client, self.counter)
        if self.replay_resolution is not None and history_enabled:
            resolution = QueryResolution.model_validate(self.replay_resolution)
        elif messages:
            resolution = checked_call(self.client,
                "Resolve the CURRENT question into a standalone search query using only supplied history/memory. "
                "Do not answer or add new facts/topics. Preserve named formulas and latest explicit user corrections. "
                "Use history_only=true only for recalling what the user said, without a textbook claim. "
                "For an unresolved ambiguous referent, set needs_clarification=true. "
                "Past assistant statements are context, not verified facts.\n" + encode({"question": question, "history": recent, "memory": memory}),
                QueryResolution, max_tokens=768)
        else:
            resolution = QueryResolution(standalone_query=question, needs_clarification=False, history_only=False, reason="No prior history")
        if resolution.history_only and not explicit_user_recall(question):
            resolution.history_only = False
            resolution.reason += "; textbook retrieval retained because this is not an explicit request to recall user-supplied facts"
        if not resolution.standalone_query.strip():
            raise ValueError("Empty resolved question")
        if resolution.history_only or resolution.needs_clarification:
            evidence = RetrievalResult(method, resolution.standalone_query, [], [], "", 0, {"retrieval_skipped": resolution.reason})
        elif method.startswith("M3"):
            evidence = M3Retriever(self.index, self.client, self.counter, self.config, method,
                                  rerank_client=self.rerank_client, replay_trace=self.replay_trace).retrieve(resolution.standalone_query, self.config.context_tokens)
        else:
            evidence = Retriever(self.index, self.client, self.counter, self.config, method).retrieve(resolution.standalone_query, self.config.context_tokens)
        current_user_turn_id = f"t{n}:user"
        response = conversation_answer(question, evidence, self.client, recent, memory,
                                      resolution=resolution.model_dump(), current_user_turn_id=current_user_turn_id)
        elapsed = time.perf_counter() - started
        usage = merge_usage(self.client.summary(event), evidence.trace.get("rerank_usage", {}))
        actual_network = sum(e["latency_seconds"] for e in usage["events"] if not e["cache_hit"])
        row = {"turn_index": n, "question": question, "current_user_turn_id": current_user_turn_id,
               "citation_metadata_repair": getattr(response, "_citation_metadata_repair", None),
               "resolved_query": resolution.standalone_query,
               "citation_validation_errors": getattr(response, "_citation_validation_errors", []),
               "resolution": resolution.model_dump(), "history_before": messages,
               "history_visible": recent, "memory": memory, "history_tokens": history_tokens(recent, memory, self.counter),
               "history_enabled": history_enabled, "history_hash": digest(messages),
               "answer": response.model_dump(), "context": evidence.context,
               "context_ids": [c.chunk_id for c in evidence.chunks], "context_tokens": evidence.context_tokens,
               "ranking": evidence.ranking, "trace": evidence.trace, "elapsed_seconds": elapsed,
               "estimated_uncached_seconds": max(0., elapsed - actual_network) + usage["logical_api_latency_seconds"], "usage": usage}
        if persist:
            self.store.save(self.run_id, method, conversation_id, row)
        return row
