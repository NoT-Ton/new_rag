from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
from threading import Event, local
from types import SimpleNamespace
import unittest

from raglab.core import Config, StrictModel
from raglab.study_v2.base import ResearchClient


class ResearchClientConcurrencyTests(unittest.TestCase):
    def test_concurrent_recovery_uses_own_response_and_marks_own_event(self):
        expected = {"A":"source A\nliteral text", "B":"source B\nliteral text"}
        calls = []

        def transport(endpoint,payload):
            label = payload["messages"][1]["content"]
            calls.append(label)
            return {"id":label,"provider":"offline fixture","model":payload["model"],
                "usage":{"cost":0,"prompt_tokens":1,"completion_tokens":1},
                "choices":[{"finish_reason":"stop","message":{
                    "content":'{"text":"'+expected[label]+'"}'}}]}

        with tempfile.TemporaryDirectory() as directory:
            client = ResearchClient(Path(directory),Config(),"offline-race","test",
                namespace="thread-local-recovery",transport=transport)

            def race(cache_hit):
                a_at_decoder,b_at_decoder,a_finished = Event(),Event(),Event()
                invoking_thread = local()
                latest_seen_by_a,annotations_after_a = [],[]
                first_event = len(client.events)

                class RacePayload(StrictModel):
                    text: str

                    @classmethod
                    def model_validate_json(cls,content,*args,**kwargs):
                        if expected["A"] in content:
                            a_at_decoder.set()
                            if not b_at_decoder.wait(5):
                                raise TimeoutError("B did not reach its decoder")
                            latest_seen_by_a.append(client.events[-1]["response_id"])
                        elif expected["B"] in content:
                            # B's request/event is now complete. Hold its strict
                            # decoder until A recovers with B as the latest event.
                            b_at_decoder.set()
                            if invoking_thread.label=="B" and not a_finished.wait(5):
                                raise TimeoutError("A did not finish recovery")
                        return super().model_validate_json(content,*args,**kwargs)

                def invoke(label):
                    invoking_thread.label = label
                    try:
                        result = client.structured(label,RacePayload,max_tokens=32)
                        if label=="A":
                            annotations_after_a.extend(bool(e.get("serialization_recovery"))
                                for e in client.events[first_event:])
                        return result.text
                    finally:
                        if label=="A":
                            a_finished.set()

                with ThreadPoolExecutor(max_workers=2) as pool:
                    a = pool.submit(invoke,"A")
                    self.assertTrue(a_at_decoder.wait(5),"A must be parsing before B starts")
                    b = pool.submit(invoke,"B")
                    self.assertEqual(a.result(timeout=10),expected["A"],
                        "Thread A recovered another request's response")
                    self.assertEqual(b.result(timeout=10),expected["B"])

                # The old shared-events recovery would return B's text for A
                # and annotate B's event. Both failures are forced here.
                self.assertEqual(latest_seen_by_a,["B","B"])
                self.assertEqual(annotations_after_a,[True,False])
                events = client.events[first_event:]
                self.assertEqual([e["response_id"] for e in events],["A","B"])
                self.assertEqual([e["cache_hit"] for e in events],[cache_hit,cache_hit])
                self.assertTrue(all(e.get("serialization_recovery") for e in events))
                for event in events:
                    cached = client.store.cached(event["cache_key"])
                    self.assertEqual(cached["choices"][0]["message"]["content"],
                        '{"text":"'+expected[event["response_id"]]+'"}')

            race(cache_hit=False)
            race(cache_hit=True)
            # A shared response slot reproduces the original race and must fail
            # this same assertion; this is a deterministic negative control.
            client._decode_state = SimpleNamespace()
            with self.assertRaisesRegex(AssertionError,"Thread A recovered another request's response"):
                race(cache_hit=True)
            self.assertEqual(calls,["A","B"])
            self.assertEqual(len(client.store.ledger("offline-race")),2)


if __name__=="__main__":
    unittest.main()
