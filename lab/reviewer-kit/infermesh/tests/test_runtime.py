from __future__ import annotations

import unittest

from infermesh import InferenceRequest, InferenceRuntime, MockModel, TTLCache


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class StrictBudgetModel:
    def __init__(self) -> None:
        self.calls: list[tuple[int, list[str]]] = []

    def generate_batch(self, prompts):
        raise AssertionError("configured backend must receive max_tokens")

    def generate_batch_with_max_tokens(self, prompts, *, max_tokens: int):
        self.calls.append((max_tokens, list(prompts)))
        return [f"{max_tokens}:{prompt}" for prompt in prompts]


class InferMeshTests(unittest.TestCase):
    def test_batches_requests(self) -> None:
        runtime = InferenceRuntime(MockModel(), max_batch_size=2)
        requests = [
            InferenceRequest("a", "one"),
            InferenceRequest("b", "two"),
            InferenceRequest("c", "three"),
        ]

        results = runtime.submit_many(requests)

        self.assertEqual([result.request_id for result in results], ["a", "b", "c"])
        self.assertEqual(runtime.metrics.model_calls, 2)
        self.assertEqual(runtime.metrics.batches, 2)
        self.assertEqual(runtime.metrics.total_batch_size, 3)
        self.assertEqual(results[0].batch_id, results[1].batch_id)
        self.assertNotEqual(results[1].batch_id, results[2].batch_id)

    def test_sync_backend_respects_budgets_and_original_order(self) -> None:
        model = StrictBudgetModel()
        runtime = InferenceRuntime(model, max_batch_size=4)
        requests = [
            InferenceRequest("1", "first", max_tokens=7),
            InferenceRequest("2", "second", max_tokens=7),
            InferenceRequest("3", "third", max_tokens=8),
            InferenceRequest("4", "fourth", max_tokens=7),
        ]
        results = runtime.submit_many(requests)
        self.assertEqual(
            [r.text for r in results],
            ["7:first", "7:second", "8:third", "7:fourth"],
        )
        self.assertEqual(
            model.calls, [(7, ["first", "second"]), (8, ["third"]), (7, ["fourth"])],
        )
        self.assertEqual(runtime.metrics.model_calls, 3)
        self.assertEqual(results[0].batch_id, results[1].batch_id)
        self.assertNotEqual(results[1].batch_id, results[2].batch_id)
        self.assertTrue(runtime.submit(InferenceRequest("5", "first", max_tokens=7)).cached)
        self.assertFalse(runtime.submit(InferenceRequest("6", "first", max_tokens=8)).cached)

    def test_second_request_is_cached(self) -> None:
        runtime = InferenceRuntime(MockModel())
        request = InferenceRequest("first", "cache me")

        first = runtime.submit(request)
        second = runtime.submit(InferenceRequest("second", "cache me"))

        self.assertFalse(first.cached)
        self.assertTrue(second.cached)
        self.assertEqual(first.text, second.text)
        self.assertEqual(runtime.metrics.model_calls, 1)
        self.assertEqual(runtime.metrics.cache_hits, 1)

    def test_cache_expires(self) -> None:
        clock = FakeClock()
        cache = TTLCache(ttl_seconds=5.0, time_fn=clock)
        cache.put("key", "value")

        self.assertEqual(cache.get("key"), "value")
        clock.now = 5.0
        self.assertIsNone(cache.get("key"))

    def test_empty_custom_cache_keeps_its_clock_and_ttl(self) -> None:
        clock = FakeClock()
        cache = TTLCache(ttl_seconds=5.0, time_fn=clock)
        runtime = InferenceRuntime(MockModel(), cache=cache)
        self.assertFalse(runtime.submit(InferenceRequest("first", "same")).cached)
        self.assertEqual(len(cache), 1)
        self.assertTrue(runtime.submit(InferenceRequest("hit", "same")).cached)
        clock.now = 5.0
        self.assertFalse(runtime.submit(InferenceRequest("expired", "same")).cached)

    def test_invalid_outputs_are_never_cached(self) -> None:
        class BadModel:
            outputs = [None]

            def generate_batch(self, prompts):
                return self.outputs

        model = BadModel()
        cache = TTLCache()
        runtime = InferenceRuntime(model, cache=cache)
        for outputs in ([None], "x", [], ["a", "b"]):
            model.outputs = outputs
            with self.assertRaises(RuntimeError):
                runtime.submit(InferenceRequest("invalid", "prompt"))
            self.assertEqual(len(cache), 0)
        model.outputs = ["valid"]
        self.assertEqual(runtime.submit(InferenceRequest("valid", "prompt")).text, "valid")

    def test_sync_latency_history_is_bounded(self) -> None:
        runtime = InferenceRuntime(MockModel())
        for i in range(3000):
            runtime.submit(InferenceRequest(str(i), "same"))
        self.assertEqual(len(runtime.metrics.latencies_ms), 2048)
        self.assertEqual(runtime.metrics.snapshot()["requests"], 3000)

    def test_cache_capacity_evicts_least_recently_used_entry(self) -> None:
        cache = TTLCache(max_entries=2)
        cache.put("a", "A")
        cache.put("b", "B")
        self.assertEqual(cache.get("a"), "A")
        cache.put("c", "C")
        self.assertEqual(len(cache), 2)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.get("a"), "A")
        self.assertEqual(cache.get("c"), "C")
        for capacity in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                TTLCache(max_entries=capacity)

    def test_nonfinite_cache_ttl_is_rejected(self) -> None:
        for ttl in (float("nan"), float("inf"), 0, -1):
            with self.assertRaises(ValueError):
                TTLCache(ttl_seconds=ttl)

    def test_rejects_invalid_request(self) -> None:
        with self.assertRaises(ValueError):
            InferenceRequest("", "prompt")
        with self.assertRaises(ValueError):
            InferenceRequest("id", "")
        with self.assertRaises(ValueError):
            InferenceRequest("id", "prompt", max_tokens=0)


if __name__ == "__main__":
    unittest.main()
