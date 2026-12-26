from __future__ import annotations

import json

from .runtime import InferenceRequest, InferenceRuntime, MockModel


def main() -> None:
    runtime = InferenceRuntime(model=MockModel(), max_batch_size=2)
    requests = [
        InferenceRequest("req-1", "Explain batching"),
        InferenceRequest("req-2", "Explain caching"),
        InferenceRequest("req-3", "Explain metrics"),
    ]

    print("First run")
    for result in runtime.submit_many(requests):
        print(result)

    print("\nSecond run: cache should answer every request")
    for result in runtime.submit_many(requests):
        print(result)

    print("\nMetrics")
    print(json.dumps(runtime.metrics.snapshot(), indent=2))


if __name__ == "__main__":
    main()
