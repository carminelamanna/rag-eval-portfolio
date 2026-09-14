import time

# Cost in EUR is not tracked here: retrieval/rerank use local models only.
# When a paid LLM is added to the pipeline, compute cost separately
# (e.g. token_count * price_per_token) alongside latency.


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed_ms = (time.perf_counter() - self.start) * 1000
