"""Pressure admission adapted from safety-counterfactual-decoding's AssignmentBackoff."""
from dataclasses import dataclass
import json
import threading
import time

import httpx


@dataclass
class AssignmentBackoff:
    ceiling: int
    limit: int = 0
    last_misses: int = 0
    next_cut: float = 0.0
    healthy_since: float | None = None

    def __post_init__(self):
        self.limit = self.ceiling

    def update(self, now, usage, misses, active):
        # Position-wise requests intentionally bypass radix-cache insertion;
        # their cache misses are expected and must not collapse concurrency.
        pressure = usage > 0.9
        self.last_misses = misses
        if pressure:
            self.healthy_since = None
            if now >= self.next_cut:
                self.limit = max(1, min(self.limit, active) - 32)
                self.next_cut = now + 5
        elif usage <= 0.85:
            if self.healthy_since is None:
                self.healthy_since = now
            if now - self.healthy_since >= 10:
                self.limit = min(self.ceiling, self.limit + 32)
                self.healthy_since = now
        else:
            self.healthy_since = None


class EndpointAdmission:
    def __init__(self, ceiling, stopped, client, endpoint):
        self.policy = AssignmentBackoff(ceiling)
        self.stopped, self.client, self.endpoint = stopped, client, endpoint
        self.condition = threading.Condition()
        self.active = self.misses = 0
        self.finished = threading.Event()
        self.error = None
        self.feedback = threading.Thread(target=self._feedback)
        self.feedback.start()

    def acquire(self):
        with self.condition:
            while self.active >= self.policy.limit and not self.stopped.is_set():
                self.condition.wait(timeout=1)
            if self.stopped.is_set():
                return False
            self.active += 1
            return True

    def release(self):
        with self.condition:
            self.active -= 1
            self.condition.notify()

    def observe(self, row, seed_depth):
        meta = row.get('response', {}).get('meta_info', {})
        if 'cached_tokens' in meta and seed_depth - meta['cached_tokens'] >= 64:
            with self.condition:
                self.misses += 1
            return True
        return False

    def _feedback(self):
        try:
            while not self.finished.wait(1):
                try:
                    response = self.client.get(self.endpoint.rstrip('/') + '/v1/loads', timeout=15)
                    response.raise_for_status()
                except httpx.HTTPError:
                    continue
                loads = response.json()['loads']
                usage = sum(load['num_used_tokens'] for load in loads) / sum(
                    load['max_total_num_tokens'] for load in loads)
                with self.condition:
                    previous = self.policy.limit
                    self.policy.update(time.monotonic(), usage, self.misses, self.active)
                    if previous != self.policy.limit:
                        print(json.dumps({'endpoint': self.endpoint, 'concurrency': self.policy.limit,
                            'previous': previous, 'pool_usage': usage, 'cache_misses': self.misses}), flush=True)
                    self.condition.notify_all()
        except Exception as error:
            self.error = error
            self.stopped.set()
            with self.condition:
                self.condition.notify_all()

    def close(self):
        self.finished.set()
        self.feedback.join()
        if self.error is not None:
            raise self.error
