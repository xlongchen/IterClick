"""Isolate negative-click randomness without changing positive sampling."""
from __future__ import annotations
import hashlib
import random
from contextlib import contextmanager


def negative_seed(seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"p018-negative/{seed}".encode()).digest()[:8], "big")


@contextmanager
def independent_negative_rng(seed: int):
    from prompts.click_simulator import ClickPromptSimulator
    original = ClickPromptSimulator.sample_negative_points

    def sample(self, *args, **kwargs):
        if not hasattr(self, "_p018_negative_rng"):
            self._p018_negative_rng = random.Random(negative_seed(seed))
        positive_rng = self.rng
        self.rng = self._p018_negative_rng
        try:
            return original(self, *args, **kwargs)
        finally:
            self.rng = positive_rng

    ClickPromptSimulator.sample_negative_points = sample
    try:
        yield
    finally:
        ClickPromptSimulator.sample_negative_points = original
