"""Controlled toy benchmarks: minimum versus maximum of two digits.

The mini-benchmark tests continual learning machinery, NOT language intelligence.
"""
import random
import torch
from .model import encode


def make_data(seed=42):
    pairs = [(a, b) for a in range(10) for b in range(10)]
    rng = random.Random(seed)
    rng.shuffle(pairs)
    sets = {"train": pairs[:70], "val": pairs[70:85], "test": pairs[85:]}
    output = {}
    for name, fn, code in (("old", min, "m"), ("new", max, "M")):
        output[name] = {}
        for split, subset in sets.items():
            prompts = [f"{code}{a},{b}=" for a, b in subset]
            labels = torch.tensor([fn(a, b) for a, b in subset], dtype=torch.long)
            output[name][split] = (encode(prompts), labels)
    return output
