"""How well does the profile predict batch sizes it never measured?

    PYTHONPATH=. uv run python bench/profile_accuracy.py [device ...]
"""
import sys
import time
from functools import partial

import torch

import fog
from examples.gpt import GPT, Bytes, loss_fn

if __name__ == "__main__":
    B, held_out = 64, (3, 5, 7, 11, 20, 28, 40, 56)
    s = time.perf_counter()
    with fog.Trainer(GPT(), partial(torch.optim.AdamW, lr=3e-4), loss_fn, Bytes(), B, amp=True,
                     devices=sys.argv[1:] or None) as t:
        print(f"profiled and planned in {time.perf_counter() - s:.0f}s: {t.plan.split}")
        for k, p in t.profiles.items():
            (a, ta), (b, tb) = p.points[-2:]
            print(f"{k}: measured sizes {[n for n, _ in p.points]}")
            errs, line = [], []
            for n in held_out:
                if n > p.max_batch:
                    continue
                real = t._call(k, "loop", n, time.time(), 1.0)
                errs.append(p.alone(n) / real - 1)
                line.append((ta + (tb - ta) * (n - a) / (b - a)) / real - 1)
                print(f"   batch {n:3}: real {real * 1e3:7.1f} ms, curve {errs[-1]:+.1%}, straight line {line[-1]:+.1%}")
