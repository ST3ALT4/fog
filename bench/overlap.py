"""Step time of a forced split, with gradients sent during backward or after it.

    PYTHONPATH=. uv run python bench/overlap.py [main] [helper] [helper's samples]
"""
import sys
import time
from functools import partial

import torch

import fog
from examples.gpt import GPT, Bytes, loss_fn

if __name__ == "__main__":
    main, helper, n = (sys.argv[1:] + ["cuda:0", "vulkan:1", "4"][len(sys.argv) - 1:])[:3]
    B, n = 64, int(n)
    runs = [("alone", {main: B}, True), ("split, copy after backward", {main: B - n, helper: n}, False),
            ("split, copy during backward", {main: B - n, helper: n}, True), ("alone again", {main: B}, True)]
    for label, split, overlap in runs:
        with fog.Trainer(GPT(), partial(torch.optim.AdamW, lr=3e-4), loss_fn, Bytes(), B, amp=True,
                         devices=list(split), plan=fog.Plan(main, split, 0), overlap=overlap, log=lambda *_: None) as t:
            t.fit(10)
            s = time.perf_counter(); t.fit(30)
            print(f"{label:28} {split}: {(time.perf_counter() - s) / 30 * 1e3:6.1f} ms/step", flush=True)
