"""How much of a training step is fixed cost per operation?

    PYTHONPATH=. uv run python bench/overhead.py [device] [samples...]
"""
import statistics
import sys
import time
from collections import Counter

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from examples.gpt import GPT


class Count(TorchDispatchMode):
    def __init__(self):
        super().__init__(); self.ops = Counter()
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops[func.overloadpacket.__name__] += 1
        return func(*args, **(kwargs or {}))


if __name__ == "__main__":
    dev = (sys.argv[1:] or ["vulkan:1"])[0]
    sizes = [int(s) for s in sys.argv[2:]] or [1, 2, 4, 8]
    kind = dev.split(":")[0]
    if kind == "vulkan":
        import torchvulkan
        sync = lambda: torchvulkan.synchronize(dev)
    else:
        sync = torch.cuda.synchronize if kind == "cuda" else (lambda: None)

    def ms(f, n=8):
        for _ in range(3):
            f()
        sync(); ts = []
        for _ in range(n):
            t = time.perf_counter(); f(); sync(); ts.append(time.perf_counter() - t)
        return statistics.median(ts)

    tiny = torch.zeros(1, device=dev)
    for k in (1, 1000):
        def many(k=k):
            for _ in range(k):
                tiny.add_(1)
        print(f"{k:5} tiny ops then wait: {ms(many) / k * 1e6:6.1f} us each")

    model = GPT().to(dev)
    def step(B):
        tok = torch.randint(256, (B, 256), device=dev)
        def f():
            with torch.autocast(kind, dtype=torch.float16, enabled=kind != "cpu"):
                out = model(tok)
            F.cross_entropy(out.float().flatten(0, 1), tok.flatten()).backward()
            model.zero_grad(set_to_none=True)
        return f
    with Count() as c:
        step(1)()
    print(f"\none step runs {sum(c.ops.values())} operations; most common: "
          + ", ".join(f"{n} {k}" for k, n in c.ops.most_common(6)))
    print("\nsamples   step time   per sample")
    prev = None
    for B in sizes:
        t = ms(step(B))
        print(f"{B:7} {1e3 * t:9.1f} ms {1e3 * t / B:9.1f} ms")
