"""Time each part of the main device's update, as fog's worker runs it.

    PYTHONPATH=. uv run python bench/apply_parts.py [device]
"""
import statistics
import sys
import time

import torch

from examples.gpt import GPT

if __name__ == "__main__":
    dev = (sys.argv[1:] or ["cuda:0"])[0]
    sync = torch.cuda.synchronize
    model = GPT().to(dev)
    weights = [p for p in model.parameters() if p.requires_grad]
    sizes = [w.numel() for w in weights]
    incoming = torch.randn(sum(sizes), device=dev)
    params = torch.zeros(sum(sizes)).share_memory_()
    print(f"{len(weights)} parameter tensors, {sum(sizes) / 1e6:.1f}M values")

    def fill():
        for w in weights:
            w.grad = torch.randn_like(w)

    def add():  # fog: helpers' gradients
        for w, g in zip(weights, incoming.split(sizes)):
            w.grad += g.view_as(w)

    def unscale_loop():  # fog today
        for w in weights:
            w.grad /= 2.0 ** 14
        return bool(torch.stack([w.grad.isfinite().all() for w in weights]).all())

    def unscale_batched():  # what GradScaler does
        found = torch.zeros(1, device=dev)
        torch._amp_foreach_non_finite_check_and_unscale_(
            [w.grad for w in weights], found, torch.full((1,), 2.0 ** -14, device=dev))
        return not found.item()

    def export():  # fog: new weights to RAM for helpers
        with torch.no_grad():
            params.copy_(torch.cat([w.detach().float().flatten() for w in weights]))

    parts = [("add helpers' gradients (fog)", add), ("unscale + check, per parameter (fog)", unscale_loop),
             ("unscale + check, batched (PyTorch's)", unscale_batched)]
    for name, kw in (("default", {}), ("fused", {"fused": True})):
        opt = torch.optim.AdamW(weights, lr=3e-4, **kw)
        parts.append((f"optimizer.step(), AdamW {name} (PyTorch)", opt.step))
    parts.append(("copy weights to RAM (fog)", export))

    res = {n: [] for n, _ in parts}
    for r in range(25):  # interleave, since clocks drift
        for name, f in parts:
            fill(); sync()
            t = time.perf_counter(); f(); sync()
            if r >= 5:
                res[name].append(time.perf_counter() - t)
    for name, _ in parts:
        print(f"{name:42} {1e3 * statistics.median(res[name]):6.2f} ms")
