"""Is a device compute bound or memory bound on the example GPT?

Times each kind of operation in one training step (forward + backward, at the
real shapes), and compares what it reaches with the device's own peaks.

    PYTHONPATH=. uv run python bench/roofline.py [device] [samples]
"""
import statistics
import sys
import time

import torch
import torch.nn.functional as F

if __name__ == "__main__":
    dev, B = (sys.argv[1:] + ["vulkan:1", "4"][len(sys.argv) - 1:])[:2]
    B, T, D, H, L, V = int(B), 256, 384, 6, 6, 256
    kind = dev.split(":")[0]
    if kind == "vulkan":
        import torchvulkan
        sync = lambda: torchvulkan.synchronize(dev)
    elif kind == "cuda":
        sync = torch.cuda.synchronize
    else:
        sync = lambda: None
    amp = lambda: torch.autocast(kind, dtype=torch.float16, enabled=kind != "cpu")

    def ms(f, n=10):
        for _ in range(3):
            f()
        sync()
        ts = []
        for _ in range(n):
            t = time.perf_counter(); f(); sync(); ts.append(time.perf_counter() - t)
        return statistics.median(ts)

    # Peaks
    big = torch.empty(64 * 2**20, device=dev)
    out = torch.empty_like(big)
    bw = 2 * big.numel() * 4 / ms(lambda: out.copy_(big)) / 1e9
    a = torch.randn(4096, 4096, device=dev).half()
    peak = 2 * 4096**3 / ms(lambda: a @ a) / 1e12
    tiny = torch.zeros(1, device=dev)
    launch = ms(lambda: tiny.add_(1), 50) * 1e6
    print(f"{dev}: memory copy {bw:.0f} GB/s, fp16 matmul {peak:.2f} TFLOP/s, one tiny op {launch:.0f} us")
    print(f"balance point: {peak * 1e3 / bw:.0f} FLOP per byte; below that an op is memory bound\n")

    def part(name, count, fn, flops, bytes_):
        t = ms(fn)
        tf, gb = flops / t / 1e12, bytes_ / t / 1e9
        limit = "memory" if flops / bytes_ < peak * 1e3 / bw else "compute"
        rows.append((name, count * t))
        print(f"{name:26} x{count:<3} {1e3 * count * t:7.1f} ms   {tf:5.2f} TFLOP/s ({tf / peak:4.0%})  "
              f"{gb:6.0f} GB/s ({gb / bw:4.0%})   expected {limit} bound")

    rows = []
    N = B * T
    for name, i, o in (("linear qkv", D, 3 * D), ("linear out", D, D), ("linear mlp up", D, 4 * D),
                       ("linear mlp down", 4 * D, D), ("linear head", D, V)):
        lin = torch.nn.Linear(i, o).to(dev)
        x = torch.randn(N, i, device=dev, requires_grad=True)
        def f(lin=lin, x=x):
            with amp():
                y = lin(x)
            y.float().sum().backward()
        part(name, L if name != "linear head" else 1, f, 3 * 2 * N * i * o, 2 * (3 * N * (i + o) + 3 * i * o))
    q = torch.randn(B, H, T, D // H, device=dev, requires_grad=True)
    def att():
        with amp():
            y = F.scaled_dot_product_attention(q, q, q, is_causal=True)
        y.float().sum().backward()
    part("attention", L, att, 3 * 4 * B * H * T * T * (D // H), 2 * 3 * 4 * B * T * D)
    x = torch.randn(B, T, D, device=dev, requires_grad=True)
    ln = torch.nn.LayerNorm(D).to(dev)
    part("layer norm", 2 * L + 1, lambda: ln(x).sum().backward(), 3 * 8 * N * D, 4 * 4 * N * D)
    h = torch.randn(B, T, 4 * D, device=dev, requires_grad=True)
    part("gelu", L, lambda: F.gelu(h).sum().backward(), 3 * 10 * N * 4 * D, 4 * 3 * N * 4 * D)
    logits = torch.randn(N, V, device=dev, requires_grad=True)
    y = torch.randint(V, (N,), device=dev)
    part("cross entropy", 1, lambda: F.cross_entropy(logits, y).backward(), 3 * 5 * N * V, 4 * 3 * N * V)

    # The real thing, for comparison
    sys.path.insert(0, ".")
    from examples.gpt import GPT
    model = GPT().to(dev)
    tok = torch.randint(V, (B, T), device=dev)
    def whole():
        with amp():
            out = model(tok)
        F.cross_entropy(out.float().flatten(0, 1), tok.flatten()).backward()
        model.zero_grad(set_to_none=True)
    total = ms(whole)
    print(f"\nsum of parts {1e3 * sum(t for _, t in rows):.0f} ms, whole step {1e3 * total:.0f} ms "
          f"(the rest: residual adds, reshapes, gradient sums and per-op overhead)")
