"""Hardware or software? Clock speed under load, and attention written by hand
against the backend's own attention, on the same GPU.

    PYTHONPATH=. uv run python bench/igpu_check.py [vulkan device] [freq file]
"""
import statistics
import sys
import threading
import time

import torch
import torch.nn.functional as F

if __name__ == "__main__":
    dev = (sys.argv[1:] or ["vulkan:1"])[0]
    freq_file = (sys.argv[2:] or ["/sys/class/drm/card1/gt_act_freq_mhz"])[0]
    import torchvulkan
    sync = lambda: torchvulkan.synchronize(dev)
    amp = lambda: torch.autocast("vulkan", dtype=torch.float16)

    clocks, stop = [], threading.Event()
    def sample():
        while not stop.is_set():
            clocks.append(int(open(freq_file).read())); time.sleep(.05)

    def run(name, f, secs=3.0, flops=None):
        for _ in range(3):
            f()
        sync()
        clocks.clear(); stop.clear()
        th = threading.Thread(target=sample); th.start()
        ts, t0 = [], time.perf_counter()
        while time.perf_counter() - t0 < secs:
            t = time.perf_counter(); f(); sync(); ts.append(time.perf_counter() - t)
        stop.set(); th.join()
        t = statistics.median(ts)
        extra = f", {flops / t / 1e12:.2f} TFLOP/s" if flops else ""
        print(f"{name:44} {1e3 * t:7.2f} ms{extra}   GPU clock {statistics.median(clocks):.0f} MHz", flush=True)
        return t

    for n, dt in ((4096, torch.float32), (4096, torch.float16), (2048, torch.float16), (1024, torch.float16)):
        a = torch.randn(n, n, device=dev).to(dt)
        run(f"matmul {n}x{n} {str(dt)[6:]}", lambda a=a: a @ a, 2, 2 * n**3)

    B, H, T, dh = 4, 6, 256, 64
    q = torch.randn(B, H, T, dh, device=dev, requires_grad=True)
    k = torch.randn(B, H, T, dh, device=dev, requires_grad=True)
    v = torch.randn(B, H, T, dh, device=dev, requires_grad=True)
    mask = torch.ones(T, T, dtype=torch.bool, device=dev).tril()

    def by_hand():
        s = (q @ k.transpose(-2, -1)) * dh ** -.5
        return s.masked_fill(~mask, float("-inf")).softmax(-1) @ v

    def builtin():
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    with torch.no_grad():
        err = (by_hand() - builtin()).abs().max().item()
    print(f"\nattention by hand vs built in: largest difference {err:.1e}")
    flops = 3 * 4 * B * H * T * T * dh
    for name, f in (("built-in attention, fwd+bwd, fp32", builtin), ("by-hand attention, fwd+bwd, fp32", by_hand)):
        run(name, lambda f=f: f().sum().backward(), 2, flops)
    for name, f in (("built-in attention, fwd+bwd, fp16 autocast", builtin), ("by-hand attention, fwd+bwd, fp16 autocast", by_hand)):
        def g(f=f):
            with amp():
                y = f()
            y.float().sum().backward()
        run(name, g, 2, flops)

    sys.path.insert(0, ".")
    from examples.gpt import GPT
    model = GPT().to(dev)
    tok = torch.randint(256, (4, 256), device=dev)
    def step():
        with amp():
            out = model(tok)
        F.cross_entropy(out.float().flatten(0, 1), tok.flatten()).backward()
        model.zero_grad(set_to_none=True)
    print()
    run("GPT training step, 4 samples", step, 4)
