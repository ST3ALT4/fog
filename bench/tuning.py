"""Training speed with and without tuning, in turns, on one device.

    PYTHONPATH=. uv run python bench/tuning.py [gpt|cnn] [device] [--precision]
"""
import statistics
import sys
import time
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

import fog
from examples.gpt import GPT, Bytes, loss_fn


class Images(torch.utils.data.Dataset):
    def __init__(self):
        self.x = torch.randn(256, 3, 128, 128)
    def __len__(self):
        return 8192
    def __getitem__(self, i):
        return self.x[i % 256], i % 100


class Block(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o)
        self.c2, self.b2 = nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o)
        self.d = (nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
                  if stride > 1 or i != o else nn.Identity())
    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.d(x))


def resnet18():
    shapes = [(64, 64, 1), (64, 64, 1), (64, 128, 2), (128, 128, 1), (128, 256, 2), (256, 256, 1), (256, 512, 2), (512, 512, 1)]
    return nn.Sequential(nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(3, 2, 1),
                         *[Block(*s) for s in shapes], nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 100))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name, dev = (args + ["gpt", "cuda:0"][len(args):])[:2]
    batch, steps, rounds = 64, 20, 5
    torch.manual_seed(0)
    model, data, loss = (GPT(), Bytes(), loss_fn) if name == "gpt" else (resnet18(), Images(), F.cross_entropy)
    runs, rates = {}, {False: [], True: []}
    try:
        for tune in rates:
            s = time.perf_counter()
            runs[tune] = fog.Trainer(model, partial(torch.optim.AdamW, lr=3e-4), loss, data, batch, amp=True,
                                     devices=[dev], profile_seconds=4, tune=tune,
                                     tune_precision="--precision" in sys.argv)
            print(f"tune={tune}: ready in {time.perf_counter() - s:.0f}s", flush=True)
            runs[tune].log = lambda *_: None
        for r in range(rounds):
            for tune in (False, True) if r % 2 else (True, False):
                runs[tune].fit(5)
                s = time.perf_counter()
                last = runs[tune].fit(steps)[-1]
                rates[tune].append(batch * steps / (time.perf_counter() - s))
                if r == rounds - 1:
                    print(f"tune={tune}: loss {last:.3f}")
    finally:
        for t in runs.values():
            t.close()
    for tune, v in rates.items():
        print(f"{name} {dev} tune={tune!s:5} {statistics.median(v):7.1f} samples/s [{min(v):.1f}-{max(v):.1f}]")
    print(f"speedup {statistics.median(rates[True]) / statistics.median(rates[False]):.2f}x")
