"""Effect of loading ahead, on a dataset that needs real CPU work per image.

    PYTHONPATH=. uv run python bench/loading.py [device]
"""
import sys
import time
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

import fog


class Images(torch.utils.data.Dataset):
    """Resize, flip and normalize 512x512 images, like a typical photo pipeline."""
    def __init__(self):
        self.raw = torch.randint(256, (64, 3, 512, 512), dtype=torch.uint8)
    def __len__(self):
        return 4096
    def __getitem__(self, i):
        x = self.raw[i % 64].float()
        x = F.interpolate(x[None], size=(128, 128), mode="bilinear", antialias=True)[0]
        return (x.flip(-1) if i % 2 else x).sub(127).div(64), i % 10


def cnn():
    conv = lambda i, o, s: nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
    return nn.Sequential(conv(3, 64, 2), conv(64, 128, 1), conv(128, 128, 2), conv(128, 256, 1), conv(256, 256, 2),
                         conv(256, 512, 1), conv(512, 512, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 10))


if __name__ == "__main__":
    dev, B = (sys.argv[1:] or ["cuda:0"])[0], 64
    for prefetch, loaders in ((0, 1), (2, 1), (2, 4)):
        with fog.Trainer(cnn(), partial(torch.optim.SGD, lr=.01), F.cross_entropy, Images(), B, amp=True, devices=[dev],
                         plan=fog.Plan(dev, {dev: B}, 0), prefetch=prefetch, loaders=loaders, log=lambda *_: None) as t:
            t.fit(10)
            s = time.perf_counter(); t.fit(40)
            print(f"prefetch {prefetch}, loaders {loaders}: {40 * B / (time.perf_counter() - s):.0f} samples/s", flush=True)
