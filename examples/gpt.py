"""Train a small byte-level GPT on the Python standard library's source.

    PYTHONPATH=. uv run python examples/gpt.py --batch 32 --steps 60
"""
import argparse
import pathlib
import sysconfig
import time
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

import fog


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class GPT(nn.Module):
    def __init__(self, d=384, layers=6, heads=6, ctx=256):
        super().__init__()
        self.tok, self.pos = nn.Embedding(256, d), nn.Parameter(torch.randn(ctx, d) * .02)
        self.blocks = nn.Sequential(*[Block(d, heads) for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 256)

    def forward(self, x):
        return self.head(self.norm(self.blocks(self.tok(x) + self.pos)))


class Bytes(torch.utils.data.Dataset):
    def __init__(self, ctx=256):
        files = sorted(pathlib.Path(sysconfig.get_path("stdlib")).glob("*.py"))
        self.data = torch.frombuffer(bytearray(b"".join(f.read_bytes() for f in files)), dtype=torch.uint8)
        self.ctx = ctx

    def __len__(self):
        return (len(self.data) - 1) // self.ctx

    def __getitem__(self, i):
        w = self.data[i * self.ctx:(i + 1) * self.ctx + 1].long()
        return w[:-1], w[1:]


def loss_fn(out, y):
    return F.cross_entropy(out.flatten(0, 1), y.flatten())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=60)
    a = p.parse_args()
    torch.manual_seed(0)
    with fog.Trainer(GPT(), partial(torch.optim.AdamW, lr=3e-4), loss_fn, Bytes(), a.batch, amp=True) as t:
        s = time.perf_counter()
        losses = t.fit(a.steps)
        print(f"loss {losses[0]:.2f} -> {losses[-1]:.2f}, "
              f"{a.steps * a.batch / (time.perf_counter() - s):.0f} samples/s, final split {t.plan.split}")
