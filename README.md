# fog

Train one PyTorch model using every useful device in your machine at once: an
NVIDIA GPU, the integrated GPU next to it, the CPU.

Most machines have more than one device that can do the math, but training
normally uses only the fastest. fog measures each device, gives each one a share
of every batch that matches its speed, and combines the gradients into a single
update. If an extra device would not make training faster, fog leaves it out.
It also finds the fastest way to run your model on each device.

fog only handles the hardware. The model, optimizer, loss and dataset are plain
PyTorch, and you bring your own.

## Setup

Needs Python 3.14 and [uv](https://docs.astral.sh/uv/). Vulkan devices go through fogtorch, which is built from
a checkout next to this folder (`../fogtorch`). Building it takes a C++20 compiler, the Vulkan SDK and
[Slang](https://github.com/shader-slang/slang/releases) 2026.10.2 or newer (`slangc` on `PATH`, or `SLANG_DIR` set to
its `bin` folder), and about ten minutes the first time. From the project folder:

```sh
uv venv && uv pip install scikit-build-core setuptools-scm   # fogtorch's build tools, needed before the first sync
uv sync
uv run python -m fog      # list the devices fog can see
```

fogtorch builds inside fog's environment, against the same PyTorch, so no second copy of PyTorch is downloaded.
After changing fogtorch's C++ or shaders, run `uv sync --reinstall-package fogtorch` to rebuild it.

On a laptop with two GPUs this prints:

```
cuda:0     NVIDIA GeForce RTX 3050 6GB Laptop GPU       5.7 GB   allowed
vulkan:0   NVIDIA GeForce RTX 3050 6GB Laptop GPU       6.0 GB   same GPU as cuda:0
vulkan:1   Intel(R) Arc(tm) Graphics (MTL)             11.2 GB   allowed
cpu        Intel(R) Core(TM) Ultra 7 155H              15.0 GB   opt-in
```

fog is not an installable package yet, so run scripts from the project folder
with `PYTHONPATH=.`:

```sh
PYTHONPATH=. uv run python examples/gpt.py --batch 64 --steps 100
```

## Usage

```python
from functools import partial

import torch
from torch import nn

import fog

if __name__ == "__main__":  # required: fog starts one process per device
    x = torch.randn(4096, 32)
    data = torch.utils.data.TensorDataset(x, x.sum(1, keepdim=True))
    model = nn.Sequential(nn.Linear(32, 256), nn.ReLU(), nn.Linear(256, 1))

    with fog.Trainer(model, partial(torch.optim.AdamW, lr=1e-3), nn.functional.mse_loss,
                     data, batch_size=256) as t:
        losses = t.fit(steps=200)
        weights = t.state_dict()
```

- The dataset is map-style and returns `(input, target)` pairs.
- The loss must be an average over the batch.
- Everything passed in must be picklable, so no lambdas.
- `amp=True` turns on float16 mixed precision, except on the CPU.
- `tune_precision=True` lets fog also try bfloat16 and TF32, which change results slightly.
- `tune=False` starts faster, but trains slower.

The other options are described in the `Trainer` docstring in `fog/trainer.py`.

### Long runs

fog does not save anything by itself. `checkpoint()` returns the whole state of a
run (weights, optimizer, loss scale, position in the data), and `restore()`
continues from it, also on other devices:

```python
    with fog.Trainer(...) as t:
        if os.path.exists("run.pt"):
            t.restore(torch.load("run.pt"))
        while training:
            t.fit(steps=1000)
            torch.save(t.checkpoint(), "run.pt")
```

Ctrl+C takes effect after the current step, so you can catch `KeyboardInterrupt`
and save before leaving the `with` block. Random numbers drawn inside the model,
as in dropout, are not part of the checkpoint.

## Choosing devices

By default fog may use every distinct GPU. The CPU already coordinates and loads
data, so it only trains if you ask for it or if there is no GPU.

```sh
FOG_DEVICES=cuda:0,vulkan:1,cpu PYTHONPATH=. uv run python examples/gpt.py
```

Or in code, with `devices=["cuda:0", "cpu"]`. These are the devices fog *may*
use; it still leaves out any that do not help.

| Device | Backend |
| --- | --- |
| NVIDIA GPUs | `cuda` |
| Intel GPUs | `xpu`, or `vulkan` |
| Apple GPUs | `mps` |
| Other GPUs with a Vulkan driver | `vulkan`, through fogtorch (a fork of torchvulkan) |
| CPU | `cpu` |

fog has been run on the laptop above, with `cuda`, `vulkan` and `cpu`. The `xpu`
and `mps` paths have not been tried on real hardware.

## How it works

1. **Tune.** On each device, fog races PyTorch's own options against each other on
   your model: `torch.compile`, the channels-last memory layout and fused
   optimizers. It keeps what is faster there. An option that fails is skipped.
2. **Measure.** Each device runs real training steps at several batch sizes, to
   find its speed, memory limit and gradient copying cost.
3. **Plan.** fog picks the devices and the split with the shortest predicted
   step, then measures the chosen devices again running side by side, since they
   share power, heat and memory bandwidth.
4. **Check.** The first training steps race the split against the main device
   alone. If the split does not win, fog drops back to one device.
5. **Train.** Every device computes gradients for its share. Helpers send theirs
   to the main device through shared memory, on CUDA and CPU while backward is
   still running. The main device applies one update.
6. **Adapt.** The split is adjusted as device speeds change. A helper that
   crashes, hangs or becomes too slow is dropped, and training goes on without it.
   Devices that are left out but still work are measured again now and then,
   next to the training, and used again if they would help.

## When it helps

The gain is limited by how fast the extra devices are next to the main one: a
helper at a tenth of the main device's speed can add at most about 10%, before
the cost of copying gradients. Expect the most from devices of similar speed,
larger batches, or a batch that does not fit on one device.

fog can also decide that one device is best. On the laptop above, the example
GPT at batch 64 measured about 514 samples/s on the RTX 3050 and 57 on the Intel
GPU, and fog trained on the RTX 3050 alone.

Tuning helps with a single device, too. On the RTX 3050, with `bench/tuning.py`:

| Model, batch 64 | Untuned | Tuned | |
| --- | --- | --- | --- |
| Example GPT | 418 samples/s | 496 samples/s | 1.19x |
| ResNet-18, 128x128 images | 1269 samples/s | 1717 samples/s | 1.35x |

It adds about 25 to 40 seconds to the start of a run with these models.

## Limits

- One machine only.
- The whole model must fit on every device used. fog splits the batch, not the
  model.
- Layers that depend on the rest of the batch, such as BatchNorm, see only their
  own device's share.
- A device that crashed or hung is not used again until the next run.
- If the main device fails, training stops, because it holds the optimizer state.
  Continue from your last checkpoint.

## Development

```sh
uv run pytest             # a few minutes
```

`bench/` holds the measurements behind the design. Each script starts with how
to run it.
