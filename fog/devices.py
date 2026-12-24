"""Find the devices in this machine and choose which ones fog may use.

torchvulkan breaks CUDA's backward pass when both are used in one process, so
it is only ever imported in child processes: here for discovery, and in the
Vulkan workers.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, replace

SOFTWARE_VULKAN = 0x10005  # Mesa's CPU renderer


@dataclass(frozen=True)
class Device:
    id: str              # torch device string, such as "cuda:0"
    name: str = ""
    memory: int = 0      # bytes, 0 if unknown
    same_as: str = ""    # id of the native device that is the same GPU
    max_batch: int = 0   # never give it more samples than this; 0 is no limit
    threads: int = 0     # CPU only: 0 keeps PyTorch's default
    slowdown: float = 1  # >1 simulates a slower device, for testing
    tag: str = ""        # tells apart simulated devices that share an id

    @property
    def kind(self) -> str:
        return self.id.split(":")[0]

    @property
    def key(self) -> str:
        return self.id + self.tag


_PROBE = """
import json, sys
out = []
if sys.argv[1] == "native":
    import torch
    for kind in ("cuda", "xpu"):
        mod = getattr(torch, kind, None)
        if mod is not None and mod.is_available():
            for i in range(mod.device_count()):
                out.append((f"{kind}:{i}", mod.get_device_name(i), mod.get_device_properties(i).total_memory, 0))
    if torch.backends.mps.is_available():
        out.append(("mps:0", "Apple GPU", torch.mps.recommended_max_memory(), 0))
else:
    import torchvulkan as tv
    for i in range(tv.device_count()):
        p = tv.get_device_properties(i)
        out.append((f"vulkan:{i}", p.name, p.total_memory, p.vendor_id))
print("FOG" + json.dumps(out))
"""


def _probe(which: str) -> list:
    try:
        r = subprocess.run([sys.executable, "-c", _PROBE, which],
                           capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return []
    for line in r.stdout.splitlines():
        if line.startswith("FOG"):
            return json.loads(line[3:])
    return []  # the backend is missing or broken: leave it out


def merge(native: list, vulkan: list) -> list[Device]:
    """All GPUs, with Vulkan's view of a natively supported GPU marked same_as."""
    devices = [Device(i, name, mem) for i, name, mem, _ in native]
    free = list(devices)
    for i, name, mem, vendor in vulkan:
        if vendor == SOFTWARE_VULKAN:
            continue
        twin = next((d for d in free if d.name == name or d.kind == "mps"), None)
        if twin:
            free.remove(twin)
        devices.append(Device(i, name, mem, same_as=twin.id if twin else ""))
    return devices


def _cpu() -> Device:
    name, memory = "CPU", 0
    try:
        with open("/proc/cpuinfo") as f:
            name = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, StopIteration, ValueError, AttributeError):
        pass
    return Device("cpu", name, memory)


def discover() -> list[Device]:
    """Every device fog could use, including second views of the same GPU."""
    return merge(_probe("native"), _probe("vulkan")) + [_cpu()]


def select(want=None, found: list[Device] | None = None) -> list[Device]:
    """The devices fog may use.

    want is a list of ids or Device objects. Without it, the FOG_DEVICES
    variable decides ("cuda:0,vulkan:1"), and without that every distinct GPU
    is allowed. The CPU also coordinates and loads data, so it only trains when
    asked for by name or when there is no GPU.
    """
    if want is None and os.environ.get("FOG_DEVICES", "").strip():
        want = os.environ["FOG_DEVICES"].split(",")
    if want is not None:
        want = [w.strip() if isinstance(w, str) else w for w in want]
        if want and all(isinstance(w, Device) for w in want):
            chosen = list(want)
            return _check(chosen)
    found = discover() if found is None else found
    if want is None:
        gpus = [d for d in found if not d.same_as and d.kind != "cpu"]
        return gpus or found
    by_id = {d.id: d for d in found}
    chosen = []
    for w in want:
        if isinstance(w, Device):
            chosen.append(w)
        elif w in by_id:
            chosen.append(by_id[w])
        else:
            raise ValueError(f"no device {w!r}; this machine has {', '.join(by_id)}")
    return _check(chosen)


def _check(chosen: list[Device]) -> list[Device]:
    keys = [d.key for d in chosen]
    if not keys:
        raise ValueError("no devices selected")
    if len(set(keys)) < len(keys):
        raise ValueError(f"a device is listed twice: {', '.join(keys)}")
    for d in chosen:
        if d.same_as in keys:
            raise ValueError(f"{d.id} and {d.same_as} are the same GPU; pick one")
    return chosen


def limit(device: Device, **kw) -> Device:
    """A copy of device with limits, e.g. limit(d, max_batch=8)."""
    return replace(device, **kw)
