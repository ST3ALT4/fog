"""Real worker processes. Throttled CPU workers stand in for unequal devices."""
import os
import signal
import threading
import time
from functools import partial

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from fog import Device, Plan, Trainer, select
from fog.trainer import WorkerError

SGD = partial(torch.optim.SGD, lr=.05, momentum=.9)


def net(width=32):
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(16, width), nn.GELU(), nn.Linear(width, 4))


def data(n=512):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 16, generator=g)
    return TensorDataset(x, x[:, :4].argmax(1))


def reference(steps, batch):
    """The same training in plain PyTorch."""
    m, ds, order, g = net(), data(), [], torch.Generator().manual_seed(0)
    opt = SGD(m.parameters())
    for _ in range(steps):
        while len(order) < batch:
            order += torch.randperm(len(ds), generator=g).tolist()
        x, y = ds[order[:batch]]
        order = order[batch:]
        opt.zero_grad(); nn.functional.cross_entropy(m(x), y).backward(); opt.step()
    return m.state_dict()


def cpus(*slow):
    return [Device("cpu", threads=1, slowdown=s, tag=f"#{i}") for i, s in enumerate(slow)]


def assert_same(got, want, tol):
    for k in want:
        assert torch.allclose(got[k], want[k], atol=tol), (k, (got[k] - want[k]).abs().max())


class Unused(nn.Module):
    """Has a parameter that gets no gradient, so backward never reports it."""
    def __init__(s):
        super().__init__(); s.net, s.spare = net(), nn.Linear(16, 16)
    def forward(s, x):
        return s.net(x)


@pytest.mark.parametrize("overlap,bucket_mb", [(False, 4), (True, 4), (True, .0004)],
                         ids=["at the end", "one bucket", "many buckets"])
def test_uneven_split_matches_plain_pytorch(overlap, bucket_mb):
    model = Unused()
    with Trainer(model, SGD, nn.functional.cross_entropy, data(), 48, devices=cpus(1, 1, 1),
                 plan=Plan("cpu#0", {"cpu#0": 31, "cpu#1": 12, "cpu#2": 5}, 0),
                 overlap=overlap, bucket_mb=bucket_mb) as t:
        t.fit(30)
        got = {k.removeprefix("net."): v for k, v in t.state_dict().items() if k.startswith("net.")}
        assert_same(got, reference(30, 48), 1e-5)
        assert torch.equal(t.state_dict()["spare.weight"], model.spare.weight.detach())


def test_mixed_precision_scaling_is_undone_exactly():
    # On the CPU autocast is off, so only the loss scaling is exercised. It is
    # a power of two, so undoing it must give plain PyTorch's numbers.
    with Trainer(net(), SGD, nn.functional.cross_entropy, data(), 48, devices=cpus(1, 1), amp=True,
                 plan=Plan("cpu#0", {"cpu#0": 30, "cpu#1": 18}, 0)) as t:
        t.fit(30)
        assert_same(t.state_dict(), reference(30, 48), 1e-5)


def test_real_accelerators_match_plain_pytorch():
    devs = [d for d in select() if d.kind != "cpu"]
    if len(devs) < 2:
        pytest.skip("needs two accelerators")
    a, b = devs[:2]
    for main, helper in ((a, b), (b, a)):
        with Trainer(net(), SGD, nn.functional.cross_entropy, data(), 48, devices=[a, b], bucket_mb=.0004,
                     plan=Plan(main.key, {main.key: 36, helper.key: 12}, 0)) as t:
            t.fit(30)
            assert_same(t.state_dict(), reference(30, 48), 1e-4)


def loss_if_waiting(policy, out, y):
    assert os.environ.get("OMP_WAIT_POLICY") == policy
    return nn.functional.cross_entropy(out, y)


@pytest.mark.parametrize("ours,workers", [(None, "passive"), ("active", "active")], ids=["default", "set by the user"])
def test_idle_worker_threads_sleep(monkeypatch, ours, workers):
    monkeypatch.delenv("OMP_WAIT_POLICY", raising=False)
    if ours:
        monkeypatch.setenv("OMP_WAIT_POLICY", ours)
    with Trainer(net(), SGD, partial(loss_if_waiting, workers), data(), 16, devices=cpus(1),
                 plan=Plan("cpu#0", {"cpu#0": 16}, 0)) as t:
        assert os.environ.get("OMP_WAIT_POLICY") == ours
        t.fit(2)


def test_broken_device_is_dropped():
    with Trainer(net(), SGD, nn.functional.cross_entropy, data(), 16,
                 devices=cpus(1) + [Device("cuda:99", max_batch=4)], log=lambda *_: None) as t:
        assert "cuda:99" in t.failed
        t.fit(3)


def test_changing_the_split_midway_does_not_change_the_result():
    # Steps already assigned keep their old split; none may be lost or repeated.
    with Trainer(net(), SGD, nn.functional.cross_entropy, data(), 48, devices=cpus(1, 1, 1),
                 plan=Plan("cpu#0", {"cpu#0": 40, "cpu#1": 8}, 0)) as t:
        for split in ({"cpu#0": 10, "cpu#2": 38}, {"cpu#0": 48}, {"cpu#0": 16, "cpu#1": 16, "cpu#2": 16}):
            t.fit(7)
            t.plan = Plan("cpu#0", split, 0)
        t.fit(9)
        assert_same(t.state_dict(), reference(30, 48), 1e-5)


class SlowData(TensorDataset):
    def __getitem__(self, i):
        time.sleep(.002)
        return super().__getitem__(i)


def test_loading_overlaps_with_computing():
    took = {}
    for prefetch in (0, 2):
        with Trainer(Slow(), SGD, nn.functional.cross_entropy, SlowData(*data().tensors), 16, devices=cpus(1),
                     plan=Plan("cpu#0", {"cpu#0": 16}, 0), prefetch=prefetch) as t:
            t.fit(5)
            s = time.perf_counter(); t.fit(25); took[prefetch] = time.perf_counter() - s
    print(f"\nprefetch speedup {took[0] / took[2]:.2f}x of ideal 2x")
    assert took[0] / took[2] > 1.6


@pytest.mark.parametrize("sig", [signal.SIGKILL, signal.SIGSTOP], ids=["dies", "hangs"])
def test_losing_a_helper_does_not_change_the_result(sig):
    with Trainer(net(), SGD, nn.functional.cross_entropy, data(), 48, devices=cpus(1, 1, 1), timeout=3, bucket_mb=.0004,
                 plan=Plan("cpu#0", {"cpu#0": 24, "cpu#1": 12, "cpu#2": 12}, 0)) as t:
        t.fit(10)
        os.kill(t._procs["cpu#1"].pid, sig)
        assert len(t.fit(20)) == 20
        assert set(t.plan.split) == {"cpu#0", "cpu#2"} and sum(t.plan.split.values()) == 48
        assert "cpu#1" in t.failed
        assert_same(t.state_dict(), reference(30, 48), 1e-5)


def test_helper_lost_mid_step_with_automatic_planning():
    with Trainer(Slow(), SGD, nn.functional.cross_entropy, data(), 48, devices=cpus(1, 1.3), profile_seconds=1) as t:
        helper = next(k for k in t.plan.split if k != t.plan.main)
        threading.Timer(1.0, t._procs[helper].kill).start()
        assert len(t.fit(40)) == 40
        assert t.plan.split == {t.plan.main: 48}


def test_losing_the_main_device_is_an_error():
    with Trainer(net(), SGD, nn.functional.cross_entropy, data(), 16, devices=cpus(1, 1),
                 plan=Plan("cpu#0", {"cpu#0": 8, "cpu#1": 8}, 0)) as t:
        t.fit(2)
        t._procs["cpu#0"].kill()
        with pytest.raises(WorkerError, match="cpu#0"):
            t.fit(2)


class Slow(nn.Module):
    """Costs a fixed time per sample, so expected speedups are known."""
    def __init__(s):
        super().__init__(); s.l = nn.Linear(16, 4)
    def forward(s, x):
        time.sleep(.002 * len(x)); return s.l(x)


@pytest.mark.parametrize("slow,ideal", [((1, 1), 2.0), ((1, 2), 1.5), ((1, 1.67, 3), 1.93)])
def test_speedup_on_simulated_machines(slow, ideal):
    def rate(devices):
        with Trainer(Slow(), SGD, nn.functional.cross_entropy, data(), 48, devices=devices, profile_seconds=2) as t:
            t.fit(32)  # includes the trial
            t._trial = lambda *_: None
            t.fit(3)  # use up steps assigned under an older plan
            t0 = time.perf_counter()
            t.fit(15)
            return 15 / (time.perf_counter() - t0), t.plan.split
    (one, _), (many, split) = rate(cpus(1)), rate(cpus(*slow))
    print(f"\nslowdowns {slow}: split {split}, {many / one:.2f}x of ideal {ideal}x")
    assert many / one > .85 * ideal
