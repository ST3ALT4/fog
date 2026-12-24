from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.multiprocessing as mp

from . import planner
from .devices import Device, select
from .worker import main as worker_main


STARTUP_TIMEOUT = 900  # torchvulkan can spend minutes tuning kernels at first use


class WorkerError(RuntimeError):
    pass


@dataclass
class _Step:
    number: int
    indices: list[int]
    plan: planner.Plan


@contextmanager
def _idle_threads_sleep():
    """Workers started in here let idle OpenMP threads sleep. By default they spin, and with one thread pool per
    worker they starve the threads that feed the devices. OpenMP reads this when PyTorch loads, so it must be
    inherited. A policy the user has set is kept."""
    if "OMP_WAIT_POLICY" in os.environ:
        yield
        return
    os.environ["OMP_WAIT_POLICY"] = "passive"
    try:
        yield
    finally:
        del os.environ["OMP_WAIT_POLICY"]


def _median(v):
    return sorted(v)[len(v) // 2]


class Trainer:
    """Synchronous data-parallel training over unequal devices.

    model      nn.Module, on the CPU
    optimizer  callable taking parameters, e.g. partial(torch.optim.AdamW, lr=1e-3)
    loss_fn    loss_fn(output, target), averaged over the batch
    dataset    map-style dataset of (input, target) pairs

    devices    what fog may use, e.g. ["cuda:0", "vulkan:1"]. Defaults to the
               FOG_DEVICES variable, then to every device. fog picks from
               these and leaves out any that do not help.

    prefetch   steps whose samples are loaded ahead of time
    loaders    loading threads per device; more than 1 needs a thread-safe dataset
    overlap    send gradients in buckets while backward is still running
    bucket_mb  size of those buckets
    timeout    seconds without an answer before a device counts as hung

    A helper that fails or hangs is dropped and its step is redone without it.
    Losing the main device ends training, since it holds the optimizer state.

    Everything must be picklable, and scripts need `if __name__ == "__main__":`.
    """

    def __init__(self, model, optimizer, loss_fn, dataset, batch_size,
                 devices: list[Device | str] | None = None, amp=False, seed=0,
                 plan: planner.Plan | None = None, profile_seconds=8.0, timeout=120.0, prefetch=2, loaders=1,
                 overlap=True, bucket_mb=4.0, log=print):
        self.model, self.batch, self.dataset, self.log = model, batch_size, dataset, log
        self.scale = 2.0 ** 14 if amp else 1.0
        self._amp, self._good, self.timeout = amp, 0, timeout
        self._rng = torch.Generator().manual_seed(seed)
        self._order: list[int] = []
        self._queue: deque[_Step] = deque()  # assigned steps, already loading
        self._schedule: deque[planner.Plan] = deque()  # plans for the steps after those
        self._count, self.prefetch, self._attempt, self.overlap = 0, prefetch, 0, overlap
        self._fresh = False       # do the helpers need new parameters?
        self._exported = False    # is shared memory up to date with the main device?
        self.failed: dict[str, str] = {}
        self.profiles: dict[str, planner.Profile] = {}
        self.workers, self._procs = {}, {}

        devices = select(devices)
        sizes = [p.numel() for p in model.parameters() if p.requires_grad]
        n, bucket = sum(sizes), max(1, int(bucket_mb * 2**20 / 4))
        self._tail = 1 / len(planner.buckets(sizes, bucket)) if overlap else 1.0
        params = torch.zeros(n).share_memory_()
        grads = {d.key: torch.zeros(n).share_memory_() for d in devices}
        job = dict(model=model, optimizer=optimizer, loss_fn=loss_fn, dataset=dataset, amp=amp,
                   loaders=loaders, prefetch=prefetch, bucket=bucket)
        ctx = mp.get_context("spawn")
        inboxes = {d.key: ctx.Queue() for d in devices}
        for d in devices:
            ours, theirs = ctx.Pipe()
            p = ctx.Process(target=worker_main, args=(d, theirs, job, params, grads, inboxes), daemon=True)
            with _idle_threads_sleep():
                p.start()
            theirs.close()
            self.workers[d.key], self._procs[d.key] = ours, p
        try:
            for k in list(self.workers):
                self._try(k, lambda: self._recv(k, STARTUP_TIMEOUT))
            if plan is None:
                self._profile(profile_seconds)
                plan = self._plan_together()
            elif plan.main not in self.workers:
                raise WorkerError(f"{plan.main}: {self.failed.get(plan.main, 'no such device')}")
            self.plan = plan
            self._call(plan.main, "export")
            self._exported = self._fresh = True
        except BaseException:
            self.close()
            raise

    # --- talking to workers

    def _send(self, k, *msg):
        try:
            self.workers[k].send(msg)
        except OSError as e:
            raise WorkerError(f"{k}: worker died") from e

    def _recv(self, k, timeout=None):
        timeout = timeout or self.timeout
        try:
            if not self.workers[k].poll(timeout):
                raise WorkerError(f"{k}: no answer for {timeout:.0f}s")
            status, value = self.workers[k].recv()
        except (EOFError, OSError) as e:
            raise WorkerError(f"{k}: worker died") from e
        if status == "error":
            raise WorkerError(f"{k}: {value}")
        return value

    def _call(self, k, *msg, timeout=None):
        self._send(k, *msg)
        return self._recv(k, timeout)

    def _drop(self, k, error):
        self.failed[k] = str(error)
        self.log(f"fog: dropping {str(error).splitlines()[0]}")
        self.workers.pop(k).close()
        self._procs[k].kill()  # it may be hung, so do not wait for it
        self.profiles.pop(k, None)

    def _ask_all(self, messages):
        """Send to several workers and collect every answer.

        Always reads all of them, so that no late answer is left in a pipe.
        Returns the answers and the errors, by device.
        """
        answers, errors = {}, {}
        for k, msg in messages.items():
            try:
                self._send(k, *msg)
            except WorkerError as e:
                errors[k] = e
        for k in messages:
            if k not in errors:
                try:
                    answers[k] = self._recv(k)
                except WorkerError as e:
                    errors[k] = e
        return answers, errors

    def _try(self, k, f):
        """Run f; on failure drop device k instead of giving up."""
        try:
            return f()
        except WorkerError as e:
            self._drop(k, e)
            if not self.workers:
                raise

    # --- planning

    def _profile(self, seconds):
        # One device at a time, so they do not disturb each other. Fastest first:
        # a helper must finish before the best device could do the whole batch
        # alone, which bounds the batch sizes worth measuring on the others.
        rough, n = {}, max(1, self.batch // 16)
        for k in list(self.workers):
            t = self._try(k, lambda: self._call(k, "quick", n, timeout=STARTUP_TIMEOUT))
            if t is not None:
                rough[k] = t
        deadline = 0.0
        for k in sorted(rough, key=rough.get):
            r = self._try(k, lambda: self._call(k, "profile", self.batch, seconds, deadline, timeout=STARTUP_TIMEOUT))
            if r:
                p = self.profiles[k] = planner.Profile(**r)
                n = min(self.batch, p.max_batch)
                if n == self.batch:
                    deadline = min(deadline or p.time(n), p.time(n))
                self.log(f"fog: {k:12} {n / p.time(n):9.1f} samples/s at batch {n} (±{p.noise:.1%}), "
                         f"gradient copy {1e3 * (p.push + p.pull):.1f} ms")

    def _plan_together(self, seconds=2.0):
        """Plan, then correct for devices slowing each other down.

        Devices share power, heat and memory bandwidth, so the chosen ones are
        measured again side by side and the plan is redone with those numbers.
        """
        for _ in range(3 + len(self.workers)):
            plan = planner.plan(self.profiles, self.batch, tail=self._tail)
            if len(plan.split) == 1:
                break
            start = time.time() + .5
            took, errors = self._ask_all({k: ("loop", n, start, seconds) for k, n in plan.split.items()})
            if errors:
                for k, e in errors.items():
                    self._drop(k, e)
                if not self.workers:
                    raise next(iter(errors.values()))
                continue
            changes = []
            for k, n in plan.split.items():
                p = self.profiles[k]
                scale = took[k] / p.alone(n)
                changes.append(abs(scale / p.scale - 1))
                p.scale = scale
            self.log("fog: together " + ", ".join(
                f"{k} {self.profiles[k].scale:.2f}x step time" for k in plan.split))
            if max(changes) < .05:
                break
        return planner.plan(self.profiles, self.batch, tail=self._tail)

    # --- training

    def _next_batch(self):
        while len(self._order) < self.batch:
            self._order += torch.randperm(len(self.dataset), generator=self._rng).tolist()
        out, self._order = self._order[:self.batch], self._order[self.batch:]
        return out

    def _assign(self, step):
        """Tell each device which samples to load for a step."""
        at = 0
        for k, n in step.plan.split.items():
            try:
                self._send(k, "load", step.number, step.indices[at:at + n])
            except WorkerError:
                pass  # noticed and handled when the step runs
            at += n

    def _step(self):
        """Run one step. Returns its plan, loss and time per device."""
        # Workers cannot read messages during a step, so coming steps are
        # assigned before this one starts. A new plan applies after those.
        while len(self._queue) <= self.prefetch:
            plan = self._schedule.popleft() if self._schedule else self.plan
            self._queue.append(_Step(self._count, self._next_batch(), plan))
            self._count += 1
            self._assign(self._queue[-1])
        step = self._queue[0]
        while True:
            plan, main = step.plan, step.plan.main
            helpers = [k for k in plan.split if k != main]
            if helpers and not self._exported:
                self._call(main, "export")
                self._exported = self._fresh = True
            self._attempt += 1
            answers, errors = self._ask_all({
                k: ("step", step.number, self.batch, self.scale, k != main, self._fresh,
                    self._attempt, main, helpers if k == main else (), self.overlap)
                for k in (*helpers, main)})
            if not errors:
                ok, missing = self._call(main, "apply", helpers, self.scale, bool(helpers), self.timeout / 2)
                if not missing:
                    break
                errors = {k: WorkerError(f"{k}: its gradients never arrived") for k in missing}
            if main in errors:
                raise errors[main]
            # The main device has not updated yet, so the step can be redone.
            self._call(main, "clear")
            for k, e in errors.items():
                self._drop(k, e)
            self._replan()
            self._schedule.clear()
            for s in self._queue:
                s.plan = self.plan
                self._assign(s)
        self._queue.popleft()
        loss = sum(l * plan.split[k] / self.batch for k, (l, _) in answers.items())
        self._exported = self._fresh = bool(helpers)
        if self._amp:
            self._good = self._good + 1 if ok else 0
            if not ok:
                self.scale /= 2
            elif self._good == 1000:
                self.scale, self._good = self.scale * 2, 0
        return plan, loss, {k: dt for k, (_, dt) in answers.items()}

    def _replan(self):
        """Share the batch among the devices that are left."""
        main = self.plan.main
        if self.profiles:
            try:
                self.plan = planner.plan(self.profiles, self.batch, main=main, tail=self._tail)
            except ValueError as e:
                raise WorkerError(str(e)) from e
        else:  # a plan given by the user: keep its proportions
            left = {k: n for k, n in self.plan.split.items() if k in self.workers}
            split = {k: n * self.batch // sum(left.values()) for k, n in left.items()}
            split[main] += self.batch - sum(split.values())
            self.plan = planner.Plan(main, split, 0.0)
        self.log(f"fog: continuing with {self.plan.split}")

    def _trial(self, losses, steps):
        """Race the split plan against the main device alone, on real training steps.

        Predictions come from short measurements. This is the check under
        training conditions. Rounds alternate because clocks drift.
        """
        split = self.plan
        alone = planner.split_batch(self.profiles, split.main, (), self.batch, self._tail)
        if alone is None:
            return  # the batch only fits when split
        settle, block = 1, 4
        waiting = len(self._queue)  # assigned by an earlier fit()
        rounds = min(3, (steps - len(losses) - waiting) // (2 * (settle + block)))
        if rounds < 1:
            return
        order = [p for r in range(rounds) for p in ((alone, split) if r % 2 == 0 else (split, alone))]
        self._schedule.extend(p for p in order for _ in range(settle + block))
        for _ in range(waiting):
            losses.append(self._step()[1])
        took = {id(alone): [], id(split): []}
        for p in order:
            for i in range(settle + block):
                if i == settle:
                    t = time.perf_counter()
                losses.append(self._step()[1])
                if self.plan is not split:
                    return  # a device was dropped
            took[id(p)].append(time.perf_counter() - t)
        gain = _median(took[id(alone)]) / _median(took[id(split)])
        self.log(f"fog: measured split vs {split.main} alone: {gain:.2f}x")
        if gain < 1.02:
            self.plan = alone

    def _rebalance(self, times):
        """Shift samples towards devices that finish early."""
        for k, ts in times.items():
            p, n = self.profiles[k], self.plan.split[k]
            copies = 0 if k == self.plan.main else p.pull + self._tail * p.push
            p.scale = max(1e-9, _median(ts) - copies) / p.alone(n)
        helpers = tuple(k for k in self.plan.split if k != self.plan.main)
        self.plan = planner.split_batch(self.profiles, self.plan.main, helpers, self.batch, self._tail) or self.plan

    def fit(self, steps, rebalance_every=20):
        """Train for some steps and return the loss of each."""
        losses: list[float] = []
        self.log(f"fog: plan {self.plan.split}, main {self.plan.main}")
        auto = bool(self.profiles)
        if auto and len(self.plan.split) > 1:
            self._trial(losses, steps)
        times, current = defaultdict(list), self.plan
        while len(losses) < steps:
            plan, loss, took = self._step()
            losses.append(loss)
            if self.plan is not current:  # a device was dropped
                times.clear()
                current = self.plan
            if not auto or len(self.plan.split) == 1 or plan is not self.plan:
                continue
            for k, dt in took.items():
                times[k].append(dt)
            if len(times[plan.main]) == rebalance_every:
                self._rebalance(times)
                times.clear()
                current = self.plan
        return losses

    def state_dict(self):
        """The trained weights, from the main device."""
        return {k: torch.as_tensor(v) for k, v in self._call(self.plan.main, "state").items()}

    def close(self):
        for c in self.workers.values():
            try:
                c.send(None)
            except OSError:
                pass
        for p in self._procs.values():
            p.join(5)
            if p.is_alive():
                p.terminate()
        self.workers = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
