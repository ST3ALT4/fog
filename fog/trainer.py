from __future__ import annotations

import io
import os
import signal
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.multiprocessing as mp

from . import planner
from .devices import Device, select
from .worker import main as worker_main


STARTUP_TIMEOUT = 900  # fogtorch can spend minutes tuning kernels at first use
PROBE_SECONDS = 2.0    # how long a device that is left out is measured, now and then


class WorkerError(RuntimeError):
    pass


@dataclass
class _Step:
    number: int
    indices: list[int]
    plan: planner.Plan
    position: tuple  # where its samples start in the data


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


@contextmanager
def _interrupt_between_steps():
    """Hold back Ctrl+C until the current step is finished, so that the state can still be saved.

    Yields a function that raises KeyboardInterrupt if one is waiting. A second Ctrl+C does not wait."""
    if threading.current_thread() is not threading.main_thread():
        yield lambda: None
        return
    pending = False

    def on_interrupt(*_):
        nonlocal pending
        if pending:
            raise KeyboardInterrupt
        pending = True

    def check():
        if pending:
            raise KeyboardInterrupt

    before = signal.signal(signal.SIGINT, on_interrupt)
    try:
        yield check
    finally:
        signal.signal(signal.SIGINT, before)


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
    tune       time a few ways of running the model on each device, such as
               torch.compile, and keep the fastest. Makes starting slower
    tune_precision  let tuning also try lower precision: bfloat16 instead of
               float16 with amp, and TF32. This changes results slightly
    recheck    seconds before devices that are left out are measured again,
               next to the training. Doubles each time they still do not help
    timeout    seconds without an answer before a device counts as hung

    A helper that fails or hangs is dropped and its step is redone without it.
    Losing the main device ends training, since it holds the optimizer state.

    For runs that must survive a restart, save checkpoint() between calls to
    fit() and hand it to restore() on a new Trainer.

    With plan, that plan is used as it is: nothing is measured, tuned or adapted.

    Everything must be picklable, and scripts need `if __name__ == "__main__":`.
    """

    def __init__(self, model, optimizer, loss_fn, dataset, batch_size,
                 devices: list[Device | str] | None = None, amp=False, seed=0,
                 plan: planner.Plan | None = None, profile_seconds=8.0, timeout=120.0, prefetch=2, loaders=1,
                 overlap=True, bucket_mb=4.0, recheck=300.0, tune=True, tune_precision=False, log=print):
        self.model, self.batch, self.dataset, self.log = model, batch_size, dataset, log
        self.scale = 2.0 ** 14 if amp else 1.0
        self._amp, self._good, self.timeout = amp, 0, timeout
        self._rng = torch.Generator().manual_seed(seed)
        self._queue: deque[_Step] = deque()  # assigned steps, already loading
        self._schedule: deque[planner.Plan] = deque()  # plans for the steps after those
        self._count, self.prefetch, self._attempt, self.overlap = 0, prefetch, 0, overlap
        self._tune, self._tried = tune, False
        self._times = defaultdict(list)  # step times per device, for rebalancing
        self._race = None    # a running comparison of a split with the main device alone
        self._probing = {}   # devices left out that are being measured: samples, when it started
        self._recheck = self._recheck_every = recheck
        self._recheck_at = time.time() + recheck
        self._shuffle()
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
                   loaders=loaders, prefetch=prefetch, bucket=bucket, overlap=overlap, precision=tune_precision)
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
            r = self._try(k, lambda: self._call(k, "quick", n, timeout=STARTUP_TIMEOUT))
            if r is not None:
                rough[k] = r[1] / r[0]  # seconds per sample
        deadline = 0.0
        for k in sorted(rough, key=rough.get):
            if self._tune:
                # at about the batch size it would get next to the fastest device
                best = min(rough.values())
                share = self.batch if rough[k] == best else max(1, round(self.batch * best / (best + rough[k])))
                r = self._try(k, lambda: self._call(k, "tune", share, seconds / 4, timeout=STARTUP_TIMEOUT))
                if r is None:
                    continue
                if r[0]:
                    self.log(f"fog: {k:12} tuned with {', '.join(r[0])}: {r[1]:.2f}x faster gradients")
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
                shared = took[k] / (p.scale * p.alone(n))
                changes.append(abs(shared / p.shared - 1))
                p.shared = shared
            self.log("fog: together " + ", ".join(
                f"{k} {self.profiles[k].shared:.2f}x step time" for k in plan.split))
            if max(changes) < .05:
                break
        return planner.plan(self.profiles, self.batch, tail=self._tail)

    # --- training

    def _shuffle(self):
        """Start an epoch. Its order can be made again from the generator's state."""
        self._epoch, self._at = self._rng.get_state(), 0
        self._order = torch.randperm(len(self.dataset), generator=self._rng)

    def _next_batch(self):
        out = []
        while len(out) < self.batch:
            if self._at == len(self._order):
                self._shuffle()
            part = self._order[self._at:self._at + self.batch - len(out)].tolist()
            out += part
            self._at += len(part)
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
            position = self._epoch, self._at
            self._queue.append(_Step(self._count, self._next_batch(), plan, position))
            self._count += 1
            self._assign(self._queue[-1])
        step = self._queue[0]
        while True:
            plan, main = step.plan, step.plan.main
            helpers = [k for k in plan.split if k != main]
            if not helpers:
                loss, ok = self._call(main, "solo", step.number, self.batch, self.scale)
                break
            if not self._exported:
                self._call(main, "export")
                self._exported = self._fresh = True
            self._attempt += 1
            answers, errors = self._ask_all({
                k: ("step", step.number, self.batch, self.scale, k != main, self._fresh,
                    self._attempt, main, helpers if k == main else (), self.overlap)
                for k in (*helpers, main)})
            if not errors and not all(complete for _, _, complete in answers.values()):
                self.log("fog: this model adds to a gradient more than once, so gradients are now sent after backward")
                self.overlap, self._tail = False, 1.0
                self._call(main, "clear")
                for s in self._queue:
                    self._assign(s)
                continue
            if not errors:
                ok, missing = self._call(main, "apply", helpers, self.scale, True, self.timeout / 2)
                if not missing:
                    loss = sum(l * plan.split[k] / self.batch for k, (l, _, _) in answers.items())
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
        self._exported = self._fresh = bool(helpers)
        if self._amp:
            self._good = self._good + 1 if ok else 0
            if not ok:
                self.scale /= 2
            elif self._good == 1000:
                self.scale, self._good = self.scale * 2, 0
        return plan, loss, {k: dt for k, (_, dt, _) in answers.items()} if helpers else {}

    def _replan(self):
        """Share the batch among the devices that are left."""
        self._finish_probing()  # they may be part of the new plan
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

    def _start_race(self, steps=None):
        """Race the split plan against the main device alone, on real training steps.

        Predictions come from short measurements. This is the check under
        training conditions. Turns alternate because clocks drift, and the
        first step after each change is not counted.
        """
        split = self.plan
        alone = planner.split_batch(self.profiles, split.main, (), self.batch, self._tail)
        if alone is None:
            return  # the batch only fits when split
        settle, block, rounds = 1, 4, 3
        order = [p for r in range(rounds) for p in ((alone, split) if r % 2 == 0 else (split, alone))]
        self._schedule.clear()
        self._schedule.extend(p for p in order for _ in range(settle + block))
        # Steps already assigned run first, under the split.
        self._race = dict(split=split, alone=alone, took={id(alone): [], id(split): []}, last=None,
                          left=len(self._queue) + len(self._schedule))

    def _race_step(self, plan, took):
        """Count one finished step towards the race, and decide at its end."""
        race = self._race
        if self.plan is not race["split"]:  # a device was dropped
            self._race = None
            return
        if plan is race["last"] and id(plan) in race["took"]:
            race["took"][id(plan)].append(took)
        race["last"] = plan
        race["left"] -= 1
        if race["left"] > 0:
            return
        self._race = None
        gain = _median(race["took"][id(race["alone"])]) / _median(race["took"][id(race["split"])])
        self.log(f"fog: measured split vs {self.plan.main} alone: {gain:.2f}x")
        if gain < 1.02:
            self.plan = race["alone"]
            self._recheck *= 2
        else:
            self._recheck = self._recheck_every
        self._recheck_at = time.time() + self._recheck

    def _rebalance(self, times):
        """Shift samples towards devices that finish early."""
        for k, ts in times.items():
            p, n = self.profiles[k], self.plan.split[k]
            copies = 0 if k == self.plan.main else planner.copy_time(p, self._tail)
            p.shared = max(1e-9, _median(ts) - copies) / (p.scale * p.alone(n))
        main, helpers = self.plan.main, tuple(k for k in self.plan.split if k != self.plan.main)
        better = planner.split_batch(self.profiles, main, helpers, self.batch, self._tail)
        if better is None:  # one of them is now too slow for even its smallest batch
            try:
                better = planner.plan({k: self.profiles[k] for k in self.plan.split}, self.batch, min_gain=0,
                                      main=main, tail=self._tail)
            except ValueError:
                return  # the batch does not fit without it
            self.log(f"fog: a device became too slow to help, continuing with {better.split}")
        self.plan = better

    def _probe(self):
        """Now and then, measure the devices that are left out, next to the training.

        They are idle, so they can be measured without stopping the main device.
        If one would now help, the split is raced against the main device alone.
        """
        main = self.plan.main
        if not self._probing:
            busy = {k for p in (self.plan, *(s.plan for s in self._queue), *self._schedule) for k in p.split}
            idle = [k for k in self.workers if k not in busy and k in self.profiles]
            if not idle or time.time() < self._recheck_at:
                return
            for k in idle:
                p, m = self.profiles[k], self.profiles[main]
                pair = planner.split_batch(self.profiles, main, (k,), self.batch, self._tail)
                n = pair.split[k] if pair else max(p.min_batch, round(self.batch * m.alone(self.batch) /
                                                                     (m.alone(self.batch) + p.alone(self.batch))))
                n = min(n, p.max_batch)
                if self._try(k, lambda: self._send(k, "loop", n, time.time(), PROBE_SECONDS)) is None and k in self.workers:
                    self._probing[k] = n, time.time()
            return
        for k, (n, started) in list(self._probing.items()):
            if k not in self.workers:
                del self._probing[k]
            elif self.workers[k].poll(0) or time.time() - started > self.timeout:
                took = self._try(k, lambda: self._recv(k, 1e-3))
                del self._probing[k]
                if took is not None:
                    p = self.profiles[k]
                    p.shared = took / (p.scale * p.alone(n))
        if self._probing:
            return
        better = planner.plan(self.profiles, self.batch, main=main, tail=self._tail)
        self._recheck_at = time.time() + self._recheck
        if len(better.split) > 1 and set(better.split) != set(self.plan.split):
            self.log(f"fog: trying {better.split} again")
            self.plan = better
            self._times.clear()
            self._start_race()
        else:
            self._recheck *= 2

    def _finish_probing(self):
        """Wait for the measurements of left-out devices, before talking to them otherwise."""
        for k in list(self._probing):
            self._try(k, lambda: self._recv(k))
        self._probing.clear()

    def fit(self, steps, rebalance_every=20):
        """Train for some steps and return the loss of each.

        Ctrl+C takes effect after the current step, so checkpoint() still works.
        """
        with _interrupt_between_steps() as check:
            return self._fit(steps, rebalance_every, check)

    def _fit(self, steps, rebalance_every, check):
        losses: list[float] = []
        self.log(f"fog: plan {self.plan.split}, main {self.plan.main}")
        auto = bool(self.profiles)
        if auto and not self._tried:
            self._tried = True
            if len(self.plan.split) > 1:
                self._start_race()
        while len(losses) < steps:
            start = time.perf_counter()
            plan, loss, took = self._step()
            losses.append(loss)
            check()
            if not auto:
                continue
            if self._race:
                self._race_step(plan, time.perf_counter() - start)
                continue
            if len(self.plan.split) > 1 and plan is self.plan:
                for k, dt in took.items():
                    self._times[k].append(dt)
                if len(self._times[plan.main]) >= rebalance_every:
                    self._rebalance(self._times)
                    self._times.clear()
            elif plan is not self.plan:
                self._times.clear()
            self._probe()
        return losses

    def state_dict(self):
        """The trained weights, from the main device."""
        return {k: torch.as_tensor(v) for k, v in self._call(self.plan.main, "state").items()}

    def checkpoint(self):
        """Everything needed to continue this run later, in host memory.

        Contains only tensors and plain values, so torch.save and torch.load
        work on it. When and where to save is up to the caller. Random numbers
        drawn by the model, as in dropout, do not continue where they were.
        """
        # Steps that are loading have not been trained on yet.
        epoch, at = self._queue[0].position if self._queue else (self._epoch, self._at)
        saved = torch.load(io.BytesIO(self._call(self.plan.main, "save")), weights_only=False)
        return dict(**saved, scale=self.scale, good=self._good,
                    data=dict(epoch=epoch, at=at, size=len(self.dataset)))

    def restore(self, checkpoint):
        """Continue from a checkpoint(). The devices and the batch size may differ."""
        self._finish_probing()
        size = checkpoint["data"]["size"]
        if size != len(self.dataset):
            raise ValueError(f"the checkpoint is from a dataset of {size} samples, this one has {len(self.dataset)}")
        for k in list(self.workers):  # helpers need the parts that are not trained, too
            parts = ("model", "optimizer") if k == self.plan.main else ("model",)
            data = io.BytesIO()
            torch.save({p: checkpoint[p] for p in parts}, data)
            self._call(k, "restore", data.getvalue())
        self.scale = checkpoint["scale"] if self._amp else 1.0
        self._good = checkpoint["good"]
        self._rng.set_state(checkpoint["data"]["epoch"])
        self._shuffle()
        self._at = checkpoint["data"]["at"]
        self._queue.clear()
        self._schedule.clear()
        self._race = None
        self._exported = False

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
