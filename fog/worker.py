"""One process per device. The trainer sends commands over a pipe; gradients and
parameters travel as flat float32 vectors in shared host memory.

Gradients move in buckets. A helper copies each bucket to host memory as soon
as backward has produced it, then tells the main device through its inbox. The
main device adds up a bucket in host memory once every helper has sent it, and
copies the sum to itself, while backward is still running elsewhere. A message
is only sent after its data is written, so no bucket is read half-written.
"""
from __future__ import annotations

import contextlib
import queue
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from .planner import buckets as make_buckets


def serve(device, conn, job, params, grads, inboxes):
    import torch
    from torch.utils.data import default_collate

    dev, kind = device.id, device.kind
    if kind == "vulkan":
        import torchvulkan
        sync = lambda: torchvulkan.synchronize(dev)
    elif kind in ("cuda", "xpu", "mps"):
        sync = getattr(torch, kind).synchronize
    else:
        sync = lambda: None
        if device.threads:
            torch.set_num_threads(device.threads)

    model = job["model"].to(dev)
    model.train()
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = job["optimizer"](weights)
    dataset, loss_fn = job["dataset"], job["loss_fn"]
    amp = job["amp"] and kind != "cpu"

    sizes = [w.numel() for w in weights]
    offsets = [0]
    for n in sizes:
        offsets.append(offsets[-1] + n)
    groups = make_buckets(sizes, job["bucket"])
    ranges = [(offsets[g[0]], offsets[g[-1] + 1]) for g in groups]
    owner = {i: b for b, g in enumerate(groups) for i in g}
    side = torch.cuda.Stream(dev) if kind == "cuda" else None
    on_side = (lambda: torch.cuda.stream(side)) if side else contextlib.nullcontext
    # torchvulkan does not say it is safe to use from two threads at once, so
    # other accelerators never touch the device outside the main thread. They
    # send all buckets after backward, and receive them in apply. Copying on
    # the backward thread instead was measured: it was slower, not faster.
    threaded = kind in ("cuda", "cpu")

    # --- sending (helpers)
    lock, out = threading.Lock(), queue.SimpleQueue()
    sent_all = threading.Event()
    send = dict(armed=False, attempt=0, main=None, left=[], sent=[], todo=0, error=None)

    def copy_bucket(attempt, b, event):
        lo, hi = ranges[b]
        try:
            with on_side():
                if event is not None:
                    side.wait_event(event)
                g = torch.cat([weights[i].grad.detach().float().flatten() for i in groups[b]])
                grads[device.key][lo:hi].copy_(g)  # pageable memory, so this waits for the copy
            inboxes[send["main"]].put((attempt, device.key, b))
        except Exception as e:
            send["error"] = e
        with lock:
            send["todo"] -= 1
            if send["todo"] == 0:
                sent_all.set()

    def copier():
        if kind == "cuda":
            torch.cuda.set_device(dev)
        while (item := out.get()) is not None:
            copy_bucket(*item)

    def bucket_ready(b):
        event = None
        if side is not None:
            event = torch.cuda.Event()
            event.record()
        if threaded:
            out.put((send["attempt"], b, event))
        else:
            copy_bucket(send["attempt"], b, event)

    def on_grad(i):
        if not send["armed"]:
            return
        with lock:
            b = owner[i]
            send["left"][b] -= 1
            fire = send["left"][b] == 0 and not send["sent"][b]
            if fire:
                send["sent"][b] = True
        if fire:
            bucket_ready(b)

    for i, w in enumerate(weights):
        w.register_post_accumulate_grad_hook(lambda _, i=i: on_grad(i))
    if threaded:
        threading.Thread(target=copier, daemon=True).start()

    def start_sending(attempt, main, overlap):
        with lock:
            send.update(attempt=attempt, main=main, left=[len(g) for g in groups],
                        sent=[False] * len(groups), todo=len(groups), error=None)
            sent_all.clear()
        send["armed"] = overlap and threaded

    def finish_sending():
        """Send what backward did not trigger, such as unused parameters."""
        send["armed"] = False
        with lock:
            rest = [b for b, s in enumerate(send["sent"]) if not s]
            for b in rest:
                send["sent"][b] = True
        for b in rest:
            bucket_ready(b)
        sent_all.wait()
        if send["error"] is not None:
            raise send["error"]

    # --- receiving (main device)
    inbox = inboxes[device.key]
    recv = dict(thread=None, done=set(), incoming=None, summed=None)
    cancel = threading.Event()

    def receive(attempt, helpers):
        got = [set() for _ in groups]
        per_helper = {h: 0 for h in helpers}
        left = len(groups)
        while left and not cancel.is_set():
            try:
                a, h, b = inbox.get(timeout=.05)
            except queue.Empty:
                continue
            if a != attempt or h not in per_helper or h in got[b]:
                continue  # left over from a step that was redone
            got[b].add(h)
            per_helper[h] += 1
            if per_helper[h] == len(groups):
                recv["done"].add(h)
            if len(got[b]) == len(helpers):
                lo, hi = ranges[b]
                total = recv["summed"][lo:hi]
                total.copy_(grads[helpers[0]][lo:hi])
                for other in helpers[1:]:
                    total += grads[other][lo:hi]
                if threaded:
                    with on_side():
                        recv["incoming"][lo:hi].copy_(total)
                left -= 1

    def start_receiving(attempt, helpers):
        if recv["incoming"] is None:
            recv["incoming"] = torch.empty(offsets[-1], device=dev)
            recv["summed"] = torch.empty(offsets[-1])
        recv["done"] = set()
        cancel.clear()
        recv["thread"] = threading.Thread(target=receive, args=(attempt, helpers), daemon=True)
        recv["thread"].start()

    def stop_receiving():
        t = recv["thread"]
        if t is not None:
            cancel.set()
            t.join()
            recv["thread"] = None

    def batched_unscale_works():
        """PyTorch's own unscale-and-check, used by GradScaler, is internal and
        not every backend has it. Try it on scratch tensors first."""
        try:
            g = [torch.tensor([2.0, 4.0], device=dev), torch.tensor([float("inf")], device=dev)]
            found = torch.zeros(1, device=dev)
            torch._amp_foreach_non_finite_check_and_unscale_(g, found, torch.full((1,), .5, device=dev))
            return found.item() == 1 and g[0].cpu().tolist() == [1.0, 2.0]
        except Exception:
            return False

    batched = batched_unscale_works()

    def unscale(scale):
        """Divide gradients by scale. False if any of them is inf or nan."""
        grads_ = [w.grad for w in weights]
        if batched:
            found = torch.zeros(1, device=dev)
            torch._amp_foreach_non_finite_check_and_unscale_(grads_, found, torch.full((1,), 1 / scale, device=dev))
            return not found.item()
        for g in grads_:
            g /= scale
        return bool(torch.stack([g.isfinite().all() for g in grads_]).all())

    def write(tensors, out):
        with torch.no_grad():
            out.copy_(torch.cat([t.detach().float().flatten() for t in tensors]))

    def pull():
        with torch.no_grad():
            flat = params.to(dev)
            for w, v in zip(weights, flat.split([w.numel() for w in weights])):
                w.copy_(v.view_as(w))

    # Samples are read in the background while the device computes. Only these
    # threads touch the dataset, so with one loader it need not be thread-safe.
    pool = ThreadPoolExecutor(job["loaders"])
    pending = {}  # step number -> samples being loaded

    def submit(indices):
        k = max(1, -(-len(indices) // job["loaders"]))
        return [pool.submit(lambda part: [dataset[i] for i in part], indices[at:at + k])
                for at in range(0, len(indices), k)]

    def ready(parts):
        x, y = default_collate([s for p in parts for s in p.result()])
        if kind == "cuda":
            x, y = x.pin_memory(), y.pin_memory()
        return x, y

    def load(number, indices):
        """Start loading for a coming step. A repeated number replaces the old one."""
        for old in [k for k in pending if k < number - 16]:
            del pending[old]  # left over from steps this device was taken off
        pending[number] = submit(indices)

    def compute(batch, total, scale):
        """Backward pass of this device's share, weighted by its size."""
        t = time.perf_counter()
        x, y = batch
        n = len(x)
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(kind, dtype=torch.float16, enabled=amp):
            out = model(x)
        loss = loss_fn(out.float() if amp else out, y)
        (loss * (n / total * scale)).backward()
        for w in weights:
            if w.grad is None:
                w.grad = torch.zeros_like(w)
        loss = loss.item()
        sync()
        dt = time.perf_counter() - t
        if device.slowdown > 1:
            time.sleep(dt * (device.slowdown - 1))
        return loss

    def clear():
        optimizer.zero_grad(set_to_none=True)

    def abort():
        """Forget a step that is being redone."""
        stop_receiving()
        clear()

    def step(number, total, scale, helper, fresh, attempt=0, main=None, helpers=(), overlap=True):
        t = time.perf_counter()
        batch = ready(pending.pop(number))
        if helper:
            if fresh:
                pull()
            start_sending(attempt, main, overlap)
        elif helpers:
            start_receiving(attempt, list(helpers))
        loss = compute(batch, total, scale)
        if helper:
            finish_sending()
            clear()
        return loss, time.perf_counter() - t

    def apply(helpers, scale, export, wait):
        """Main device: add the helpers' gradients, then update.

        Returns whether the update was made (not with inf or nan gradients
        under mixed precision), and the helpers whose gradients never came.
        """
        if helpers:
            recv["thread"].join(wait)
            if recv["thread"].is_alive():
                missing = [h for h in helpers if h not in recv["done"]]
                abort()
                return False, missing
            recv["thread"] = None
        with torch.no_grad():
            if helpers:
                if side is not None:
                    torch.cuda.current_stream().wait_stream(side)
                if not threaded:
                    recv["incoming"].copy_(recv["summed"])
                flat = recv["incoming"]
                for w, g in zip(weights, flat.split(sizes)):
                    w.grad += g.view_as(w)
            ok = unscale(scale) if scale != 1 else True
        if ok:
            optimizer.step()
        clear()
        if export:
            write(weights, params)
        sync()
        return ok, []

    def median_time(f, n=3):
        ts = []
        for _ in range(n):
            t = time.perf_counter(); f(); sync(); ts.append(time.perf_counter() - t)
        return sorted(ts)[n // 2]

    @contextlib.contextmanager
    def untouched():
        """Undo what measuring does to the model, such as BatchNorm statistics."""
        saved = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        try:
            yield
        finally:
            clear()
            model.load_state_dict(saved)

    spare = {}

    def one(n):
        """Seconds for a training step on n samples, without the update.

        The next batch loads meanwhile, as in training, so a dataset that is
        slower than the device shows up here too.
        """
        idx = [i % len(dataset) for i in range(n)]
        if n not in spare:
            spare.clear()
            spare[n] = submit(idx)
        for part in spare[n]:
            part.result()
        sync()
        t = time.perf_counter()
        parts = spare.pop(n)
        if job["prefetch"]:
            spare[n] = submit(idx)
        else:
            parts = submit(idx)
        compute(ready(parts), n, 1.0)
        clear()
        sync()
        for part in spare.get(n, ()):
            part.result()
        return time.perf_counter() - t

    def settle(n, limit):
        """Repeat until step times agree: kernels compile and clocks ramp up."""
        start, ts = time.perf_counter(), []
        while len(ts) < 3 or max(ts[-3:]) > 1.1 * min(ts[-3:]):
            ts.append(one(n))
            if time.perf_counter() - start > limit:
                break

    def quick(n):
        """Rough step time, to decide which device to profile first."""
        with untouched():
            settle(n, 3)
            return one(n)

    def profile(batch, budget, deadline):
        """Measure step time across batch sizes, several times over.

        Sizes that take longer than deadline are never worth assigning, so the
        sweep stops at the first of them.
        """
        limit = min(batch, device.max_batch or batch)
        # The throwaway optimizer stays alive below, so the memory limit found
        # there already includes optimizer state.
        copies = [w.detach().clone().requires_grad_() for w in weights]
        trial = job["optimizer"](copies)

        def opt():
            for c in copies:
                c.grad = torch.zeros_like(c)
            trial.step()

        with untouched():
            opt()
            opt_t = median_time(opt)
            samples, largest, start = {}, limit, time.perf_counter()
            for n in sorted({1, *(max(1, int(limit * k / 16)) for k in (.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16))}):
                try:
                    settle(n, budget / 8)
                    samples[n] = [one(n)]
                except RuntimeError as e:
                    if not isinstance(e, torch.OutOfMemoryError) and "memory" not in str(e).lower():
                        raise
                    clear()
                    largest = max(samples, default=0)
                    break
                if deadline and samples[n][0] > deadline:
                    largest = n
                    break
            if not samples:
                raise RuntimeError("not enough memory for a single sample")
            # Clocks drift, so sweep all sizes repeatedly, not one size at a time.
            sweep = 0
            while sweep < 2 or (sweep < 15 and time.perf_counter() - start < budget):
                for n in sorted(samples, reverse=sweep % 2 == 0):
                    samples[n].append(one(n))
                sweep += 1
            med = {n: sorted(ts)[len(ts) // 2] for n, ts in samples.items()}
            spread = sorted(abs(t / med[n] - 1) for n, ts in samples.items() for t in ts)
            scratch = torch.empty_like(params)
            grads_like = [torch.zeros_like(w) for w in weights]
            push = median_time(lambda: write(grads_like, scratch), 5)
            pull_t = median_time(lambda: scratch.to(dev), 5)
        return dict(points=sorted(med.items()), max_batch=largest, push=push, pull=pull_t,
                    opt=opt_t, noise=spread[int(len(spread) * .9)])

    def loop(n, start, seconds):
        """Median step time over a period shared with the other devices."""
        with untouched():
            one(n)
            while time.time() < start:
                time.sleep(.0005)
            ts, t0 = [], time.perf_counter()
            while time.perf_counter() - t0 < seconds or len(ts) < 3:
                ts.append(one(n))
        return sorted(ts)[len(ts) // 2]

    def state():
        return {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}

    commands = dict(clear=abort, quick=quick, profile=profile, loop=loop, step=step, apply=apply, state=state,
                    export=lambda: write(weights, params))
    conn.send(("ok", None))
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            pool.shutdown(wait=False, cancel_futures=True)
            return
        if msg[0] == "load":  # no answer; a failure shows up in the step itself
            load(*msg[1:])
            continue
        try:
            conn.send(("ok", commands[msg[0]](*msg[1:])))
        except Exception as e:
            conn.send(("error", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=-3)}"))


def main(device, conn, *args):
    try:
        serve(device, conn, *args)
    except Exception as e:  # failed before it was ready
        conn.send(("error", f"{type(e).__name__}: {e}"))
