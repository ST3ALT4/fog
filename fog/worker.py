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
import io
import queue
import signal
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from .planner import buckets as make_buckets


def to_cpu(x):
    """A copy of nested dicts, lists and tuples with every tensor in host memory."""
    if hasattr(x, "detach"):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {k: to_cpu(v) for k, v in x.items()}
    if type(x) in (list, tuple):
        return type(x)(to_cpu(v) for v in x)
    return x


def serve(device, conn, job, params, grads, inboxes):
    import torch
    from torch.utils.data import default_collate

    dev, kind = device.id, device.kind
    if kind == "vulkan":
        import fogtorch
        sync = lambda: fogtorch.synchronize(dev)
    elif kind in ("cuda", "xpu", "mps"):
        sync = getattr(torch, kind).synchronize
    else:
        sync = lambda: None
        if device.threads:
            torch.set_num_threads(device.threads)

    model = job["model"].to(dev)
    model.train()
    weights = [p for p in model.parameters() if p.requires_grad]
    # How this device runs the model. tune() switches on what makes it faster.
    use = dict(channels_last=False, bf16=False, tf32=False, compile=False, fused=False)

    def make_optimizer(params):
        return job["optimizer"](params, fused=True) if use["fused"] else job["optimizer"](params)

    optimizer = make_optimizer(weights)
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
    # fogtorch does not say it is safe to use from two threads at once, so
    # other accelerators never touch the device outside the main thread. They
    # send all buckets after backward, and receive them in apply. Copying on
    # the backward thread instead was measured: it was slower, not faster.
    threaded = kind in ("cuda", "cpu")

    # --- sending (helpers)
    lock, out = threading.Lock(), queue.SimpleQueue()
    sent_all = threading.Event()
    send = dict(armed=False, attempt=0, main=None, left=[], sent=[], todo=0, error=None, stale=False)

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
            if send["sent"][b]:
                send["stale"] = True  # what was sent is missing this part
                return
            send["left"][b].discard(i)
            fire = not send["left"][b]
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
            send.update(attempt=attempt, main=main, left=[set(g) for g in groups],
                        sent=[False] * len(groups), todo=len(groups), error=None, stale=False)
            sent_all.clear()
        send["armed"] = overlap and threaded

    def send_everything(attempt):
        """All gradients in one copy, for devices that only send after backward."""
        try:
            grads[device.key].copy_(torch.cat([w.grad.detach().float().flatten() for w in weights]))
            for b in range(len(groups)):
                inboxes[send["main"]].put((attempt, device.key, b))
        except Exception as e:
            send["error"] = e
        sent_all.set()

    def finish_sending():
        """Send what backward did not trigger, such as unused parameters.

        Returns False if a gradient changed after it was sent. Backward can add
        to one twice, for example with reentrant checkpointing.
        """
        send["armed"] = False
        with lock:
            rest = [b for b, s in enumerate(send["sent"]) if not s]
            for b in rest:
                send["sent"][b] = True
        if not threaded and len(rest) == len(groups):
            send_everything(send["attempt"])  # one copy costs less than one per bucket
        else:
            for b in rest:
                bucket_ready(b)
        sent_all.wait()
        if send["error"] is not None:
            raise send["error"]
        return not send["stale"]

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
            torch._foreach_copy_(weights, [v.view_as(w) for w, v in zip(weights, flat.split(sizes))])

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

    # Memory layouts only apply to image (4-D) and volume (5-D) weights.
    dims = {t.dim() for t in model.state_dict().values()} & {4, 5}
    layout = {(4,): torch.channels_last, (5,): torch.channels_last_3d}.get(tuple(dims))
    matmul_precision = torch.get_float32_matmul_precision()
    compiled = None

    def apply_settings(**changes):
        nonlocal compiled
        if use["channels_last"] != changes.get("channels_last", use["channels_last"]):
            model.to(memory_format=layout if changes["channels_last"] else torch.contiguous_format)
        use.update(changes)
        torch.set_float32_matmul_precision("high" if use["tf32"] else matmul_precision)
        if use["compile"] and compiled is None:
            compiled = torch.compile(model, dynamic=True)  # one compilation covers all batch sizes

    def compute(batch, total, scale, wait=True):
        """Backward pass of this device's share, weighted by its size.

        Without wait, the loss is returned as a tensor that may still be computing.
        """
        t = time.perf_counter()
        x, y = batch
        n = len(x)
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        if use["channels_last"] and x.dim() in dims:
            x = x.contiguous(memory_format=layout)
        with torch.autocast(kind, dtype=torch.bfloat16 if use["bf16"] else torch.float16, enabled=amp):
            out = (compiled if use["compile"] else model)(x)
        loss = loss_fn(out.float() if amp else out, y)
        (loss * (n / total * scale)).backward()
        for w in weights:
            if w.grad is None:
                w.grad = torch.zeros_like(w)
        if not wait and device.slowdown == 1:
            return loss.detach()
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
        loss, complete = compute(batch, total, scale), True
        if helper:
            complete = finish_sending()
            clear()
        return loss, time.perf_counter() - t, complete

    def update(scale):
        """Apply the gradients. Under mixed precision, not if any is inf or nan."""
        # The check is needed at every scale, including 1.
        ok = unscale(scale) if job["amp"] else True
        if ok:
            optimizer.step()
        clear()
        return ok

    def solo(number, total, scale):
        """A whole step without helpers. The device is only waited for at the end."""
        loss = compute(ready(pending.pop(number)), total, scale, wait=False)
        with torch.no_grad():
            ok = update(scale)
        loss = float(loss)
        sync()
        return loss, ok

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
            ok = update(scale)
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

    def out_of_memory(e):
        return isinstance(e, torch.OutOfMemoryError) or (isinstance(e, RuntimeError) and "memory" in str(e).lower())

    def smallest():
        """The smallest batch the model trains on. BatchNorm, for one, may refuse a single sample."""
        try:
            one(1)
            return 1
        except Exception as e:
            if out_of_memory(e):
                raise RuntimeError("not enough memory for a single sample") from e
            clear()
            try:
                one(2)
            except Exception:
                raise e  # one sample was not the problem
            return 2

    def quick(n):
        """Rough step time and the batch it is for, to decide which device to profile first."""
        with untouched():
            n = max(n, smallest())
            settle(n, 3)
            return n, one(n)

    def force(settings):
        """Use these settings without measuring them. For tests and benchmarks, before the first step."""
        nonlocal optimizer
        apply_settings(**settings)
        optimizer = make_optimizer(weights)

    def optimizer_time():
        """Seconds for an update, measured on copies of the weights."""
        copies = [w.detach().clone().requires_grad_() for w in weights]
        trial = make_optimizer(copies)

        def opt():
            for c in copies:
                c.grad = torch.zeros_like(c)
            trial.step()

        opt()
        return median_time(opt, 5)

    def tune(n, seconds):
        """Keep the ways of running the model that make this device faster.

        Each one is raced against the best so far on n samples, in turns because
        clocks drift. One that fails on this device or model is left out.
        Returns the settings kept and the speedup from those that change the
        forward and backward passes.
        """
        nonlocal optimizer
        options = [k for k, possible in (("channels_last", layout), ("bf16", job["precision"] and amp),
                                         ("tf32", job["precision"] and kind == "cuda"), ("compile", True)) if possible]
        gain = 1.0
        with untouched():
            while True:
                try:
                    settle(n, seconds)
                    break
                except Exception as e:
                    clear()
                    if not out_of_memory(e) or n < 4:
                        raise
                    n //= 2
            for name in options:
                took = {False: [], True: []}
                try:
                    apply_settings(**{name: True})
                    one(n)  # compiles
                    settle(n, seconds)
                    start = time.perf_counter()
                    while len(took[True]) < 3 or (len(took[True]) < 9 and time.perf_counter() - start < seconds):
                        for on in (False, True) if len(took[True]) % 2 else (True, False):
                            apply_settings(**{name: on})
                            one(n)
                            took[on].append(one(n))
                    faster = sorted(took[False])[len(took[False]) // 2] / sorted(took[True])[len(took[True]) // 2]
                except Exception:
                    clear()
                    faster = 0.0
                apply_settings(**{name: faster > 1.02})
                if use[name]:
                    gain *= faster
        # The optimizer has not run yet, so it can still be replaced. An
        # explicit choice by the user is kept.
        if not {"fused", "foreach"} & set(getattr(job["optimizer"], "keywords", None) or ()):
            plain = optimizer_time()
            try:
                use["fused"] = True
                use["fused"] = optimizer_time() < .98 * plain
            except Exception:  # not every optimizer or device has it
                use["fused"] = False
            optimizer = make_optimizer(weights)
        return [k for k, on in use.items() if on], gain

    def profile(batch, budget, deadline):
        """Measure step time across batch sizes, several times over.

        Sizes that take longer than deadline are never worth assigning, so the
        sweep stops at the first of them.
        """
        limit = min(batch, device.max_batch or batch)
        # The throwaway optimizer stays alive below, so the memory limit found
        # there already includes optimizer state.
        copies = [w.detach().clone().requires_grad_() for w in weights]
        trial = make_optimizer(copies)

        def opt():
            for c in copies:
                c.grad = torch.zeros_like(c)
            trial.step()

        with untouched():
            opt()
            opt_t = median_time(opt)
            least = smallest()
            samples, largest, start = {}, limit, time.perf_counter()
            for n in sorted({least, *(max(least, int(limit * k / 16)) for k in (.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16))}):
                try:
                    settle(n, budget / 8)
                    samples[n] = [one(n)]
                except RuntimeError as e:
                    if not out_of_memory(e):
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
        return dict(points=sorted(med.items()), max_batch=largest, min_batch=least, push=push, pull=pull_t,
                    overlap=job["overlap"] and threaded and not use["compile"], opt=opt_t, noise=spread[int(len(spread) * .9)])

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

    def save():
        """Model and optimizer state, as bytes: numpy lacks some of the types."""
        out = io.BytesIO()
        torch.save(to_cpu(dict(model=model.state_dict(), optimizer=optimizer.state_dict())), out)
        return out.getvalue()

    def restore(data):
        """The opposite of save. Helpers get no optimizer state."""
        saved = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        if "optimizer" not in saved:
            return
        for group in saved["optimizer"]["param_groups"]:
            if use["fused"] or "fused" in group:
                group["fused"] = use["fused"] or optimizer.param_groups[0].get("fused")
        optimizer.load_state_dict(saved["optimizer"])
        for w in weights:  # the memory layout may differ from the one saved
            for k, v in optimizer.state.get(w, {}).items():
                if torch.is_tensor(v) and v.shape == w.shape and v.dim() in dims:
                    optimizer.state[w][k] = torch.empty_like(w, dtype=v.dtype).copy_(v)

    commands = dict(clear=abort, quick=quick, tune=tune, use=force, profile=profile, loop=loop, step=step, solo=solo,
                    apply=apply, state=state, save=save, restore=restore, export=lambda: write(weights, params))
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
    # Ctrl+C reaches every process in the terminal. The trainer decides what to do.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        serve(device, conn, *args)
    except Exception as e:  # failed before it was ready
        conn.send(("error", f"{type(e).__name__}: {e}"))
