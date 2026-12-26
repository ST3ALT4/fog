"""Choose which devices to use and how to split each batch. No torch in here."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations


@dataclass
class Profile:
    """Measured costs of one device, in seconds.

    points holds (samples, step time) pairs. Step time is rarely a straight
    line in the batch size, so it is interpolated between what was measured.
    """
    points: list[tuple[int, float]]
    max_batch: int
    min_batch: int = 1  # some layers, such as BatchNorm, cannot train on one sample
    push: float = 0.0   # copy a full gradient (or all parameters) to host memory
    pull: float = 0.0   # copy the same amount back
    opt: float = 0.0    # optimizer step
    noise: float = 0.0  # typical spread between repeats, as a fraction
    scale: float = 1.0   # correction for drift, such as clocks changing, measured alone
    shared: float = 1.0  # extra slowdown while other devices run too
    overlap: bool = True  # can it send gradients while backward is still running?

    def __post_init__(self):
        top, pts = 0.0, []
        for n, t in sorted(self.points):  # more samples never take less time
            top = max(top, t)
            pts.append((n, top))
        self.points = pts

    @classmethod
    def linear(cls, fixed, per_sample, max_batch, **kw):
        return cls([(1, fixed + per_sample), (2, fixed + 2 * per_sample)], max_batch, **kw)

    def alone(self, n: int) -> float:
        """Step time for n samples with nothing else running."""
        pts = self.points
        if len(pts) == 1 or n <= pts[0][0]:
            return pts[0][1] * max(1.0, n / pts[0][0])
        i = next((i for i in range(1, len(pts)) if n <= pts[i][0]), len(pts) - 1)
        (a, ta), (b, tb) = pts[i - 1], pts[i]
        return ta + (tb - ta) * (n - a) / (b - a)

    def time(self, n: int, together: bool = False) -> float:
        """Expected step time now, on its own or next to other devices."""
        return self.scale * (self.shared if together else 1.0) * self.alone(n)


@dataclass
class Plan:
    main: str               # runs the optimizer and holds the real parameters
    split: dict[str, int]   # samples per device, main included
    step_time: float        # predicted seconds per step


def buckets(sizes: list[int], cap: int) -> list[list[int]]:
    """Group parameters, by index, into buckets of about cap elements.

    Backward produces gradients roughly from the last parameter to the first,
    so buckets are formed in that order and bucket 0 is ready first.
    """
    out, cur, n = [], [], 0
    for i in reversed(range(len(sizes))):
        cur.append(i)
        n += sizes[i]
        if n >= cap:
            out.append(sorted(cur)); cur, n = [], 0
    if cur:
        out.append(sorted(cur))
    return out


def _capacity(p: Profile, budget: float, together: bool) -> int:
    """Most samples p can process within budget seconds, or 0 if it cannot do its smallest batch."""
    lo, hi = 0, p.max_batch
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if p.time(mid, together) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo if lo >= p.min_batch else 0


def copy_time(p: Profile, tail: float) -> float:
    """What copying adds to a helper's step: new parameters in, gradients out."""
    return p.pull + (tail if p.overlap else 1.0) * p.push


def split_batch(profiles: dict[str, Profile], main: str, helpers: tuple[str, ...], batch: int,
                tail: float = 1.0) -> Plan | None:
    """Fastest split over exactly these devices, or None if there is none.

    tail is the share of gradient copying that cannot overlap with backward:
    1 without overlap, about 1 / number of buckets with it.
    """
    m = profiles[main]
    names = (main, *helpers)
    if sum(profiles[n].max_batch for n in names) < batch or batch < sum(profiles[n].min_batch for n in names):
        return None
    copies = {n: 0.0 if n == main else copy_time(profiles[n], tail) for n in names}
    # The main device can only take in gradients as early as the helpers send them.
    late = tail if all(profiles[n].overlap for n in helpers) else 1.0
    serial = m.opt + (late * m.pull + m.push if helpers else 0.0)

    together = bool(helpers)

    def shares(deadline):
        return {n: _capacity(profiles[n], deadline - copies[n], together) for n in names}

    lo, hi = 0.0, max(copies[n] + profiles[n].time(batch, together) for n in names) * (1 + 1e-9)
    for _ in range(40):
        mid = (lo + hi) / 2
        if sum(shares(mid).values()) >= batch:
            hi = mid
        else:
            lo = mid
    split = shares(hi)
    # Hand back any rounding excess, slowest device per sample first.
    for n in sorted(names, key=lambda n: -profiles[n].time(batch)):
        split[n] -= min(max(0, split[n] - profiles[n].min_batch), max(0, sum(split.values()) - batch))
    if min(split.values()) < 1 or sum(split.values()) != batch:
        return None  # some device has nothing to do; a smaller set covers this
    compute = max(copies[n] + profiles[n].time(split[n], together) for n in names)
    return Plan(main, split, compute + serial)


def solo(profiles: dict[str, Profile], batch: int, tail: float = 1.0) -> Plan | None:
    plans = [split_batch(profiles, n, (), batch) for n in profiles]
    return min((p for p in plans if p), key=lambda p: p.step_time, default=None)


def plan(profiles: dict[str, Profile], batch: int, min_gain: float = 0.03, main: str | None = None,
         tail: float = 1.0) -> Plan:
    """The fastest plan. Extra devices must be worth at least min_gain.

    main fixes the leading device, once it holds the trained weights.
    """
    best = alone = split_batch(profiles, main, (), batch) if main else solo(profiles, batch)
    # The fastest device leads whenever it can take the whole batch, so that a
    # split is always judged against, and can fall back to, the best single device.
    for main in ([main] if main else alone.split if alone else profiles):
        others = [n for n in profiles if n != main]
        for k in range(1, len(others) + 1):
            for helpers in combinations(others, k):
                p = split_batch(profiles, main, helpers, batch, tail)
                if p and (best is None or p.step_time < best.step_time):
                    best = p
    if best is None:
        raise ValueError(f"a batch of {batch} does not fit on these devices, even split")
    if alone and best.step_time > alone.step_time * (1 - min_gain):
        return alone
    return best
