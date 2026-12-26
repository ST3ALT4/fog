import pytest

from fog.devices import Device, merge, select
from fog.planner import Profile, plan


def P(rate, copy=0.0, max_batch=10**6, fixed=0.0):
    return Profile.linear(fixed, 1 / rate, max_batch, push=copy / 2, pull=copy / 2)


def test_equal_devices_split_evenly():
    p = plan({"a": P(100), "b": P(100)}, 64)
    assert p.split == {"a": 32, "b": 32} and p.step_time == pytest.approx(0.32)


def test_split_follows_speed():
    p = plan({"a": P(1000), "b": P(600)}, 160)
    assert p.split == {"a": 100, "b": 60}


def test_slow_helper_with_costly_sync_is_left_out():
    # This laptop's CNN numbers: 1500/s and 26/s with 7 ms copies.
    assert plan({"gpu": P(1500, .007), "igpu": P(26, .007)}, 64).split == {"gpu": 64}


def test_same_pair_pays_off_with_a_larger_batch():
    d = {"a": P(300, .02), "b": P(150, .02)}
    assert len(plan(d, 4).split) == 1
    assert len(plan(d, 256).split) == 2


def test_split_when_batch_does_not_fit_on_one_device():
    p = plan({"a": P(1000, max_batch=40), "b": P(10, 1.0, max_batch=40)}, 64)
    assert sum(p.split.values()) == 64 and max(p.split.values()) <= 40


def test_impossible_batch():
    with pytest.raises(ValueError):
        plan({"a": P(1, max_batch=2), "b": P(1, max_batch=2)}, 5)


FOUND = merge([["cuda:0", "RTX", 6, 0]],
              [["vulkan:0", "RTX", 6, 1], ["vulkan:1", "RTX", 6, 1], ["vulkan:2", "Arc", 8, 2], ["vulkan:3", "llvmpipe", 8, 0x10005]])


def ids(devices):
    return [d.id for d in devices]


def test_vulkan_duplicates_and_software_renderers_are_dropped(monkeypatch):
    monkeypatch.delenv("FOG_DEVICES", raising=False)
    assert ids(select(found=FOUND)) == ["cuda:0", "vulkan:1", "vulkan:2"]


def test_cpu_trains_only_when_asked(monkeypatch):
    monkeypatch.delenv("FOG_DEVICES", raising=False)
    cpu = Device("cpu")
    assert "cpu" not in ids(select(found=FOUND + [cpu]))
    assert ids(select(found=[cpu])) == ["cpu"]
    assert ids(select(["cuda:0", "cpu"], FOUND + [cpu])) == ["cuda:0", "cpu"]


def test_only_exposed_devices_are_used(monkeypatch):
    monkeypatch.setenv("FOG_DEVICES", "cuda:0, vulkan:2")
    assert ids(select(found=FOUND)) == ["cuda:0", "vulkan:2"]
    assert ids(select(["vulkan:0"], FOUND)) == ["vulkan:0"]  # the argument wins


@pytest.mark.parametrize("want", [["cuda:7"], ["cuda:0", "vulkan:0"], ["cuda:0", "cuda:0"], []])
def test_bad_selections_are_refused(want):
    with pytest.raises(ValueError):
        select(want, FOUND)


def test_curved_step_times_are_followed():
    # Flat up to 16 samples, then steep: a line through the ends would mislead.
    p = Profile([(1, .10), (16, .11), (32, .42)], 32)
    assert p.time(16) == pytest.approx(.11) and p.time(24) == pytest.approx(.265)
    got = plan({"a": p, "b": Profile([(1, .10), (16, .11), (32, .42)], 32)}, 32)
    assert got.split == {"a": 16, "b": 16} and got.step_time == pytest.approx(.11)


def test_fastest_device_leads():
    # Otherwise the trial would compare the split with a slow device alone.
    for d in ({"slow": P(250), "fast": P(500)}, {"fast": P(500), "slow": P(250)}):
        assert plan(d, 48).main == "fast"


def test_buckets_follow_backward_order():
    from fog.planner import buckets
    assert buckets([5, 5, 5, 5], 10) == [[2, 3], [0, 1]]
    assert buckets([30, 1, 1], 10) == [[0, 1, 2]]
    assert buckets([1, 1, 30], 10) == [[2], [0, 1]]


def test_overlap_makes_a_split_worth_it():
    # Copies cost as much as the time saved, unless most of them are hidden.
    d = {"a": P(1000, .015), "b": P(500, .015)}
    assert len(plan(d, 48).split) == 1
    assert len(plan(d, 48, tail=.1).split) == 2


def test_no_device_gets_less_than_its_smallest_batch():
    a, b = P(1000), P(30)
    assert plan({"a": a, "b": b}, 64, min_gain=0).split == {"a": 63, "b": 1}
    b.min_batch = 2
    assert plan({"a": a, "b": b}, 64, min_gain=0).split["a"] in (62, 64)


def test_a_device_that_cannot_overlap_pays_for_the_whole_copy():
    d = {"a": P(1000, .015), "b": P(500, .015)}
    d["b"].overlap = False
    assert len(plan(d, 48, tail=.1).split) == 1


def test_slowdown_from_running_together_only_counts_against_splits():
    p = {"a": P(1, max_batch=100), "b": P(.25, max_batch=100)}
    assert len(plan(p, 100).split) == 2
    for v in p.values():
        v.shared = 1.3  # a split now takes about 104, the main device alone still 100
    assert plan(p, 100).split == {"a": 100}
