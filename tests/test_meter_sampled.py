"""Software-integral path of the meter against a synthetic backend whose
true energy is known: 10 W idle, 50 W while `busy` is set."""
import threading, time
from slmbench.power import PowerBackend, Reading
from slmbench.energy_meter import PowerSampler, measure


class Synthetic(PowerBackend):
    name = "synthetic"; covers = "test"; default_interval_s = 0.05
    def __init__(self): self.busy = threading.Event()
    def read(self): return Reading(50.0 if self.busy.is_set() else 10.0, 40, 1000, False, 0)


def run(interval, load_s):
    b = Synthetic(); s = PowerSampler(b, interval_s=interval); s.start()
    s.measure_idle(1.0)
    with measure(s) as m:
        b.busy.set(); time.sleep(load_s); b.busy.clear()
    s.stop()
    r = m.report
    true_j = 50.0 * r.work_s
    return r, true_j


def test_long_call():
    r, true_j = run(0.05, 2.0)
    assert abs(r.energy_j - true_j) <= 2 * r.energy_resolution_j, (r.energy_j, true_j)
    assert abs(r.idle_w - 10.0) < 0.5
    assert r.energy_source == "software_integral_settled"


def test_short_call():
    r, true_j = run(0.05, 0.3)
    assert abs(r.energy_j - true_j) <= 2 * r.energy_resolution_j, (r.energy_j, true_j)


def test_episode_counter_is_monotonic_and_matches():
    b = Synthetic(); s = PowerSampler(b, interval_s=0.05); s.start()
    e0, t0, _ = s.read_energy_j()
    b.busy.set(); time.sleep(1.0); b.busy.clear(); time.sleep(0.5)
    e1, t1, d = s.read_energy_j()
    s.stop()
    true_j = 50.0 * 1.0 + 10.0 * (t1 - t0 - 1.0)
    assert not d and e1 > e0
    assert abs((e1 - e0) - true_j) < 0.05 * 40 * 2, (e1 - e0, true_j)   # two edges of one interval at the 40 W step


if __name__ == "__main__":
    for iv, ld in [(0.05, 2.0), (0.05, 0.3), (0.2, 2.0), (0.2, 0.3)]:
        r, tj = run(iv, ld)
        print(f"interval={iv*1000:.0f}ms load={ld}s  measured={r.energy_j:6.2f} J  true={tj:6.2f} J  err={100*(r.energy_j-tj)/tj:+5.1f}%  res=±{r.energy_resolution_j:.2f} J  idle_w={r.idle_w:.2f}")


class FakeCounter(PowerBackend):
    """Hardware-counter backend that records every counter read."""
    name = "fake-counter"; covers = "test"; has_hw_counter = True
    counter_tick_s = 0.1; counter_min_gap_s = 0.25; default_interval_s = 0.05
    def __init__(self): self.reads = 0; self.t0 = time.monotonic()
    def read(self): return Reading(20.0, 40, 1000, False, 0)
    def read_counter_j(self): self.reads += 1; return 20.0 * (time.monotonic() - self.t0)


def test_in_episode_calls_do_not_touch_hw_counter():
    b = FakeCounter(); s = PowerSampler(b); s.start()
    before = b.reads
    for _ in range(5):
        with measure(s, use_counter=False) as m:
            time.sleep(0.05)
        assert m.report.energy_source == "power_field_estimate"
    s.stop()
    assert b.reads == before, f"counter read {b.reads - before} times inside an episode"


class Boxcar(PowerBackend):
    """Synthetic sensor that reports a 1 s moving average of true power,
    like the Orin NX INA3221 with 512-sample averaging."""
    name = "boxcar"; covers = "test"; default_interval_s = 0.02; settle_s = 1.1
    W = 1.0
    def __init__(self): self.edges = []    # (t, watts) step changes
    def set(self, w): self.edges.append((time.monotonic(), w))
    def true_power(self, t):
        w = 10.0
        for te, we in self.edges:
            if te <= t: w = we
        return w
    def read(self):
        now = time.monotonic(); n = 50
        avg = sum(self.true_power(now - self.W * (i + 0.5) / n) for i in range(n)) / n
        return Reading(avg, 40, 1000, False, 0)


def test_settled_window_recovers_filtered_energy():
    b = Boxcar(); s = PowerSampler(b); s.start()
    s.measure_idle(1.5)
    with measure(s) as m:
        b.set(50.0); time.sleep(1.5); b.set(10.0)
    s.stop()
    r = m.report
    true_j = 10.0 * r.work_s + 40.0 * 1.5
    assert r.energy_source == "software_integral_settled"
    assert abs(r.energy_j - true_j) / true_j < 0.05, (r.energy_j, true_j)


def test_unsettled_estimate_undercounts_filtered_sensor():
    b = Boxcar(); s = PowerSampler(b); s.start()
    s.measure_idle(1.5)
    with measure(s, use_counter=False) as m:
        b.set(50.0); time.sleep(1.5); b.set(10.0)
    s.stop()
    true_j = 10.0 * m.report.work_s + 40.0 * 1.5
    assert m.report.energy_j < 0.85 * true_j   # documents why episodes close with close_window
