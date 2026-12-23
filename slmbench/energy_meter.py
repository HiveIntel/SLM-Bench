"""Energy meter. Device-specific reads live in power.py; this module turns
them into per-call and per-episode energy with one API on every device.

Two modes, chosen by the backend:
- hardware counter (NVML): the counter is read exactly twice per window.
- sampled power (Jetson INA3221, Pi 5 PMIC): the sampling thread integrates
  power with the trapezoid rule into a software counter, which is then read
  the same way. Resolution is one sampling interval at the window's power.

GB10 notes, the NVML case, calibrated on the DGX Spark:

Measured behaviour of the GB10 under driver 580 / CUDA 13 (2026-11-06):

- nvmlDeviceGetTotalEnergyConsumption is a cumulative millijoule counter that
  ticks every ~100 ms and tracks load with no visible lag. It is the primary
  energy source. Reading it more often than every ~250 ms drains it: polled
  at 100 ms it undercounts a 3 s pulse by ~13 percent, at 20 ms by ~40
  percent, at 5 ms by ~80 percent. So it is read exactly twice per
  measurement, at the window edges, and never from the background sampler.
- Power (instant and average fields, nvidia-smi power.draw) updates every
  500 ms and lags the load by up to ~1 s. It is used for peak and average
  power, and for a trapezoid cross-check of the counter; it reads ~15 percent
  higher than the counter in steady state (different domain or calibration;
  a wall meter decides which is right).
- Temperature, SM clock and throttle reasons can be polled at any rate
  without disturbing the counter.
- NVML reports no memory on this unified-memory part; the caller measures
  memory process-side.

Energy resolution for one measurement is one counter tick (~100 ms) times
the power during the call, reported as `energy_resolution_j`. Calls shorter
than ~1 s should be measured in blocks or at the episode level.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, asdict
from typing import Optional

from .power import PowerBackend, detect


@dataclass
class Sample:
    t: float            # time.monotonic()
    wall: float         # time.time()
    watts: float        # instantaneous power (lagged on GB10)
    temp_c: int
    clock_mhz: int
    throttled: bool
    throttle_mask: int


@dataclass
class EnergyReport:
    energy_j: float               # counter delta over [t_start, t_end]
    energy_dynamic_j: float       # energy_j minus idle baseline over the window
    energy_power_field_j: float   # trapezoid of sampled power, cross-check only
    energy_resolution_j: float    # one counter tick (or sample interval) at mean power
    counter_disturbed: bool       # hardware counter read too soon after another
    wall_s: float
    avg_w: float
    peak_w: float
    idle_w: float
    samples: int
    temp_start_c: int
    temp_end_c: int
    temp_max_c: int
    clock_mhz_avg: float
    throttled: bool
    throttle_mask: int
    t_start: float = 0.0
    t_end: float = 0.0
    work_s: float = 0.0               # time the measured work took (window may be padded)
    energy_source: str = "counter"    # counter | software_integral | power_field_estimate
    power_backend: str = ""
    covers: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


class PowerSampler:
    """Background sampler plus cumulative energy, for any PowerBackend."""

    def __init__(self, backend: Optional[PowerBackend] = None, interval_s: Optional[float] = None, history_s: float = 3600.0):
        self.backend = backend or detect()
        self.name = self.backend.device_name()
        self.interval_s = interval_s or self.backend.default_interval_s
        self.hw_counter = self.backend.has_hw_counter
        self.min_gap_s = self.backend.counter_min_gap_s if self.hw_counter else 0.0
        self.tick_s = self.backend.counter_tick_s if self.hw_counter else self.interval_s
        self.settle_s = self.backend.settle_s
        self.buf: deque[Sample] = deque(maxlen=int(history_s / self.interval_s))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_counter_read_t: float = -1e9
        self._counter_lock = threading.Lock()
        self._soft_j = 0.0                 # software integral for sampled backends
        self._soft_last: Optional[tuple[float, float]] = None
        self.idle_w: float = 0.0

    # ---- cumulative energy ------------------------------------------------
    def read_energy_j(self) -> tuple[float, float, bool]:
        """(joules, monotonic time, disturbed)."""
        if self.hw_counter:
            with self._counter_lock:
                now = time.monotonic()
                disturbed = (now - self._last_counter_read_t) < self.min_gap_s
                j = self.backend.read_counter_j()
                self._last_counter_read_t = now
                return j, now, disturbed
        with self._lock:
            now = time.monotonic()
            j = self._soft_j
            if self._soft_last is not None:     # extend to now at last known power
                j += self._soft_last[1] * (now - self._soft_last[0])
            return j, now, False

    # ---- background sampling ---------------------------------------------
    def _run(self):
        next_t = time.monotonic()
        while not self._stop.is_set():
            r = self.backend.read()
            now = time.monotonic()
            s = Sample(now, time.time(), r.watts if r.watts is not None else 0.0, r.temp_c, r.clock_mhz, r.throttled, r.throttle_mask)
            with self._lock:
                if not self.hw_counter and r.watts is not None:
                    if self._soft_last is not None:
                        t0, w0 = self._soft_last
                        self._soft_j += 0.5 * (w0 + r.watts) * (now - t0)
                    self._soft_last = (now, r.watts)
                self.buf.append(s)
            next_t += self.interval_s
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="power-sampler", daemon=True)
            self._thread.start()
            while len(self.buf) < 2:
                time.sleep(self.interval_s / 2)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def latest(self) -> Optional[Sample]:
        with self._lock:
            return self.buf[-1] if self.buf else None

    def window(self, t0: float, t1: float) -> list[Sample]:
        with self._lock:
            return [s for s in self.buf if t0 <= s.t <= t1]

    def measure_idle(self, seconds: float = 3.0) -> float:
        e0, t0, _ = self.read_energy_j()
        time.sleep(seconds)
        e1, t1, _ = self.read_energy_j()
        self.idle_w = (e1 - e0) / (t1 - t0)
        return self.idle_w

    # ---- sampled-power trapezoid, cross-check ----------------------------
    def _power_field_integral(self, t0: float, t1: float) -> tuple[float, float, list[Sample]]:
        with self._lock:
            buf = list(self.buf)
        inside = [s for s in buf if t0 <= s.t <= t1]
        before = [s for s in buf if s.t < t0]
        after = [s for s in buf if s.t > t1]
        pts: list[tuple[float, float]] = []

        def interp(a: Sample, b: Sample, t: float) -> float:
            return a.watts if b.t == a.t else a.watts + (b.watts - a.watts) * (t - a.t) / (b.t - a.t)

        if before and (inside or after):
            pts.append((t0, interp(before[-1], (inside or after)[0], t0)))
        elif inside:
            pts.append((t0, inside[0].watts))
        pts.extend((s.t, s.watts) for s in inside)
        if after and (inside or before):
            pts.append((t1, interp((inside or before)[-1], after[0], t1)))
        elif inside:
            pts.append((t1, inside[-1].watts))
        if len(pts) < 2:
            w = (inside or before or after)[-1].watts if (inside or before or after) else 0.0
            pts = [(t0, w), (t1, w)]
        e = sum(0.5 * (wa + wb) * (tb - ta) for (ta, wa), (tb, wb) in zip(pts, pts[1:]))
        peak = max(w for _, w in pts)
        src = inside or (before[-1:] if before else after[:1])
        return e, peak, src

    def close_window(self, e0: float, t0: float, d0: bool) -> "EnergyReport":
        """End a window opened with read_energy_j(). Hardware counter: one
        more counter read. Sampled power: wait until the sensor filter has
        settled, then take the dynamic energy over [t0, t1 + settle] and add
        idle over [t0, t1]. For a sensor that delays and smooths power but
        conserves its integral, this recovers the window's energy exactly."""
        if self.hw_counter:
            e1, t1, d1 = self.read_energy_j()
            return self.report(e0, t0, e1, t1, d0 or d1)
        t1 = time.monotonic()
        time.sleep(self.settle_s + self.interval_s * 1.2)
        tail_end = t1 + self.settle_s
        with self._lock:
            pts = [(x.t, x.watts) for x in self.buf if t0 <= x.t <= tail_end]
        dyn = sum(0.5 * ((wa - self.idle_w) + (wb - self.idle_w)) * (tb - ta) for (ta, wa), (tb, wb) in zip(pts, pts[1:]))
        r = self.report(0.0, t0, dyn + self.idle_w * (t1 - t0), t1, False)
        r.energy_source = "software_integral_settled"
        return r

    def report(self, e0: float, t0: float, e1: float, t1: float, disturbed: bool) -> EnergyReport:
        wall = max(t1 - t0, 1e-9)
        energy = e1 - e0
        e_pf, peak, src = self._power_field_integral(t0, t1)
        temps = [s.temp_c for s in src]
        clocks = [s.clock_mhz for s in src if s.clock_mhz >= 0]
        mask, thr = 0, False
        for s in src:
            mask |= s.throttle_mask
            thr |= s.throttled
        avg_w = energy / wall
        return EnergyReport(
            energy_j=energy,
            energy_dynamic_j=energy - self.idle_w * wall,
            energy_power_field_j=e_pf,
            energy_resolution_j=self.tick_s * avg_w,
            counter_disturbed=disturbed,
            wall_s=wall,
            avg_w=avg_w,
            peak_w=peak,
            idle_w=self.idle_w,
            samples=len([s for s in src if t0 <= s.t <= t1]),
            temp_start_c=temps[0] if temps else -1,
            temp_end_c=temps[-1] if temps else -1,
            temp_max_c=max(temps) if temps else -1,
            clock_mhz_avg=sum(clocks) / len(clocks) if clocks else -1.0,
            throttled=thr,
            throttle_mask=mask,
            t_start=t0,
            t_end=t1,
            energy_source="counter" if self.hw_counter else "software_integral",
            power_backend=self.backend.name,
            covers=self.backend.covers,
        )


class Measurement:
    """with measure(sampler) as m: ...; m.report

    use_counter=True (standalone call): exact energy via close_window. A
    hardware counter pads short windows to its safe gap; a sampled sensor
    waits out its settle time. Both add latency to the call.
    use_counter=False (call inside an open episode): no counter reads and no
    waiting; energy is the sampled-power trapezoid over the call, an
    estimate. The episode total, closed with close_window, is exact.
    """

    def __init__(self, sampler: PowerSampler, use_counter: bool = True):
        self.sampler = sampler
        self.use_counter = use_counter
        self.report: Optional[EnergyReport] = None
        self.work_s: float = 0.0

    def __enter__(self):
        if not self.use_counter:
            # inside an open episode: the hardware counter must not be touched
            self.e0, self.t0, self.d0 = 0.0, time.monotonic(), False
        else:
            self.e0, self.t0, self.d0 = self.sampler.read_energy_j()
        return self

    def __exit__(self, *exc):
        s = self.sampler
        self.work_s = time.monotonic() - self.t0
        if self.use_counter:
            pad = s.min_gap_s - self.work_s        # hardware counter only; 0 otherwise
            if pad > 0:
                time.sleep(pad)
            self.report = s.close_window(self.e0, self.t0, self.d0)
        else:
            t1 = time.monotonic()
            e_pf, _, _ = s._power_field_integral(self.t0, t1)
            self.report = s.report(0.0, self.t0, e_pf, t1, False)
            self.report.energy_source = "power_field_estimate"
        self.report.work_s = self.work_s
        return False


def measure(sampler: PowerSampler, use_counter: bool = True) -> Measurement:
    return Measurement(sampler, use_counter=use_counter)


if __name__ == "__main__":
    import json
    s = PowerSampler()
    s.start()
    print("device:", s.name, "| backend:", s.backend.name, "| covers:", s.backend.covers, "| interval:", s.interval_s)
    print("idle_w:", round(s.measure_idle(3.0), 2))
    time.sleep(0.3)
    with measure(s) as m:
        time.sleep(2.0)
    print(json.dumps(m.report.as_dict(), indent=1))
    s.stop()
