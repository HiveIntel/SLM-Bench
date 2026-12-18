"""Energy measurement on NVIDIA GPUs and edge devices, without extra dependencies.

Backends (picked automatically):
  nvml    - DGX Spark and other NVML GPUs. Reads the hardware energy counter
            (nvmlDeviceGetTotalEnergyConsumption). Covers the GPU only: CPU,
            memory and the rest of the system are not included. NVML reports
            the whole device, so other processes on the same GPU are counted too.
  jetson  - Jetson boards: the INA3221 rail monitors (hwmon on JetPack 5-7, iio
            on the original Nano / TX2) and, on Jetson Thor, the INA238 on the
            module input. There is no energy counter, so power is sampled and
            integrated. What the total covers, in order of preference:
              - the input rail (VDD_IN / POM_5V_IN): Orin NX / Nano, Xavier NX,
                Nano, TX2;
              - the module's three supply rails (VDD_GPU_SOC + VDD_CPU_CV +
                VIN_SYS_5V0): AGX Orin and IGX Orin, which have no input rail;
              - the module input (VIN, on the INA238): Jetson Thor;
              - otherwise every rail, summed.

Usage:
    meter = EnergyMeter()            # or EnergyMeter.create(), None if unsupported
    idle_w = meter.idle_power(10)
    with meter:
        run_workload()
    print(phase_metrics(meter.report(), idle_w, tokens))
"""
import ctypes
import glob
import logging
import os
import threading
import time
from typing import Dict, Optional

TOTAL_RAILS = ("VDD_IN", "POM_5V_IN")
# AGX Orin / IGX Orin modules have no input rail: GPU+SoC and CPU+CV come in on
# their own rails and the rest on the 5 V system rail. VDDQ_VDD2_1V8AO is fed
# from VIN_SYS_5V0, and the IGX's CVB_* rails measure its carrier board, so
# summing every rail counts power twice: +11 % on an AGX Orin 64GB and +87 % on
# an IGX Orin under load (Dec 2026).
MODULE_RAILS = ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0")
# Jetson Thor (JetPack 7): the INA3221 has only VDD_GPU, VDD_CPU_SOC_MSS and
# VIN_SYS_5V0, which miss about a third of the module (15.0 W against 23.2 W
# under load, Dec 2026). An INA238 labelled VIN measures the whole module input.
MODULE_INPUT_RAILS = ("VIN",)
# Reading the NVML energy counter more often than this makes it undercount
# (measured on GB10: -13 % when polled every 100 ms, -40 % every 20 ms)
COUNTER_MIN_GAP_S = 0.25


def _read(path: str) -> float:
    with open(path) as f:
        return float(f.read())


def _text(path: str) -> str:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


class NvmlBackend:
    name = "nvml"

    def __init__(self, index: int = 0):
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        if self.lib.nvmlInit_v2() != 0:
            raise RuntimeError("nvmlInit failed")
        self.handle = ctypes.c_void_p()
        if self.lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self.handle)) != 0:
            raise RuntimeError(f"no NVML device {index}")
        if self.energy_counter_j() is None:
            raise RuntimeError("NVML energy counter not supported")
        self.scope = "GPU"
        # nvidia-smi documents NVML power as accurate to within +/- 5 W
        self.power_uncertainty_w, self.power_uncertainty_rel = 5.0, 0.0

    def rails(self) -> Dict[str, float]:
        mw = ctypes.c_uint()
        self.lib.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(mw))
        return {"GPU": mw.value / 1000.0}

    def energy_counter_j(self) -> Optional[float]:
        mj = ctypes.c_ulonglong()
        if self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, ctypes.byref(mj)) != 0:
            return None
        return mj.value / 1000.0


class JetsonBackend:
    name = "jetson"

    def __init__(self, sysfs: str = "/sys"):
        self.sensors = []  # (label, reader returning watts)
        # Orin / Xavier / Thor, JetPack 5-7: hwmon reports mV and mA per channel
        for label_file in sorted(glob.glob(f"{sysfs}/bus/i2c/drivers/ina3221/*/hwmon/hwmon*/in*_label")):
            folder = os.path.dirname(label_file)
            channel = os.path.basename(label_file)[2:-len("_label")]
            volts, amps = f"{folder}/in{channel}_input", f"{folder}/curr{channel}_input"
            label = open(label_file).read().strip()
            # Channel 7 is the "sum of shunt voltages", not a rail
            if os.path.exists(amps) and not label.lower().startswith("sum"):
                self.sensors.append((label, lambda v=volts, a=amps: _read(v) * _read(a) / 1e6))
        # Thor, JetPack 7: the INA238 on the module input has its own power register (uW)
        for folder in sorted(glob.glob(f"{sysfs}/class/hwmon/hwmon*")):
            power = f"{folder}/power1_input"
            if (_text(f"{folder}/name") == "ina238" and os.path.exists(power)
                    and _text(f"{folder}/label") in MODULE_INPUT_RAILS):
                self.sensors.append((_text(f"{folder}/label"), lambda p=power: _read(p) / 1e6))
        # Original Nano / TX1 / TX2, JetPack 4: iio reports mW per rail
        for power_file in sorted(glob.glob(f"{sysfs}/bus/i2c/drivers/ina3221x/*/iio:device*/in_power*_input")):
            n = power_file.rsplit("in_power", 1)[1].split("_")[0]
            label = open(f"{os.path.dirname(power_file)}/rail_name_{n}").read().strip()
            self.sensors.append((label, lambda p=power_file: _read(p) / 1000.0))
        if not self.sensors:
            raise RuntimeError("no ina3221 sensors found")
        labels = [label for label, _ in self.sensors]
        inputs = [r for r in TOTAL_RAILS if r in labels][:1]
        module_input = [r for r in MODULE_INPUT_RAILS if r in labels][:1]
        if inputs:
            self.total_rails, self.scope = inputs, inputs[0]
        elif all(r in labels for r in MODULE_RAILS):
            self.total_rails, self.scope = list(MODULE_RAILS), "module: " + " + ".join(MODULE_RAILS)
        elif module_input:
            self.total_rails, self.scope = module_input, "module input: " + module_input[0]
        else:
            self.total_rails, self.scope = None, "sum of " + ", ".join(labels)
        # No published end-to-end accuracy for the module sensors; assume +/- 5 %
        self.power_uncertainty_w, self.power_uncertainty_rel = 0.0, 0.05

    def rails(self) -> Dict[str, float]:
        return {label: read() for label, read in self.sensors}

    def total_power_w(self, rails: Dict[str, float]) -> float:
        """The rails the scope covers, summed (power or energy alike)."""
        return sum(rails[r] for r in self.total_rails) if self.total_rails else sum(rails.values())

    def energy_counter_j(self) -> Optional[float]:
        return None


class EnergyMeter:
    """Context manager measuring energy over a block of code.

    Uses the hardware energy counter when the backend has one. Otherwise it
    integrates sampled power, which lags load changes by about the sensor's
    averaging window, so keep measured blocks several seconds long.
    """

    def __init__(self, backend=None, interval: float = 0.05):
        self.backend = backend or (
            JetsonBackend() if glob.glob("/sys/bus/i2c/drivers/ina3221*") else NvmlBackend()
        )
        self.interval = interval
        self.samples = []
        self._last_read = None  # (perf time, unix time, counter J) of the last counter read

    @classmethod
    def create(cls, **kwargs) -> Optional["EnergyMeter"]:
        try:
            return cls(**kwargs)
        except Exception as e:
            logging.warning(f"Energy measurement disabled: {e}")
            return None

    def _sample_loop(self):
        while not self._stop.is_set():
            self.samples.append((time.perf_counter(), self.backend.rails()))
            self._stop.wait(self.interval)

    def _read_counter(self, reuse_recent: bool):
        """Read the energy counter at a window edge: (perf time, unix time, J).

        Back-to-back windows (idle -> train -> eval) would read the counter
        twice within milliseconds. A window starting right after another
        reuses that window's end read, so nothing goes uncounted; a window
        ending too soon waits out the gap (idle time the baseline removes).
        """
        last = self._last_read
        gap = time.perf_counter() - last[0] if last else float("inf")
        if gap < COUNTER_MIN_GAP_S:
            if reuse_recent:
                return last
            time.sleep(COUNTER_MIN_GAP_S - gap)
        read = (time.perf_counter(), time.time(), self.backend.energy_counter_j())
        if read[2] is not None:
            self._last_read = read
        return read

    def __enter__(self):
        self.samples = []
        self._stop = threading.Event()
        # Unix time is kept to look up grid carbon intensity
        self.t_start, self.unix_start, self.counter_start = self._read_counter(reuse_recent=True)
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.t_end, _, self.counter_end = self._read_counter(reuse_recent=False)
        self._stop.set()
        self._thread.join()
        self.samples.append((self.t_end, self.backend.rails()))

    def rail_energy_j(self) -> Dict[str, float]:
        # Trapezoidal integration of sampled power per rail
        energy = {}
        for (ta, pa), (tb, pb) in zip(self.samples, self.samples[1:]):
            for rail in pa:
                energy[rail] = energy.get(rail, 0.0) + (pa[rail] + pb[rail]) / 2 * (tb - ta)
        return energy

    def report(self) -> Dict:
        duration = self.t_end - self.t_start
        rails = self.rail_energy_j()
        if self.counter_start is not None and self.counter_end is not None:
            total = self.counter_end - self.counter_start
        elif hasattr(self.backend, "total_power_w"):
            total = self.backend.total_power_w(rails)
        else:
            total = sum(rails.values())
        return {
            "backend": self.backend.name,
            "scope": self.backend.scope,
            "power_uncertainty_w": self.backend.power_uncertainty_w,
            "power_uncertainty_rel": self.backend.power_uncertainty_rel,
            "start_unix": self.unix_start,
            "end_unix": self.unix_start + duration,
            "duration_s": duration,
            "samples": len(self.samples),
            "total_energy_j": total,
            "avg_power_w": total / duration if duration > 0 else None,
            "rail_energy_j": rails,
        }

    def idle_power(self, seconds: float) -> float:
        """Average power while nothing runs in this process (the idle baseline)."""
        with self:
            time.sleep(seconds)
        return self.report()["avg_power_w"]


def phase_metrics(report: Dict, idle_power_w: Optional[float], tokens: Optional[int]) -> Dict:
    """Energy for one phase, with the idle baseline subtracted (net_*)."""
    duration = report["duration_s"]
    metrics = dict(report, tokens=tokens)
    if idle_power_w is not None:
        net = report["total_energy_j"] - idle_power_w * duration
        metrics["net_energy_j"] = net
        metrics["net_avg_power_w"] = net / duration if duration > 0 else None
        metrics["net_j_per_token"] = net / tokens if tokens else None
    metrics["total_j_per_token"] = report["total_energy_j"] / tokens if tokens else None
    return metrics


def _duty_cycle_load(fraction: float, stop: threading.Event, n: int = 4096):
    # Busy for `fraction` of every 100 ms, so the GPU sits at a steady partial load
    import torch

    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a)
    while not stop.is_set():
        busy_until = time.perf_counter() + 0.1 * fraction
        while time.perf_counter() < busy_until:
            a @ b
            torch.cuda.synchronize()
        stop.wait(0.1 * (1 - fraction))


def calibrate(levels=(0.0, 0.33, 0.66, 1.0), settle_s: float = 20.0, measure_s: float = 60.0):
    """Fit wall power = offset + factor x sensor power, against a wall-plug meter.

    Runs a GPU load at each level, measures sensor power, and asks for the
    wall-meter reading. Prints the --scope-* flags for train.py.
    """
    meter = EnergyMeter()
    points = []
    for level in levels:
        stop = threading.Event()
        load = None
        if level > 0:
            load = threading.Thread(target=_duty_cycle_load, args=(level, stop), daemon=True)
            load.start()
        print(f"Load {level:.0%}: settling {settle_s:g}s, then measuring {measure_s:g}s ...", flush=True)
        time.sleep(settle_s)
        with meter:
            time.sleep(measure_s)
        sensor_w = meter.report()["avg_power_w"]
        wall_w = float(input(f"  sensor {sensor_w:.1f} W. Wall-meter reading now (W): "))
        stop.set()
        if load:
            load.join()
        points.append((sensor_w, wall_w))

    n = len(points)
    mean_s = sum(s for s, _ in points) / n
    mean_w = sum(w for _, w in points) / n
    var_s = sum((s - mean_s) ** 2 for s, _ in points)
    factor = sum((s - mean_s) * (w - mean_w) for s, w in points) / var_s
    offset = mean_w - factor * mean_s
    worst = max(abs(offset + factor * s - w) / w for s, w in points)
    print(f"\nwall = {offset:.1f} W + {factor:.3f} x sensor; worst fit error {worst:.1%}")
    print(f"--scope-factor {factor:.3f} --scope-offset-w {offset:.1f} "
          f"--scope-uncertainty {max(worst, 0.02):.2f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Energy meter utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("probe", help="Show the detected backend and current power")
    cal = sub.add_parser("calibrate", help="Fit sensor power to a wall-plug power meter")
    cal.add_argument("--settle-seconds", type=float, default=20.0)
    cal.add_argument("--measure-seconds", type=float, default=60.0)
    args = parser.parse_args()
    if args.command == "probe":
        m = EnergyMeter()
        rails = m.backend.rails()
        total = m.backend.total_power_w(rails) if hasattr(m.backend, "total_power_w") else sum(rails.values())
        print(f"{m.backend.name}, scope {m.backend.scope}: {total:.2f} W")
        for label, w in rails.items():
            print(f"  {label:20s} {w:8.2f} W")
    else:
        calibrate(settle_s=args.settle_seconds, measure_s=args.measure_seconds)
