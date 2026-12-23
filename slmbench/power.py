"""Power backends for the energy meter. One per device family.

Every backend answers two questions: how much energy has been used so far
(a cumulative counter, in hardware or integrated in software), and what
the device's power, temperature, clock and throttle state are right now.

    NvmlBackend      NVIDIA dGPU / GB10. Hardware energy counter.
                     Calibrated on the DGX Spark; see energy_meter.py.
    JetsonInaBackend Jetson boards. On-board INA3221 rail monitors via
                     hwmon (JetPack 5-7) or iio (JetPack 4), and the INA238
                     on the module input of Jetson Thor. Sampled power,
                     integrated in software. Board input rail preferred.
    PiPmicBackend    Raspberry Pi 5. PMIC ADC via `vcgencmd pmic_read_adc`.
                     Sampled power, integrated in software. Covers the
                     PMIC's output rails only: misses conversion loss and
                     USB peripherals, so it reads low against a wall meter.

The Jetson backend has been verified on an Orin NX (JetPack 6.1). The Pi
backend is written against the documented vcgencmd layout and has NOT yet
been run on real hardware.
"""
from __future__ import annotations

import glob
import os
import re
import subprocess
from dataclasses import dataclass
from typing import Optional


@dataclass
class Reading:
    watts: Optional[float]   # None if this backend has no instantaneous power
    temp_c: int
    clock_mhz: int
    throttled: bool
    throttle_mask: int


class PowerBackend:
    name = "base"
    covers = "unknown"          # what the energy figure includes
    has_hw_counter = False      # True: read_counter_j() is authoritative
    counter_tick_s = 0.0
    counter_min_gap_s = 0.0
    default_interval_s = 0.1
    settle_s = 0.0              # sensor filter settle time; energy arrives this late

    def device_name(self) -> str:
        return self.name

    def read(self) -> Reading:
        raise NotImplementedError

    def read_counter_j(self) -> float:
        raise NotImplementedError


def _read_int(path: str, default: int = -1) -> int:
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return default


def _cpu_mhz() -> int:
    khz = _read_int("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    return khz // 1000 if khz > 0 else -1


def _max_thermal_c() -> int:
    temps = [_read_int(p) for p in glob.glob("/sys/class/thermal/thermal_zone*/temp")]
    temps = [t for t in temps if 0 < t < 150000]
    return max(temps) // 1000 if temps else -1


# ---------------------------------------------------------------- NVML ----
class NvmlBackend(PowerBackend):
    name = "nvml"
    covers = "gpu"
    has_hw_counter = True
    counter_tick_s = 0.1        # GB10, driver 580
    counter_min_gap_s = 0.25    # closer reads drain the GB10 counter
    default_interval_s = 0.1

    def __init__(self, gpu_index: int = 0):
        import pynvml
        self.nv = pynvml
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        self._fields = [pynvml.NVML_FI_DEV_POWER_INSTANT]
        g = lambda n, d: getattr(pynvml, n, d)
        self.bad_mask = (g("nvmlClocksEventReasonSwThermalSlowdown", 0x20) | g("nvmlClocksEventReasonHwThermalSlowdown", 0x40)
                         | g("nvmlClocksEventReasonHwPowerBrakeSlowdown", 0x80) | g("nvmlClocksEventReasonHwSlowdown", 0x8)
                         | g("nvmlClocksEventReasonSwPowerCap", 0x4))

    def device_name(self) -> str:
        return self.nv.nvmlDeviceGetName(self.h)

    def read_counter_j(self) -> float:
        return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1000.0

    def read(self) -> Reading:
        nv, h = self.nv, self.h
        try:
            v = nv.nvmlDeviceGetFieldValues(h, self._fields)[0]
            watts = v.value.uiVal / 1000.0 if v.nvmlReturn == 0 else nv.nvmlDeviceGetPowerUsage(h) / 1000.0
        except nv.NVMLError:
            watts = nv.nvmlDeviceGetPowerUsage(h) / 1000.0
        try:
            temp = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
        except nv.NVMLError:
            temp = -1
        try:
            clk = nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)
        except nv.NVMLError:
            clk = -1
        try:
            mask = nv.nvmlDeviceGetCurrentClocksEventReasons(h)
        except (nv.NVMLError, AttributeError):
            try:
                mask = nv.nvmlDeviceGetCurrentClocksThrottleReasons(h)
            except nv.NVMLError:
                mask = 0
        return Reading(watts, temp, clk, bool(mask & self.bad_mask), mask)

    @staticmethod
    def available() -> bool:
        try:
            import pynvml
            pynvml.nvmlInit()
            pynvml.nvmlDeviceGetHandleByIndex(0)
            return True
        except Exception:
            return False


# -------------------------------------------------------------- Jetson ----
class JetsonInaBackend(PowerBackend):
    """INA3221 rails. Prefers the board input rail (VDD_IN on Orin NX/Nano,
    POM_5V_IN on Nano/TX2); on AGX Orin and IGX, which have no input rail,
    sums the module's three supply rails; on Jetson Thor reads the INA238 on
    the module input (VIN); otherwise sums every rail found."""
    name = "jetson-ina3221"
    default_interval_s = 0.05
    # Orin NX, JetPack 6.1: the driver averages 512 conversions, so a load
    # step takes ~0.9 s (10-90%) and ~1.7 s (to 99%) to show in the reading.
    # Measured 2026-11-29. Lower with `samples` in the hwmon dir (needs root).
    settle_s = 1.7
    INPUT_LABELS = ("VDD_IN", "POM_5V_IN", "VDD_IN_SYS")
    # AGX Orin module: VIN_SYS_5V0 is only the 5 V system branch (VDDQ_VDD2_1V8AO hangs off it);
    # GPU+SoC and CPU+CV come in on their own 12 V rails. The CVB_* rails are the IGX carrier board.
    # On the IGX under load: GPU_SOC 24 W, CPU_CV 2 W, SYS_5V0 14 W (3 Dec 2026).
    MODULE_LABELS = ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0")
    # AGX Thor (JetPack 7, L4T R39.2): the INA3221 has VDD_GPU, VDD_CPU_SOC_MSS and VIN_SYS_5V0 only, and an INA238
    # (hwmon name ina238, label VIN) measures the whole module input. At idle, MAXN, 11 Dec 2026: VIN 21.7 W, the
    # three INA3221 rails 15.1 W. Checked after the Orin sets, so no Orin or IGX changes scope.
    MODULE_INPUT_LABELS = ("VIN",)

    def __init__(self):
        self.rails = self._discover()
        if not self.rails:
            raise RuntimeError("no INA3221 rails found")
        inputs = [r for r in self.rails if r[0] in self.INPUT_LABELS]
        module = [r for r in self.rails if r[0] in self.MODULE_LABELS]
        if inputs:
            self.use, self.covers = inputs[:1], "board-input"
        elif len(module) == len(self.MODULE_LABELS):
            self.use, self.covers = module, "module-input:" + "+".join(r[0] for r in module)
        elif any(r[0] in self.MODULE_INPUT_LABELS and r[1] == "hwmon_power" for r in self.rails):
            self.use = [r for r in self.rails if r[0] in self.MODULE_INPUT_LABELS and r[1] == "hwmon_power"][:1]
            self.covers = "module-input:" + self.use[0][0]
        else:
            self.use, self.covers = self.rails, "sum-of-rails:" + ",".join(r[0] for r in self.rails)
        model = "jetson"
        try:
            with open("/proc/device-tree/model") as f:
                model = f.read().strip("\x00\n ")
        except OSError:
            pass
        self._model = model

    @staticmethod
    def _discover() -> list[tuple[str, str, str, str]]:
        """Returns (label, kind, a, b). kind 'hwmon': a=mV file, b=mA file.
        kind 'hwmon_power': a=uW file (INA238). kind 'iio_power': a=mW file."""
        rails = []
        for hw in glob.glob("/sys/bus/i2c/drivers/ina3221*/*/hwmon/hwmon*") + glob.glob("/sys/class/hwmon/hwmon*"):
            try:
                with open(os.path.join(hw, "name")) as f:
                    chip = f.read().strip()
            except OSError:
                continue
            if chip == "ina238":  # one channel: its own power register, labelled by the device tree
                try:
                    with open(os.path.join(hw, "label")) as f:
                        label = f.read().strip()
                except OSError:
                    label = ""
                pw = os.path.join(hw, "power1_input")
                if label and os.path.exists(pw):
                    rails.append((label, "hwmon_power", pw, ""))
                continue
            if "ina3221" not in chip:
                continue
            for lab in sorted(glob.glob(os.path.join(hw, "in*_label"))):
                n = re.search(r"in(\d+)_label", lab).group(1)
                with open(lab) as f:
                    label = f.read().strip()
                mv, ma = os.path.join(hw, f"in{n}_input"), os.path.join(hw, f"curr{n}_input")
                if os.path.exists(mv) and os.path.exists(ma) and label and "sum" not in label.lower():
                    rails.append((label, "hwmon", mv, ma))
        if not rails:   # JetPack 4 iio layout
            for dev in glob.glob("/sys/bus/i2c/drivers/ina3221x/*/iio:device*"):
                for p in sorted(glob.glob(os.path.join(dev, "in_power*_input"))):
                    n = re.search(r"in_power(\d+)_input", p).group(1)
                    try:
                        with open(os.path.join(dev, f"rail_name_{n}")) as f:
                            label = f.read().strip()
                    except OSError:
                        label = f"rail{n}"
                    rails.append((label, "iio_power", p, ""))
        seen, out = set(), []
        for r in rails:  # both globs reach the same hwmon dirs, by different paths
            key = os.path.realpath(r[2])
            if key not in seen:
                seen.add(key); out.append(r)
        return out

    def device_name(self) -> str:
        return self._model

    def read(self) -> Reading:
        w = 0.0
        for label, kind, a, b in self.use:
            if kind == "hwmon":
                w += _read_int(a, 0) * _read_int(b, 0) / 1e6
            elif kind == "hwmon_power":
                w += _read_int(a, 0) / 1e6
            else:
                w += _read_int(a, 0) / 1000.0
        return Reading(w, _max_thermal_c(), _cpu_mhz(), False, 0)

    @staticmethod
    def available() -> bool:
        return os.path.exists("/etc/nv_tegra_release") and bool(JetsonInaBackend._discover())


# ------------------------------------------------------------------ Pi ----
class PiPmicBackend(PowerBackend):
    """Raspberry Pi 5 PMIC. Power = sum over rails of current x voltage."""
    name = "pi5-pmic"
    covers = "pmic-output-rails"
    default_interval_s = 0.2     # each vcgencmd call costs ~10-30 ms
    settle_s = 0.4               # unmeasured placeholder: two sampling intervals
    _LINE = re.compile(r"^\s*(\S+)_([AV])\s+(?:current|volt)\(\d+\)=([0-9.]+)[AV]\s*$")

    def __init__(self):
        self.vc = self._vcgencmd()
        if not self.vc:
            raise RuntimeError("vcgencmd not found")
        if self.read().watts is None:
            raise RuntimeError("vcgencmd pmic_read_adc returned no rails (not a Pi 5?)")
        try:
            with open("/proc/device-tree/model") as f:
                self._model = f.read().strip("\x00\n ")
        except OSError:
            self._model = "raspberry-pi"

    @staticmethod
    def _vcgencmd() -> Optional[str]:
        for p in ("/usr/bin/vcgencmd", "/opt/vc/bin/vcgencmd", "/usr/local/bin/vcgencmd"):
            if os.access(p, os.X_OK):
                return p
        return None

    def device_name(self) -> str:
        return self._model

    def _vc(self, *args) -> str:
        try:
            return subprocess.run([self.vc, *args], capture_output=True, text=True, timeout=1.0).stdout
        except (OSError, subprocess.TimeoutExpired):
            return ""

    def read(self) -> Reading:
        amps, volts = {}, {}
        for line in self._vc("pmic_read_adc").splitlines():
            m = self._LINE.match(line)
            if m:
                (amps if m.group(2) == "A" else volts)[m.group(1)] = float(m.group(3))
        common = amps.keys() & volts.keys()
        watts = sum(amps[k] * volts[k] for k in common) if common else None
        mask = 0
        m = re.search(r"0x([0-9a-fA-F]+)", self._vc("get_throttled"))
        if m:
            mask = int(m.group(1), 16)
        # bits 1-3: arm freq capped, currently throttled, soft temp limit
        return Reading(watts, _max_thermal_c(), _cpu_mhz(), bool(mask & 0xE), mask)

    @staticmethod
    def available() -> bool:
        vc = PiPmicBackend._vcgencmd()
        if not vc:
            return False
        try:
            out = subprocess.run([vc, "pmic_read_adc"], capture_output=True, text=True, timeout=1.0).stdout
        except (OSError, subprocess.TimeoutExpired):
            return False
        return "current(" in out


def detect(prefer: Optional[str] = None) -> PowerBackend:
    """Pick a backend. `prefer` (or $SLMBENCH_POWER_BACKEND) is one of
    nvml, jetson, pi; otherwise the first available in that order. Jetson
    is checked before NVML because some L4T builds ship a partial NVML."""
    prefer = prefer or os.environ.get("SLMBENCH_POWER_BACKEND")
    table = {"jetson": JetsonInaBackend, "nvml": NvmlBackend, "pi": PiPmicBackend}
    if prefer:
        return table[prefer]()
    for cls in (JetsonInaBackend, NvmlBackend, PiPmicBackend):
        if cls.available():
            return cls()
    raise RuntimeError("no power backend available on this device")
