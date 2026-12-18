"""What the Jetson backend's total covers, on fake sysfs trees of each board layout.

Rail names and the Thor INA238 layout are as read on the boards (Dec 2026).
Run with: python -m pytest tests
"""
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from energy import EnergyMeter, JetsonBackend  # noqa: E402


def ina3221(sysfs, chip, rails):
    """One INA3221 hwmon directory; rails as (label, watts) at 10 V."""
    d = sysfs / "bus/i2c/drivers/ina3221" / chip / "hwmon/hwmon1"
    d.mkdir(parents=True)
    for n, (label, watts) in enumerate(rails, start=1):
        (d / f"in{n}_label").write_text(label + "\n")
        (d / f"in{n}_input").write_text("10000\n")                 # mV
        (d / f"curr{n}_input").write_text(f"{watts * 100:.0f}\n")  # mA
    (d / "in7_label").write_text("sum of shunt voltages\n")      # not a rail
    (d / "in7_input").write_text("0\n")


def ina238(sysfs, label, watts, n=5):
    d = sysfs / "class/hwmon" / f"hwmon{n}"
    d.mkdir(parents=True)
    (d / "name").write_text("ina238\n")
    (d / "label").write_text(label + "\n")
    (d / "power1_input").write_text(f"{watts * 1e6:.0f}\n")        # uW


def total(sysfs):
    b = JetsonBackend(sysfs=str(sysfs))
    return b, b.total_power_w(b.rails())


def test_orin_nx_uses_the_input_rail(tmp_path):
    ina3221(tmp_path, "1-0040", [("VDD_IN", 12.0), ("VDD_CPU_GPU_CV", 5.0), ("VDD_SOC", 2.0)])
    b, w = total(tmp_path)
    assert b.scope == "VDD_IN" and w == pytest.approx(12.0)


def test_agx_orin_sums_the_three_module_rails(tmp_path):
    ina3221(tmp_path, "1-0040", [("VDD_GPU_SOC", 11.4), ("VDD_CPU_CV", 1.1), ("VIN_SYS_5V0", 7.7)])
    ina3221(tmp_path, "1-0041", [("VDDQ_VDD2_1V8AO", 2.3)])     # fed from VIN_SYS_5V0
    b, w = total(tmp_path)
    assert b.scope == "module: VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0"
    assert w == pytest.approx(11.4 + 1.1 + 7.7)


def test_igx_leaves_out_the_carrier_board(tmp_path):
    ina3221(tmp_path, "1-0040", [("VDD_GPU_SOC", 25.6), ("VDD_CPU_CV", 8.0), ("VIN_SYS_5V0", 15.3)])
    ina3221(tmp_path, "1-0041", [("VDDQ_VDD2_1V8AO", 5.6)])
    ina3221(tmp_path, "2-0040", [("CVB_ATX_12V", 12.1), ("CVB_ATX_3V3", 1.6), ("CVB_ATX_5V", 23.1)])
    b, w = total(tmp_path)
    assert w == pytest.approx(25.6 + 8.0 + 15.3)
    assert set(b.rails()) >= {"CVB_ATX_12V", "VDDQ_VDD2_1V8AO"}   # still reported per rail


def test_thor_reads_the_module_input(tmp_path):
    ina3221(tmp_path, "1-0040", [("VDD_GPU", 2.4), ("VDD_CPU_SOC_MSS", 6.7), ("VIN_SYS_5V0", 6.0)])
    ina238(tmp_path, "VIN", 23.2)
    ina238(tmp_path, "OTHER", 99.0, n=6)                          # an INA238 not on the module input
    b, w = total(tmp_path)
    assert b.scope == "module input: VIN" and w == pytest.approx(23.2)
    assert "OTHER" not in b.rails()


def test_nano_iio_layout_uses_the_input_rail(tmp_path):
    d = tmp_path / "bus/i2c/drivers/ina3221x/6-0040/iio:device0"
    d.mkdir(parents=True)
    for n, (label, mw) in enumerate([("POM_5V_IN", 4000), ("POM_5V_GPU", 900), ("POM_5V_CPU", 1200)]):
        (d / f"rail_name_{n}").write_text(label + "\n")
        (d / f"in_power{n}_input").write_text(f"{mw}\n")
    b, w = total(tmp_path)
    assert b.scope == "POM_5V_IN" and w == pytest.approx(4.0)


def test_unknown_layout_sums_every_rail(tmp_path):
    ina3221(tmp_path, "1-0040", [("GPU", 3.0), ("CPU", 2.0), ("SOC", 1.0)])
    b, w = total(tmp_path)
    assert b.scope == "sum of GPU, CPU, SOC" and w == pytest.approx(6.0)


def test_meter_integrates_only_the_covered_rails(tmp_path):
    ina3221(tmp_path, "1-0040", [("VDD_GPU_SOC", 10.0), ("VDD_CPU_CV", 2.0), ("VIN_SYS_5V0", 8.0)])
    ina3221(tmp_path, "1-0041", [("VDDQ_VDD2_1V8AO", 3.0)])
    meter = EnergyMeter(backend=JetsonBackend(sysfs=str(tmp_path)), interval=0.01)
    with meter:
        time.sleep(0.2)
    r = meter.report()
    assert r["avg_power_w"] == pytest.approx(20.0, rel=0.02)          # the first sample lands just after the start
    assert r["rail_energy_j"]["VDDQ_VDD2_1V8AO"] == pytest.approx(3.0 * r["duration_s"], rel=0.02)


def test_no_sensors_is_an_error(tmp_path):
    with pytest.raises(RuntimeError):
        JetsonBackend(sysfs=str(tmp_path))
