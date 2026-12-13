"""What a report says about the conditions a run executed under.

Besides the numbers a workload measures, a published report carries the card's ECC mode, what the run executed
inside of (a hypervisor, a container, an MPS daemon), how steady the clock was, how much of the run it spent near
its rating, and how much traffic crossed the PCIe link. These tests pin that each of those is read from the right
place, that a value nobody could read is "N/A" and never a zero, and that nothing names the host.
"""
import re
import subprocess
import types
from pathlib import Path

import pytest

import monitor
import pantheon
from monitor import HardwareMonitor, ecc_state, nvidia_device_specs

ROW_FIELDS = ("Clock Stability (MHz)", "Time Near Rated Clock (%)", "PCIe Tx Avg (MB/s)", "PCIe Rx Avg (MB/s)")


def history(**series):
    """A monitor history in which every series the aggregate reads exists, empty unless given."""
    keys = ("temp_core", "temp_mem", "pwr", "clk_core", "fan_pct", "volts_core", "volts_soc", "pcie_gen",
            "pcie_width", "throttle", "gpu_util", "mem_used", "mem_total", "elapsed")
    return {key: list(series.get(key, [])) for key in keys}


def aggregate(clocks, rated=None, **monitor_state):
    mon = HardwareMonitor("MOCK")
    mon.history = {0: history(clk_core=clocks, elapsed=list(range(len(clocks))))}
    if rated is not None:
        mon.rated_clocks = {0: rated}
    for name, value in monitor_state.items():
        setattr(mon, name, value)
    return mon._aggregate()[0]


# --- ECC mode --------------------------------------------------------------------------------------------------

def test_ecc_state_reads_what_nvml_and_nvidia_smi_say_and_nothing_else():
    assert ecc_state((1, 0)) == "Enabled" and ecc_state((0, 1)) == "Disabled"     # the current state, not the pending one
    assert ecc_state(1) == "Enabled" and ecc_state(0) == "Disabled"
    assert ecc_state("Enabled") == "Enabled" and ecc_state(" disabled ") == "Disabled"
    # A card with no ECC did not turn it off: the answer is "no answer".
    for nothing in (None, "", "[N/A]", "N/A", "Not Supported", (), [], "Pending"):
        assert ecc_state(nothing) is None, nothing


def _nvml(**answers):
    return types.SimpleNamespace(nvmlInit=lambda: None, nvmlShutdown=lambda: None,
                                 nvmlDeviceGetHandleByIndex=lambda index: object(), **answers)


def _refuse(*_args):
    raise RuntimeError("Not Supported")


def test_ecc_mode_is_one_of_the_device_specs_every_report_carries():
    assert "ecc_mode" in monitor.DEVICE_SPEC_KEYS
    assert nvidia_device_specs(0, nvml=_nvml(nvmlDeviceGetEccMode=lambda h: (1, 1)),
                               smi_field=lambda i, f: None)["ecc_mode"] == "Enabled"
    assert nvidia_device_specs(0, nvml=_nvml(nvmlDeviceGetEccMode=lambda h: (0, 0)),
                               smi_field=lambda i, f: None)["ecc_mode"] == "Disabled"


def test_ecc_mode_falls_back_to_nvidia_smi_only_when_nvml_cannot_say():
    asked = []

    def smi(index, field):
        asked.append(field)
        return {"ecc.mode.current": "Enabled"}.get(field)

    assert nvidia_device_specs(0, nvml=_nvml(nvmlDeviceGetEccMode=_refuse), smi_field=smi)["ecc_mode"] == "Enabled"
    assert "ecc.mode.current" in asked
    asked.clear()
    nvidia_device_specs(0, nvml=_nvml(nvmlDeviceGetEccMode=lambda h: (1, 1)), smi_field=smi)
    assert "ecc.mode.current" not in asked                    # NVML answered, so nvidia-smi is not asked


def test_a_card_that_cannot_do_ecc_reads_na_not_disabled():
    # A GeForce: NVML says not supported and nvidia-smi prints "[N/A]", which the reader turns into no answer.
    specs = nvidia_device_specs(0, nvml=_nvml(nvmlDeviceGetEccMode=_refuse), smi_field=lambda i, f: None)
    assert specs["ecc_mode"] == "N/A"
    # Whatever text nvidia-smi gives is normalised the same way as NVML's.
    specs = nvidia_device_specs(0, nvml=_nvml(nvmlDeviceGetEccMode=_refuse),
                                smi_field=lambda i, f: "[N/A]" if f == "ecc.mode.current" else None)
    assert specs["ecc_mode"] == "N/A"


def test_an_amd_card_reports_ecc_mode_as_na_because_no_amd_tool_is_read_for_it(tmp_path):
    specs = pantheon.amd_device_specs({}, 0, None, pci_root=str(tmp_path), drm_root=str(tmp_path))
    assert specs["ecc_mode"] == "N/A"


# --- Clock stability and time near the rated clock -----------------------------------------------------------------

def test_clock_stability_is_the_spread_of_the_graphics_clock_samples():
    stats = aggregate([1000, 1900, 2000, 2000], rated=2000)
    assert stats["clock_stddev"] == 420.6           # population standard deviation of the four samples
    assert stats["time_near_rated_pct"] == 75.0     # 1900, 2000 and 2000 are within 5% of 2000; 1000 is not
    steady = aggregate([1800.0] * 6, rated=1800)
    assert steady["clock_stddev"] == 0.0 and steady["time_near_rated_pct"] == 100.0


def test_a_clock_of_zero_is_not_a_reading():
    stats = aggregate([0, 0, 1500, 1500], rated=1500)
    assert stats["clock_stddev"] == 0.0 and stats["time_near_rated_pct"] == 100.0


def test_one_sample_has_no_spread_and_no_samples_have_nothing():
    one = aggregate([1500], rated=1500)
    assert one["clock_stddev"] == "N/A"             # not a deviation of 0: nothing varied because nothing was compared
    assert one["time_near_rated_pct"] == 100.0
    none = aggregate([], rated=1500)
    assert none["clock_stddev"] == "N/A" and none["time_near_rated_pct"] == "N/A"


@pytest.mark.parametrize("rated", [None, "N/A", 0, -1, True, "1500"])
def test_an_unknown_rated_clock_leaves_the_share_na_rather_than_guessing(rated):
    stats = aggregate([1500, 1500, 1400], rated=rated)
    assert stats["time_near_rated_pct"] == "N/A"
    assert stats["clock_stddev"] != "N/A"           # the spread needs no rating


def test_the_rated_clock_is_per_card():
    mon = HardwareMonitor("MOCK")
    mon.history = {0: history(clk_core=[1000, 1000], elapsed=[0, 1]), 1: history(clk_core=[1000, 1000], elapsed=[0, 1])}
    mon.rated_clocks = {0: 1000, 1: 2000}
    stats = mon._aggregate()
    assert stats[0]["time_near_rated_pct"] == 100.0 and stats[1]["time_near_rated_pct"] == 0.0


def test_clock_statistics_use_the_measurement_window_like_every_other_series():
    mon = HardwareMonitor("MOCK")
    mon.history = {0: history(clk_core=[300, 300, 2000, 2000], elapsed=[0, 5, 10, 15])}   # setup, then the run
    mon.rated_clocks = {0: 2000}
    stats = mon._aggregate(measurement_window_seconds=5)[0]
    assert stats["time_near_rated_pct"] == 100.0 and stats["clock_stddev"] == 0.0


# --- PCIe throughput -----------------------------------------------------------------------------------------------

def test_pcie_throughput_is_the_mean_of_the_samples_in_megabytes_per_second():
    stats = aggregate([1500], pcie_io={0: {"tx": [1000.0, 3000.0], "rx": [0.5, 0.5], "elapsed": [1.0, 2.0]}})
    assert stats["pcie_tx_avg"] == 2000.0 and stats["pcie_rx_avg"] == 0.5


def test_pcie_throughput_is_na_where_nothing_was_read():
    assert aggregate([1500])["pcie_tx_avg"] == "N/A"                                       # no thread, as on AMD or MOCK
    empty = aggregate([1500], pcie_io={0: {"tx": [], "rx": [], "elapsed": []}})
    assert empty["pcie_tx_avg"] == "N/A" and empty["pcie_rx_avg"] == "N/A"


def test_a_real_zero_is_kept_a_missing_reading_is_not():
    stats = aggregate([1500], pcie_io={0: {"tx": [0.0, 0.0], "rx": [], "elapsed": [1.0, 2.0]}})
    assert stats["pcie_tx_avg"] == 0.0 and stats["pcie_rx_avg"] == "N/A"


def test_pcie_throughput_uses_its_own_timestamps_for_the_measurement_window():
    mon = HardwareMonitor("MOCK")
    mon.history = {0: history(clk_core=[1500, 1500], elapsed=[0, 1])}
    mon.pcie_io = {0: {"tx": [900.0, 10.0, 30.0], "rx": [900.0, 1.0, 3.0], "elapsed": [1.0, 9.0, 10.0]}}
    stats = mon._aggregate(measurement_window_seconds=2)[0]       # only the last two seconds of the PCIe series
    assert stats["pcie_tx_avg"] == 20.0 and stats["pcie_rx_avg"] == 2.0


def test_the_pcie_thread_reads_kilobytes_per_second_and_stores_megabytes(monkeypatch):
    seen = []

    def throughput(handle, kind):
        seen.append(kind)
        return 2500 if kind == 0 else 40000        # NVML_PCIE_UTIL_TX_BYTES = 0, RX = 1, in KB/s

    monkeypatch.setattr(monitor, "pynvml", types.SimpleNamespace(
        nvmlDeviceGetHandleByIndex=lambda index: index, nvmlDeviceGetPcieThroughput=throughput))
    mon = HardwareMonitor("MOCK")
    mon.running = True
    mon.pcie_io = {0: {"tx": [], "rx": [], "elapsed": []}}
    monkeypatch.setattr("monitor.time.sleep", lambda _s: setattr(mon, "running", False))
    mon._pcie_loop([0])
    assert mon.pcie_io[0]["tx"] == [2.5] and mon.pcie_io[0]["rx"] == [40.0] and len(mon.pcie_io[0]["elapsed"]) == 1
    assert seen == [0, 1]


def test_a_card_that_refuses_the_query_is_not_asked_again_and_the_thread_ends(monkeypatch):
    asked = []

    def refuse(handle, kind):
        asked.append(kind)
        raise RuntimeError("Not Supported")

    monkeypatch.setattr(monitor, "pynvml", types.SimpleNamespace(
        nvmlDeviceGetHandleByIndex=lambda index: index, nvmlDeviceGetPcieThroughput=refuse))
    mon = HardwareMonitor("MOCK")
    mon.running = True
    mon.pcie_io = {0: {"tx": [], "rx": [], "elapsed": []}}
    slept = []
    monkeypatch.setattr("monitor.time.sleep", slept.append)
    mon._pcie_loop([0])                  # returns by itself: no second tick, no sleeping, nothing to wait for
    assert asked == [0] and slept == []
    assert mon.pcie_io[0]["tx"] == []


def test_only_an_nvml_cuda_monitor_starts_the_pcie_thread(tmp_path, monkeypatch):
    mon = HardwareMonitor("MOCK")
    monkeypatch.setattr("monitor.time.sleep", lambda _s: setattr(mon, "running", False))
    mon.start_collection([0], tmp_path, "t")
    mon.stop_collection()
    assert mon.pcie_thread is None and mon.pcie_io == {0: {"tx": [], "rx": [], "elapsed": []}}


# --- The environment a run executed in -------------------------------------------------------------------------------

def completed(stdout, code=0):
    return types.SimpleNamespace(stdout=stdout, returncode=code)


def test_systemd_detect_virt_names_what_it_found_and_none_is_an_answer():
    found = lambda cmd, **_k: completed("kvm\n")
    assert pantheon.systemd_virt("--vm", run=found, which=lambda n: "/usr/bin/" + n) == "kvm"
    # Bare metal: it prints "none" and exits 1. That is the answer, not a failure.
    bare = lambda cmd, **_k: completed("none\n", 1)
    assert pantheon.systemd_virt("--vm", run=bare, which=lambda n: "/usr/bin/" + n) == "none"


def test_systemd_detect_virt_is_asked_for_the_vm_and_the_container_separately():
    commands = []

    def run(cmd, **_k):
        commands.append(cmd)
        return completed("none\n", 1)

    pantheon.run_environment(virt=lambda flag: pantheon.systemd_virt(flag, run=run, which=lambda n: "/x/" + n),
                             hypervisor=lambda: None, marker=lambda: None, mps=lambda: False)
    assert commands == [["systemd-detect-virt", "--vm"], ["systemd-detect-virt", "--container"]]


def test_no_answer_when_the_tool_is_missing_fails_or_prints_anything_but_a_name():
    present = lambda n: "/usr/bin/" + n
    assert pantheon.systemd_virt("--vm", run=lambda *a, **k: completed(""), which=lambda n: None) is None
    assert pantheon.systemd_virt("--vm", run=lambda *a, **k: completed(""), which=present) is None

    def broken(*_a, **_k):
        raise OSError("exec format error")

    def hangs(*_a, **_k):
        raise subprocess.TimeoutExpired("systemd-detect-virt", 10)

    assert pantheon.systemd_virt("--vm", run=broken, which=present) is None
    assert pantheon.systemd_virt("--vm", run=hangs, which=present) is None
    # Nothing that could name the host or a path gets through as a "name".
    for stray in ("/home/someone/vm", "build-host.example.com:22", "10.0.0.7", "Failed to connect to bus", "x" * 40):
        assert pantheon.systemd_virt("--vm", run=lambda *a, _s=stray, **k: completed(_s), which=present) is None, stray


def test_the_cpu_hypervisor_flag_is_the_fallback_for_the_vm_answer(tmp_path):
    def cpuinfo(text):
        path = tmp_path / "cpuinfo"
        path.write_text(text, encoding="utf-8")
        return str(path)

    assert pantheon.cpuinfo_hypervisor(cpuinfo("model name : X\nflags\t\t: fpu vme hypervisor lahf_lm\n")) is True
    assert pantheon.cpuinfo_hypervisor(cpuinfo("flags : fpu vme sse sse2\n")) is False
    assert pantheon.cpuinfo_hypervisor(cpuinfo("processor : 0\nFeatures : fp asimd evtstrm\n")) is None   # arm64
    assert pantheon.cpuinfo_hypervisor(str(tmp_path / "missing")) is None

    nothing = lambda flag: None
    assert pantheon.run_environment(virt=nothing, hypervisor=lambda: True, marker=lambda: None,
                                    mps=lambda: False)["virtualization"] == "vm"
    assert pantheon.run_environment(virt=nothing, hypervisor=lambda: False, marker=lambda: None,
                                    mps=lambda: False)["virtualization"] == "none"
    assert pantheon.run_environment(virt=nothing, hypervisor=lambda: None, marker=lambda: None,
                                    mps=lambda: False)["virtualization"] == "N/A"
    # systemd's own answer wins over the flag.
    assert pantheon.run_environment(virt=lambda flag: "amazon", hypervisor=lambda: False, marker=lambda: None,
                                    mps=lambda: False)["virtualization"] == "amazon"


def test_the_container_falls_back_to_the_runtime_marker_and_then_to_na(tmp_path):
    docker, podman = tmp_path / "dockerenv", tmp_path / "containerenv"
    assert pantheon.container_marker((str(docker), str(podman))) is None
    podman.write_text("", encoding="utf-8")
    assert pantheon.container_marker((str(docker), str(podman))) == "podman"
    docker.write_text("", encoding="utf-8")
    assert pantheon.container_marker((str(docker), str(podman))) == "docker"
    nothing = lambda flag: None
    assert pantheon.run_environment(virt=nothing, hypervisor=lambda: None, marker=lambda: "docker",
                                    mps=lambda: False)["container"] == "docker"
    assert pantheon.run_environment(virt=nothing, hypervisor=lambda: None, marker=lambda: None,
                                    mps=lambda: False)["container"] == "N/A"
    assert pantheon.run_environment(virt=lambda flag: "none", hypervisor=lambda: None, marker=lambda: "docker",
                                    mps=lambda: False)["container"] == "none"


def test_mps_is_running_when_a_process_of_that_name_exists(tmp_path):
    def process(pid, name):
        directory = tmp_path / str(pid)
        directory.mkdir()
        (directory / "comm").write_text(name + "\n", encoding="utf-8")

    assert pantheon.mps_daemon_running(str(tmp_path)) is False                  # an empty /proc is a readable /proc
    process(101, "python3")
    (tmp_path / "self").mkdir()                                                 # not a process
    (tmp_path / "103").mkdir()                                                  # a process that exited: no comm
    assert pantheon.mps_daemon_running(str(tmp_path)) is False
    process(102, "nvidia-cuda-mps")                                             # the kernel's 15-character name
    assert pantheon.mps_daemon_running(str(tmp_path)) is True
    assert pantheon.mps_daemon_running(str(tmp_path / "nowhere")) is None       # cannot list: unknown, not "no"
    assert pantheon.run_environment(virt=lambda f: "none", hypervisor=lambda: None, marker=lambda: None,
                                    mps=lambda: None)["mps_running"] == "N/A"


def test_the_environment_names_no_host(monkeypatch):
    monkeypatch.setattr(pantheon, "get_gpu_static_info", lambda platform_name=None: [])
    environment = pantheon.get_system_snapshot("MOCK")["environment"]
    assert set(environment) == {"virtualization", "container", "mps_running"}
    assert isinstance(environment["mps_running"], bool) or environment["mps_running"] == "N/A"
    for key in ("virtualization", "container"):
        assert re.fullmatch(r"[a-z][a-z-]{0,31}|N/A", environment[key]), (key, environment[key])


# --- The result row -------------------------------------------------------------------------------------------------

def test_a_row_carries_the_four_fields_and_says_na_where_the_stats_did_not():
    stats = {"clock_stddev": 41.5, "time_near_rated_pct": 80.0, "pcie_tx_avg": 1.2, "pcie_rx_avg": "N/A"}
    row = pantheon.build_result_row("quiet", 0, 1, 1, 1.0, "GB/s", stats)
    assert [row[field] for field in ROW_FIELDS] == [41.5, 80.0, 1.2, "N/A"]
    bare = pantheon.build_result_row("quiet", 0, 1, 1, 1.0, "GB/s", {})
    assert [bare[field] for field in ROW_FIELDS] == ["N/A"] * 4
    failed = pantheon.build_failure_row("quiet", 0, 1, 1, "did not build", "build")
    assert [failed[field] for field in ROW_FIELDS] == ["N/A"] * 4


def test_the_monitor_is_told_each_cards_rated_clock_and_a_workload_row_reports_it(tmp_path, monkeypatch):
    text = Path(pantheon.__file__).read_text(encoding="utf-8")
    assert 'monitor.rated_clocks = {g.get("id"): g.get("max_graphics_clock_mhz") for g in gpu_info}' in text

    executable = tmp_path / "quiet"
    executable.write_text("#!/usr/bin/env python3\nprint('Throughput: 1.0 GB/s')\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setattr(pantheon, "BUILD_DIR", str(tmp_path))
    monkeypatch.setattr(pantheon, "TEST_REGISTRY", {"quiet": {"bin": "quiet", "args": [], "desc": "Quiet"}})
    monkeypatch.setattr(pantheon, "collect_ras_snapshot", lambda *_args: {"sources": {}})

    class Monitor:
        def start_collection(self, *_args):
            pass

        def stop_collection(self):
            return {0: {"clock_stddev": 12.3, "time_near_rated_pct": 96.5, "pcie_tx_avg": 0.0, "pcie_rx_avg": 7.8}}

    rows, _ = pantheon.execute_test("quiet", [0], 1, 1, "MOCK", str(tmp_path), Monitor())
    row = rows[0]
    assert [row[field] for field in ROW_FIELDS] == [12.3, 96.5, 0.0, 7.8]
    assert row["Start Power (W)"] == "N/A"            # the idle baseline is the start state the rows already carry
