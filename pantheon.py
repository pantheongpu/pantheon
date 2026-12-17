import argparse
import io
import math
import signal
import subprocess
import time
import os
import sys
import glob
import sqlite3
import threading
import datetime
import json
import platform
import shutil
import hashlib
import shlex
import re
import tempfile
import statistics
import pandas as pd
import numpy as np
import atexit
import builtins
import html
import ctypes
import importlib.util
import uuid
try:
    import fcntl
except ImportError:  # not Linux; the memory-vendor probe is Linux-only
    fcntl = None
from monitor import (HardwareMonitor, DEVICE_SPEC_KEYS, PCIE_GENERATIONS, amd_device_dir, nvidia_device_specs,
                     SYSFS_DRM_ROOT, SYSFS_PCI_ROOT, numa_node_of, _sysfs_number, _sysfs_text)

try:
    import pynvml
except ImportError:
    pynvml = None

class NumpyEncoder(json.JSONEncoder):
    """ Special json encoder for numpy types """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

# Try to import psutil, warn if missing
try:
    import psutil
except ImportError:
    print("[PANTHEON] Warning: 'psutil' module not found. System info will be limited.")
    print("           Install it via: pip3 install psutil")
    psutil = None

# --- GLOBAL PROCESS TRACKER (For Cleanup) ---
ACTIVE_PROCS = []

# Seconds a process gets to exit after SIGTERM before its group is killed outright. A profiler gets longer: Nsight Compute locks the
# GPU clocks to base for the counter pass and unlocks them as it exits, which a SIGKILL never lets it do.
PROCESS_STOP_GRACE_S = 5
PROFILER_STOP_GRACE_S = 20


def terminate_process_tree(proc, grace=None):
    """Stop a launched process and everything it spawned.

    Under --profile the launched process is the profiler (ncu, nsys, rocprofv3)
    and the GPU workload is its child. Killing only the profiler orphans the
    workload, which keeps saturating the GPU with nothing watching it.
    Each process is started in its own session, so the whole group can go at
    once.

    The group gets SIGTERM first and `grace` seconds (the process's own
    `stop_grace`, set at launch, when not given) to exit, so a profiler can
    undo what it changed on the GPU; whatever is left is then killed.
    """
    if proc is None or proc.poll() is not None:
        return
    if grace is None:
        grace = getattr(proc, "stop_grace", PROCESS_STOP_GRACE_S)
    try:
        pgid = os.getpgid(proc.pid)
    except (ProcessLookupError, PermissionError, OSError):
        pgid = None

    def send(sig):
        try:
            if pgid is not None:
                os.killpg(pgid, sig)
            elif sig == signal.SIGKILL:
                proc.kill()
            else:
                proc.terminate()
        except (ProcessLookupError, PermissionError, OSError):
            # Already gone, or no group to signal: fall back to the direct child.
            if sig == signal.SIGKILL:
                try:
                    proc.kill()
                except OSError:
                    pass

    if grace and grace > 0:
        send(signal.SIGTERM)
        deadline = time.time() + grace
        while proc.poll() is None and time.time() < deadline:
            time.sleep(0.1)
    # The leader may be gone while a child still holds the GPU.
    send(signal.SIGKILL)
    try:
        proc.wait(timeout=10)
    except Exception:
        pass


def cleanup_zombies():
    """Kill any hanging subprocesses on exit."""
    global ACTIVE_PROCS
    for p in ACTIVE_PROCS:
        if p.poll() is None:  # If still running
            try:
                terminate_process_tree(p)
                tprint(f"[CLEANUP] Killed zombie process PID {p.pid}")
            except:
                pass

# Register immediately so it catches early crashes
atexit.register(cleanup_zombies)


def handle_termination_signal(signum, _frame=None):
    """Stop the workloads, then exit with the conventional 128+signal status.

    Python's default for SIGTERM and SIGHUP is to die without running atexit,
    and the workloads run in sessions of their own, so a scheduler, a
    container runtime or a dropped ssh connection used to leave them loading
    the GPU with nothing watching.
    """
    cleanup_zombies()
    raise SystemExit(128 + int(signum))


def install_termination_handlers():
    """Route SIGTERM and SIGHUP through handle_termination_signal.

    Only the main thread may install a handler. Returns the signals handled.
    """
    if threading.current_thread() is not threading.main_thread():
        return []
    installed = []
    for name in ("SIGTERM", "SIGHUP"):
        signum = getattr(signal, name, None)
        if signum is None:
            continue
        try:
            signal.signal(signum, handle_termination_signal)
            installed.append(signum)
        except (ValueError, OSError):
            pass
    return installed

def is_frozen_app():
    return getattr(sys, 'frozen', False) and hasattr(sys, '_MEIPASS')


def is_packaged_app():
    return is_frozen_app() or "__compiled__" in globals()


# --- Configuration ---
if is_frozen_app():
    BASE_DIR = sys._MEIPASS
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SOURCE_BUILD_DIR = os.path.join(BASE_DIR, "build")
BUILD_DIR = SOURCE_BUILD_DIR
KERNEL_DIR = os.path.join(BASE_DIR, "kernels")
RESULTS_BASE_DIR = "results"
DATABASE_DIR = "database"
BUILD_CACHE_FILE = os.path.join(BUILD_DIR, ".pantheon_build_cache.json")
INSTALL_PREFIX = os.environ.get("PANTHEON_INSTALL_PREFIX", "/opt/pantheongpu")
DEFAULT_CUDA_PROFILE_METRICS = [
    # Whole-SM pressure and occupancy
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__inst_executed.sum",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__warps_active.avg.per_cycle_active",
    "sm__ctas_active.avg.pct_of_peak_sustained_active",
    "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__cycles_elapsed.avg",
    "gpu__time_duration.sum",
    # Pipeline mix
    "sm__inst_executed_pipe_fma.sum",
    "sm__inst_executed_pipe_fp64.sum",
    "sm__inst_executed_pipe_tensor.sum",
    "sm__inst_executed_pipe_fp16.sum",
    "sm__inst_executed_pipe_adu.sum",
    "sm__inst_executed_pipe_alu.sum",
    "sm__inst_executed_pipe_cbu.sum",
    "sm__inst_executed_pipe_lsu.sum",
    "sm__inst_executed_pipe_tex.sum",
    "sm__inst_executed_pipe_uniform.sum",
    "sm__inst_executed_pipe_xu.sum",
    "sm__inst_executed_pipe_ipa.sum",
    # Instruction efficiency and memory-operation mix
    "smsp__thread_inst_executed_per_inst_executed.ratio",
    "sm__sass_average_branch_targets_threads_uniform.pct",
    "smsp__inst_executed_op_global_ld.sum",
    "smsp__inst_executed_op_global_st.sum",
    "smsp__inst_executed_op_shared_ld.sum",
    "smsp__inst_executed_op_shared_st.sum",
    "smsp__inst_executed_op_local_ld.sum",
    "smsp__inst_executed_op_local_st.sum",
    # Memory/cache fabric pressure
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "dram__bytes_read.sum.per_second",
    "dram__bytes_write.sum.per_second",
    "dram__bytes.sum.per_second",
    "dram__sectors_read.sum",
    "dram__sectors_write.sum",
    "dram__cycles_active.avg.pct_of_peak_sustained_elapsed",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sectors.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sectors_op_read.sum",
    "lts__t_sectors_op_write.sum",
    "lts__t_sectors_op_atom.sum",
    "lts__t_sector_hit_rate.pct",
    "lts__t_requests_op_read.sum",
    "lts__t_requests_op_write.sum",
    "lts__t_requests_op_atom.sum",
    "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct",
    "smsp__sass_average_data_bytes_per_sector_mem_local_op_ld.pct",
    "smsp__sass_average_data_bytes_per_sector_mem_local_op_st.pct",
    "smsp__sass_average_data_bytes_per_wavefront_mem_shared_op_ld.pct",
    "smsp__sass_average_data_bytes_per_wavefront_mem_shared_op_st.pct",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    # Scheduler and stall signals
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "smsp__warps_eligible.avg.per_cycle_active",
    "smsp__warps_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warps_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warps_issue_stalled_mio_throttle_per_warp_active.pct",
    "smsp__warps_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "smsp__warps_issue_stalled_not_selected_per_warp_active.pct",
    "smsp__warps_issue_stalled_no_instruction_per_warp_active.pct",
    "smsp__warps_issue_stalled_wait_per_warp_active.pct",
    "smsp__warps_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warps_issue_stalled_branch_resolving.avg.per_cycle_active",
    "smsp__warps_issue_stalled_dispatch_stall.avg.per_cycle_active",
    "smsp__warps_issue_stalled_drain.avg.per_cycle_active",
    "smsp__warps_issue_stalled_imc_miss.avg.per_cycle_active",
    "smsp__warps_issue_stalled_lg_throttle.avg.per_cycle_active",
    "smsp__warps_issue_stalled_membar.avg.per_cycle_active",
    "smsp__warps_issue_stalled_misc.avg.per_cycle_active",
    "smsp__warps_issue_stalled_sleeping.avg.per_cycle_active",
    "smsp__warps_issue_stalled_tex_throttle.avg.per_cycle_active",
    # Copy/PCIe/NVLink-facing traffic when workloads exercise host or peer paths
    "pcie__read_bytes.sum",
    "pcie__write_bytes.sum",
    "pcie__read_bytes.sum.per_second",
    "pcie__write_bytes.sum.per_second",
    "nvlink__rx_data.sum",
    "nvlink__tx_data.sum",
]
DEFAULT_HIP_PROFILE_METRICS = [
    # Whole-GPU/SIMD activity
    "GRBM_COUNT",
    "GRBM_GUI_ACTIVE",
    "SQ_WAVES",
    "SQ_BUSY_CYCLES",
    "SQ_ACTIVE_INST_ANY",
    # Instruction mix
    "SQ_INSTS_VALU",
    "SQ_INSTS_SALU",
    "SQ_INSTS_VMEM",
    "SQ_INSTS_SMEM",
    "SQ_INSTS_FLAT",
    "SQ_INSTS_LDS",
    "SQ_INSTS_MFMA",
    "SQ_INSTS_BRANCH",
    "SQ_INSTS_GDS",
    "SQ_INSTS_EXP_GDS",
    "SQ_INSTS_VOPD",
    "SQ_INSTS_VOPC",
    "SQ_INSTS_VOP1",
    "SQ_INSTS_VOP2",
    "SQ_INSTS_VOP3",
    "SQ_INSTS_VINTRP",
    "SQ_INSTS_BARRIER",
    "SQ_INSTS_SENDMSG",
    "SQ_WAIT_INST_LDS",
    "SQ_WAIT_INST_VMEM",
    "SQ_WAIT_INST_FLAT",
    "SQ_WAIT_INST_LGKM",
    "SQ_WAIT_INST_EXPORT",
    "SQ_LDS_IDX_ACTIVE",
    # Cache/memory pressure
    "TCP_TOTAL_CACHE_ACCESSES",
    "TCP_TOTAL_CACHE_MISSES",
    "TCP_TCC_READ_REQ_LATENCY",
    "TCP_TCC_WRITE_REQ_LATENCY",
    "TCP_TCC_READ_REQ",
    "TCP_TCC_WRITE_REQ",
    "TCP_READ_TAGCONFLICT_STALL_CYCLES",
    "TCP_WRITE_TAGCONFLICT_STALL_CYCLES",
    "TCP_TCC_ATOMIC_WITH_RET_REQ",
    "TCP_TCC_ATOMIC_WITHOUT_RET_REQ",
    "TCP_TCC_READREQ_STALL",
    "TCP_TCC_WRITEREQ_STALL",
    "TCC_BUSY",
    "TCC_EA_RDREQ",
    "TCC_EA_WRREQ",
    "TCC_EA_RDREQ_32B",
    "TCC_EA_RDREQ_64B",
    "TCC_EA_WRREQ_32B",
    "TCC_EA_WRREQ_64B",
    "TCC_HIT",
    "TCC_MISS",
    "TCC_EA0_RDREQ",
    "TCC_EA0_WRREQ",
    "TCC_EA_ATOMIC",
    "TCC_EA_ATOMIC_LEVEL",
    "TCC_EA_WRREQ_LEVEL",
    "TCC_EA_RDREQ_LEVEL",
    "TA_BUSY_avr",
    "TD_BUSY_avr",
    "TA_FLAT_READ_WAVEFRONTS",
    "TA_FLAT_WRITE_WAVEFRONTS",
    # DMA / fabric indicators for peer and host-transfer workloads
    "SDMA0_ACTIVE",
    "SDMA1_ACTIVE",
]
CUDA_PROFILE_ANALYSIS_SET = "full"


class ProfileUnavailableError(RuntimeError):
    """Raised when an explicit --profile request cannot be fulfilled completely."""


def profile_artifact_dir(run_dir, test_name, gpu_id):
    """Return the isolated artifact directory for one workload/GPU profile."""
    return os.path.join(run_dir, "profiles", path_component(test_name), f"gpu{gpu_id}")


def reliability_artifact_dir(run_dir, test_name, gpu_id):
    """Return the lightweight RAS/AER artifact directory for one workload/GPU."""
    return os.path.join(run_dir, "reliability", path_component(test_name), f"gpu{gpu_id}")


def tool_version(tool):
    """Return a compact profiler version string without making profiling fragile."""
    if not tool:
        return "Unavailable"
    try:
        result = subprocess.run([tool, "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=False)
        output = (result.stdout or result.stderr or "").strip().splitlines()
        return output[0].strip() if output else "Unknown"
    except OSError:
        return "Unknown"


def discover_profile_tools(platform_name):
    """Resolve the tools required for exhaustive counters plus a timeline trace."""
    if platform_name == "CUDA":
        return {"counter": shutil.which("ncu"), "trace": shutil.which("nsys")}
    if platform_name == "HIP":
        return {"counter": shutil.which("rocprofv3"), "trace": shutil.which("rocprofv3")}
    return {"counter": None, "trace": None}


def validate_profile_tools(platform_name, tools):
    missing = [name for name, path in tools.items() if not path]
    if missing:
        names = ", ".join(missing)
        raise ProfileUnavailableError(
            f"--profile requires {names} profiler support for {platform_name}; "
            "refusing to run an incomplete profile."
        )


def filter_supported_profile_metrics(platform_name, tools, gpu_id, requested_metrics):
    """Keep supported default counters and record unavailable architecture-specific ones."""
    if platform_name == "CUDA":
        command = [tools["counter"], "--query-metrics", "--query-metrics-mode", "all", "--devices", str(device_ordinal(gpu_id))]
    elif platform_name == "HIP":
        availability_tool = shutil.which("rocprofv3-avail")
        if not availability_tool:
            return list(requested_metrics), [], "rocprofv3-avail unavailable; metrics not pre-filtered"
        command = [availability_tool, "list", "--pmc"]
    else:
        return [], list(requested_metrics), "unsupported platform"

    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=False)
    except OSError as exc:
        return list(requested_metrics), [], f"capability query failed: {exc}"
    if result.returncode:
        return list(requested_metrics), [], "capability query failed; metrics not pre-filtered"

    available = set(re.findall(r"^\s*([A-Za-z][A-Za-z0-9_.]*)\s+", result.stdout, flags=re.MULTILINE))
    supported = [metric for metric in requested_metrics if metric in available]
    skipped = [metric for metric in requested_metrics if metric not in available]
    if not supported:
        raise ProfileUnavailableError(
            f"No requested {platform_name} performance counters are supported on GPU {gpu_id}."
        )
    return supported, skipped, "validated"


HIP_COUNTER_PROBE_SOURCE = r"""
#include <hip/hip_runtime.h>
#include <cstdlib>
__global__ void pantheon_probe_kernel(int *out) { out[threadIdx.x] = (int)threadIdx.x; }
int main(int argc, char **argv) {
    int device = argc > 1 ? atoi(argv[1]) : 0;
    if (hipSetDevice(device) != hipSuccess) return 2;
    int *out = nullptr;
    if (hipMalloc(&out, 64 * sizeof(int)) != hipSuccess) return 3;
    for (int i = 0; i < 4; ++i) hipLaunchKernelGGL(pantheon_probe_kernel, dim3(1), dim3(64), 0, 0, out);
    if (hipDeviceSynchronize() != hipSuccess) return 4;
    hipFree(out);
    return 0;
}
"""

HIP_COUNTER_PROBE_TIMEOUT_S = 40
HIP_COUNTER_PROBE_CANDIDATES = 2


def _hip_probe_cache_file():
    return os.path.join(BUILD_DIR, "hip_counter_probe.json")


def _hip_probe_cache_key(tool, gpu_id):
    """One answer per GPU architecture and profiler version: counter support is a property of that pair."""
    arch = ""
    try:
        enumerator = find_tool("amdgpu-arch")
        if enumerator:
            lines = subprocess.check_output([enumerator], encoding="utf-8", stderr=subprocess.DEVNULL, timeout=20).split()
            ordinal = device_ordinal(gpu_id)
            arch = lines[ordinal] if 0 <= ordinal < len(lines) else ""
    except (OSError, subprocess.SubprocessError, ValueError):
        arch = ""
    return f"{arch}|{tool_version(tool)}"


def _hip_probe_binary(artifact_dir):
    """Compile the one-kernel probe next to the build cache (once per cache), or return None if hipcc cannot."""
    hipcc = find_tool("hipcc")
    if not hipcc:
        return None
    probe_dir = os.path.join(BUILD_DIR, "counter_probe")
    ensure_dir(probe_dir)
    binary = os.path.join(probe_dir, "probe")
    if os.path.isfile(binary) and os.access(binary, os.X_OK):
        return binary
    source = os.path.join(probe_dir, "probe.cpp")
    with open(source, "w", encoding="utf-8") as handle:
        handle.write(HIP_COUNTER_PROBE_SOURCE)
    result = subprocess.run([hipcc, "-O1", "--offload-arch=native", source, "-o", binary],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=False)
    return binary if result.returncode == 0 and os.path.isfile(binary) else None


def probe_hip_counter_collection(tools, gpu_id, metrics, workload_env=None, artifact_dir=None):
    """Can rocprofv3 collect hardware counters on this GPU at all? Returns (works, reason).

    rocprofiler-sdk 1.1.0 (ROCm 7.2) aborts with std::out_of_range on the first kernel dispatch of an RDNA2 card
    (gfx1030/gfx1031) for every counter, and the profiled workload then spins on the CPU forever: a --profile run never
    ends and, because profile runs have no watchdog, nothing stops it. A one-kernel program run under the same
    rocprofv3 with a hard timeout finds that out in seconds. The answer is cached per architecture and profiler version.
    """
    tool = tools.get("counter")
    if not tool:
        return False, "rocprofv3 not found"
    cache_file = _hip_probe_cache_file()
    key = _hip_probe_cache_key(tool, gpu_id)
    try:
        with open(cache_file, "r", encoding="utf-8") as handle:
            cache = json.load(handle)
    except (OSError, ValueError):
        cache = {}
    if isinstance(cache.get(key), dict) and "ok" in cache[key]:
        return bool(cache[key]["ok"]), cache[key].get("reason", "")

    binary = _hip_probe_binary(artifact_dir)
    if not binary:
        # No compiler to build the probe with: do not guess, leave the counter pass as it was.
        return True, "counter probe could not be built (hipcc unavailable); counters not pre-checked"
    reasons = []
    works = False
    for metric in list(metrics)[:HIP_COUNTER_PROBE_CANDIDATES]:
        out_dir = tempfile.mkdtemp(prefix="pantheon-counter-probe-")
        try:
            command = [tool, "--pmc", metric, "--output-format", "csv", "-d", out_dir, "--", binary, str(device_ordinal(gpu_id))]
            proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                                    start_new_session=True, env=workload_env)
            try:
                stdout, stderr = proc.communicate(timeout=HIP_COUNTER_PROBE_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                terminate_process_tree(proc)
                try:
                    proc.communicate(timeout=5)
                except Exception:
                    pass
                reasons.append(f"{metric}: no result within {HIP_COUNTER_PROBE_TIMEOUT_S}s (the profiled program hung)")
                continue
            collected = [path for path in glob.glob(os.path.join(out_dir, "**", "*counter_collection*.csv"), recursive=True)
                         if os.path.getsize(path) > 0]
            if proc.returncode == 0 and collected:
                works = True
                break
            detail = ((stderr or "") + (stdout or "")).strip().splitlines()
            tail = next((line for line in reversed(detail) if "what()" in line or "error" in line.lower()), "")
            reasons.append(f"{metric}: exit code {proc.returncode}" + (f" ({tail.strip()[:120]})" if tail else ""))
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)
    reason = "" if works else "; ".join(reasons) or "no counter could be collected"
    cache[key] = {"ok": works, "reason": reason}
    try:
        with open(cache_file, "w", encoding="utf-8") as handle:
            json.dump(cache, handle, indent=2, sort_keys=True)
    except OSError:
        pass
    return works, reason


def write_profile_manifest(path, payload):
    payload = dict(payload)
    payload["generated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, cls=NumpyEncoder, sort_keys=True)


def create_profile_manifest(run_dir, test_name, gpu_id, platform_name, tools, metrics, workload_cmd, supported_metrics=None, skipped_metrics=None, metric_validation="", ras_before=None):
    artifact_dir = profile_artifact_dir(run_dir, test_name, gpu_id)
    ensure_dir(artifact_dir)
    manifest_path = os.path.join(artifact_dir, "profile_manifest.json")
    manifest = {
        "schema_version": 1,
        "status": "planned",
        "test": test_name,
        "gpu_id": gpu_id,
        "platform": platform_name,
        "workload_command": shell_join(workload_cmd),
        "requested_metrics": metrics,
        "supported_metrics": supported_metrics or [],
        "skipped_metrics": skipped_metrics or [],
        "metric_validation": metric_validation,
        "analysis_set": CUDA_PROFILE_ANALYSIS_SET if platform_name == "CUDA" else "",
        "profilers": {
            name: {"path": path or "", "version": tool_version(path)}
            for name, path in tools.items()
        },
        "artifacts": {"counter_files": [], "trace_files": [], "logs": []},
    }
    if ras_before is not None:
        manifest["ras_before"] = ras_before
    write_profile_manifest(manifest_path, manifest)
    return artifact_dir, manifest_path, manifest


def update_profile_manifest(manifest_path, **updates):
    if not manifest_path:
        return
    try:
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError):
        manifest = {}
    manifest.update(updates)
    write_profile_manifest(manifest_path, manifest)


def ras_value(value, unit="count"):
    """Normalize a vendor RAS value without treating unavailable telemetry as zero."""
    text = str(value).strip()
    normalized = text.strip("[]").strip().lower()
    if normalized in ("", "n/a", "not supported", "unknown"):
        return {"status": "unsupported", "value": None, "unit": unit}
    if text.lower() in ("enabled", "disabled", "yes", "no", "pending", "none"):
        return {"status": "supported", "value": text, "unit": "state"}
    try:
        return {"status": "supported", "value": int(text, 0), "unit": unit}
    except ValueError:
        try:
            return {"status": "supported", "value": float(text), "unit": unit}
        except ValueError:
            return {"status": "supported", "value": text, "unit": unit}


def ras_source(status, metrics=None, detail="", events=None):
    return {
        "status": status,
        "detail": detail,
        "metrics": metrics or {},
        "events": events or [],
    }


def flatten_ras_json(value, prefix=""):
    """Flatten vendor JSON while retaining only RAS and PCIe reliability signals."""
    flattened = {}
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}/{key}" if prefix else str(key)
            flattened.update(flatten_ras_json(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            flattened.update(flatten_ras_json(child, f"{prefix}/{index}"))
    else:
        name = prefix.lower()
        if any(token in name for token in ("ecc", "correctable", "uncorrectable", "deferred", "poison", "replay", "ras")):
            flattened[prefix] = ras_value(value)
    return flattened


def nvidia_ras_snapshot(gpu_id):
    fields = [
        "ecc.mode.current",
        *[
            f"ecc.errors.{severity}.{window}.{location}"
            for severity in ("corrected", "uncorrected")
            for window in ("volatile", "aggregate")
            for location in (
                "device_memory", "dram", "register_file", "l1_cache", "l2_cache",
                "texture_memory", "cbu", "sram", "total",
            )
        ],
        "ecc.errors.uncorrected.volatile.sram.parity",
        "ecc.errors.uncorrected.volatile.sram.secded",
        "ecc.errors.uncorrected.aggregate.sram.parity",
        "ecc.errors.uncorrected.aggregate.sram.secded",
        "ecc.errors.uncorrected.aggregate.sram.thresholdExceeded",
        "ecc.errors.uncorrected.aggregate.sram.l2",
        "ecc.errors.uncorrected.aggregate.sram.sm",
        "ecc.errors.uncorrected.aggregate.sram.mcu",
        "ecc.errors.uncorrected.aggregate.sram.pcie",
        "ecc.errors.uncorrected.aggregate.sram.other",
        "retired_pages.sbe",
        "retired_pages.dbe",
        "retired_pages.pending",
    ]
    metrics = {}
    try:
        result = subprocess.run(
            ["nvidia-smi", "-i", str(gpu_id), f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=False,
        )
    except OSError as exc:
        return ras_source("unavailable", detail=str(exc))
    if result.returncode:
        return ras_source("unavailable", detail=(result.stderr or result.stdout).strip())
    values = next((line.split(",") for line in result.stdout.splitlines() if line.strip()), [])
    for field, value in zip(fields, values):
        metrics[field] = ras_value(value)

    # The modern NVML field API exposes transport error counters that are not
    # consistently available through nvidia-smi query fields.
    pcie_fields = {
        "pcie.replay": "NVML_FI_DEV_PCIE_REPLAY_COUNTER",
        "pcie.correctable": "NVML_FI_DEV_PCIE_COUNT_CORRECTABLE_ERRORS",
        "pcie.bad_tlp": "NVML_FI_DEV_PCIE_COUNT_BAD_TLP",
        "pcie.bad_dllp": "NVML_FI_DEV_PCIE_COUNT_BAD_DLLP",
        "pcie.non_fatal": "NVML_FI_DEV_PCIE_COUNT_NON_FATAL_ERROR",
        "pcie.fatal": "NVML_FI_DEV_PCIE_COUNT_FATAL_ERROR",
        "pcie.lcrc": "NVML_FI_DEV_PCIE_COUNT_LCRC_ERROR",
        "pcie.lane": "NVML_FI_DEV_PCIE_COUNT_LANE_ERROR",
        "pcie.naks_received": "NVML_FI_DEV_PCIE_COUNT_NAKS_RECEIVED",
        "pcie.naks_sent": "NVML_FI_DEV_PCIE_COUNT_NAKS_SENT",
        "pcie.l0_to_recovery": "NVML_FI_DEV_PCIE_L0_TO_RECOVERY_COUNTER",
        "pcie.replay_rollover": "NVML_FI_DEV_PCIE_REPLAY_ROLLOVER_COUNTER",
    }
    if not pynvml:
        for name in pcie_fields:
            metrics[name] = {"status": "unavailable", "value": None, "unit": "count"}
    else:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
            names = [(name, getattr(pynvml, constant, None)) for name, constant in pcie_fields.items()]
            supported = [(name, field_id) for name, field_id in names if field_id is not None]
            values = pynvml.nvmlDeviceGetFieldValues(handle, [field_id for _, field_id in supported])
            for (name, _), field in zip(supported, values):
                if field.nvmlReturn == pynvml.NVML_SUCCESS:
                    metrics[name] = ras_value(field.value.ullVal)
                else:
                    metrics[name] = {"status": "unsupported", "value": None, "unit": "count"}
            for name, field_id in names:
                if field_id is None:
                    metrics[name] = {"status": "unsupported", "value": None, "unit": "count"}
        except Exception as exc:
            for name in pcie_fields:
                metrics.setdefault(name, {"status": "unavailable", "value": None, "unit": "count"})
            return ras_source("partial", metrics, f"NVML PCIe fields unavailable: {exc}")
    supported_values = [item for item in metrics.values() if item["status"] == "supported"]
    return ras_source("supported" if supported_values else "unsupported", metrics)


# --------------------------------------------------------------------------
# Interconnect: the NVLink links of each GPU and the state of the GPU fabric.
#
# A burn-in that runs on each card alone passes a node that has lost an NVLink
# link: the card still computes, and only a transfer between two cards is
# slower. This reads what the driver already knows: how many links each GPU
# has, how many are up, what they connect to, and on a fabric-managed node
# whether the fabric finished coming up. It puts no load on the links.
#
# Everything here is read-only and non-fatal. A finding can make a verdict
# WATCH, never FAULT: the rules have not yet been checked against a node with
# a real degraded link, only against recorded states.

# NVML_NVLINK_MAX_LINKS is 36 in current nvidia-ml-py; the scan does not rely
# on the constant being present.
NVLINK_SCAN_LINKS = 36
NVLINK_REMOTE_NAMES = {0: "gpu", 1: "ibmnpu", 2: "switch"}
FABRIC_STATE_NAMES = {0: "not supported", 1: "not started", 2: "in progress", 3: "completed"}

# Error counters of the links. They are recorded with every workload's RAS
# delta, but they are informational: how many replays or CRC errors a healthy
# link shows under full load has not been measured here, so they are not yet
# held against the card (see INFORMATIONAL_RAS_PREFIXES).
NVLINK_ERROR_FIELDS = {
    "nvlink.crc_flit": "NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL",
    "nvlink.crc_data": "NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_TOTAL",
    "nvlink.replay": "NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_TOTAL",
    "nvlink.recovery": "NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_TOTAL",
    "nvlink.ecc_data": "NVML_FI_DEV_NVLINK_ECC_DATA_ERROR_COUNT_TOTAL",
}
INFORMATIONAL_RAS_PREFIXES = ("nvlink.",)
# A source that is only recorded does not make a snapshot count as available: a
# GPU whose ECC and PCIe counters could not be read is UNAVAILABLE, not CLEAN.
INFORMATIONAL_RAS_SOURCES = ("nvlink",)


def gpu_has_nvlink(gpu_id):
    """True when NVML reports an NVLink link 0 on this GPU."""
    try:
        pynvml.nvmlInit()
        pynvml.nvmlDeviceGetNvLinkState(pynvml.nvmlDeviceGetHandleByIndex(gpu_id), 0)
        return True
    except Exception:
        return False


def _nvml_fabric_info(handle):
    """State, status and degraded-bandwidth flag of the GPU fabric, or None."""
    for struct_name, function_name in (("c_nvmlGpuFabricInfoV_t", "nvmlDeviceGetGpuFabricInfoV"),
                                       ("c_nvmlGpuFabricInfo_t", "nvmlDeviceGetGpuFabricInfo")):
        struct = getattr(pynvml, struct_name, None)
        function = getattr(pynvml, function_name, None)
        if struct is None or function is None:
            continue
        try:
            info = struct()
            function(handle, ctypes.byref(info))
        except Exception:
            continue
        result = {"state": int(info.state), "status": int(info.status), "degraded_bandwidth": None}
        mask = getattr(info, "healthMask", None)
        if mask is not None:
            shift = getattr(pynvml, "NVML_GPU_FABRIC_HEALTH_MASK_SHIFT_DEGRADED_BW", 0)
            width = getattr(pynvml, "NVML_GPU_FABRIC_HEALTH_MASK_WIDTH_DEGRADED_BW", 0x3)
            true_value = getattr(pynvml, "NVML_GPU_FABRIC_HEALTH_MASK_DEGRADED_BW_TRUE", 1)
            false_value = getattr(pynvml, "NVML_GPU_FABRIC_HEALTH_MASK_DEGRADED_BW_FALSE", 2)
            value = (int(mask) >> shift) & width
            if value in (true_value, false_value):
                result["degraded_bandwidth"] = value == true_value
        return result
    return None


def nvidia_interconnect_snapshot():
    """The NVLink links and fabric state of every NVIDIA GPU, read through NVML. Never raises."""
    snapshot = {"status": "unavailable", "detail": "", "gpus": []}
    if not pynvml:
        snapshot["detail"] = "nvidia-ml-py (pynvml) is not installed"
        return snapshot
    try:
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
    except Exception as exc:
        snapshot["detail"] = f"NVML is not available: {exc}"
        return snapshot
    enabled = getattr(pynvml, "NVML_FEATURE_ENABLED", 1)
    for index in range(count):
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        except Exception:
            continue
        links = []
        for link in range(NVLINK_SCAN_LINKS):
            try:
                state = pynvml.nvmlDeviceGetNvLinkState(handle, link)
            except Exception:
                continue  # not a link of this GPU, or the GPU has no NVLink
            active = state == enabled
            remote = "unknown"
            if active:
                try:
                    remote = NVLINK_REMOTE_NAMES.get(
                        pynvml.nvmlDeviceGetNvLinkRemoteDeviceType(handle, link), "unknown")
                except Exception:
                    pass
            links.append({"link": link, "active": active, "remote": remote})
        entry = {
            "gpu": index,
            "links_total": len(links),
            "links_active": sum(1 for item in links if item["active"]),
            "links": links,
            "fabric": _nvml_fabric_info(handle) if links else None,
        }
        snapshot["gpus"].append(entry)
    if any(entry["links_total"] for entry in snapshot["gpus"]):
        snapshot["status"] = "supported"
    else:
        snapshot["status"] = "unsupported"
        snapshot["detail"] = "NVML reports no NVLink links on these GPUs"
    return snapshot


def nvidia_nvlink_counters(gpu_id):
    """The error counters of this GPU's NVLink links, read through NVML fields.

    A source of their own, because the ECC and PCIe snapshot is one nvidia-smi
    query that an older driver refuses whole when it does not know one field
    (a V100 on driver 550 did), and these counters do not depend on it.
    """
    if not pynvml:
        return ras_source("unavailable", detail="nvidia-ml-py (pynvml) is not installed")
    if not gpu_has_nvlink(gpu_id):
        return ras_source("unsupported", detail="this GPU has no NVLink links")
    metrics = {}
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
        # One field per call. NVML answers NOT_SUPPORTED for every NVLink field of a
        # call that includes one the GPU does not have (a V100 has no ecc_data, and
        # asking for it beside the others turned all five into "unsupported").
        for name, constant in NVLINK_ERROR_FIELDS.items():
            field_id = getattr(pynvml, constant, None)
            metrics[name] = {"status": "unsupported", "value": None, "unit": "count"}
            if field_id is None:
                continue
            field = pynvml.nvmlDeviceGetFieldValues(handle, [field_id])[0]
            if field.nvmlReturn == pynvml.NVML_SUCCESS:
                metrics[name] = ras_value(field.value.ullVal)
    except Exception as exc:
        return ras_source("unavailable", detail=f"NVML NVLink fields unavailable: {exc}")
    supported_values = [item for item in metrics.values() if item["status"] == "supported"]
    return ras_source("supported" if supported_values else "unsupported", metrics)


def describe_interconnect(snapshot):
    """One line saying how many links are up, or None when there is nothing to say."""
    if not snapshot or snapshot.get("status") != "supported":
        return None
    groups = {}
    for entry in snapshot["gpus"]:
        if entry["links_total"]:
            groups.setdefault((entry["links_active"], entry["links_total"]), []).append(str(entry["gpu"]))
    return "NVLink: " + "; ".join(
        f"GPU {','.join(ids)}: {active} of {total} links active"
        for (active, total), ids in sorted(groups.items(), key=lambda item: item[0], reverse=True))


def interconnect_findings(before, after=None):
    """What is wrong with the interconnect, per GPU: {gpu_index: [reason, ...]}.

    GPUs are compared with the other GPUs of the node that have the same number
    of links, so no table of cards is needed: a GPU with 17 of 18 links up beside
    seven with 18 is the finding. A GPU with no link up is a finding only where
    the others are joined through an NVSwitch, which every GPU must be: a node
    with two NVLink bridges and two unbridged cards is not a fault.
    """
    findings = {}

    def add(gpu, text):
        findings.setdefault(gpu, []).append(text)

    def with_links(snapshot):
        return {e["gpu"]: e for e in (snapshot or {}).get("gpus", []) if e.get("links_total")}

    start = with_links(before)
    end = with_links(after) if after is not None else start
    groups = {}
    for gpu, entry in end.items():
        groups.setdefault(entry["links_total"], []).append(gpu)
    for total, members in sorted(groups.items()):
        if len(members) < 2:
            continue
        most = max(end[gpu]["links_active"] for gpu in members)
        if most == 0:
            continue
        through_switch = any(
            link["active"] and link["remote"] == "switch" for gpu in members for link in end[gpu]["links"])
        for gpu in sorted(members):
            active = end[gpu]["links_active"]
            if active == most:
                continue
            if active == 0:
                if through_switch:
                    add(gpu, f"NVLink: none of its {total} links is active; the other GPUs of this node "
                             f"have {most}, through an NVSwitch")
            else:
                add(gpu, f"NVLink: {active} of {total} links active; the other GPUs of this node have {most}")

    if after is not None:
        for gpu, was in sorted(start.items()):
            now = end.get(gpu)
            if now and now["links_active"] < was["links_active"]:
                add(gpu, f"NVLink: {was['links_active'] - now['links_active']} link(s) went down during the run "
                         f"({was['links_active']} active before, {now['links_active']} after)")

    for gpu, entry in sorted(end.items()):
        fabric = entry.get("fabric") or {}
        state = fabric.get("state")
        if state in (1, 2):
            add(gpu, f"GPU fabric {FABRIC_STATE_NAMES[state]}, not completed")
        elif state == 3 and fabric.get("status") not in (None, 0):
            add(gpu, f"GPU fabric reports an error (status {fabric['status']})")
        if state and fabric.get("degraded_bandwidth"):
            add(gpu, "the driver reports degraded NVLink bandwidth for this GPU")
    return findings


def amd_ras_snapshot(gpu_id):
    commands = []
    if find_tool("amd-smi"):
        commands.append(["amd-smi", "metric", "-e", "-k", "--gpu", str(gpu_id), "--json"])
    if find_tool("rocm-smi"):
        commands.append(["rocm-smi", "--showrasinfo", "--json"])
    if not commands:
        return ras_source("unavailable", detail="AMD SMI utility was not found")
    errors = []
    for command in commands:
        try:
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=False)
            if result.returncode:
                errors.append((result.stderr or result.stdout).strip())
                continue
            metrics = flatten_ras_json(json.loads(result.stdout))
            if metrics:
                return ras_source("supported", metrics)
            return ras_source("unsupported", detail="The driver reported no RAS metrics")
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(str(exc))
    return ras_source("unavailable", detail="; ".join(filter(None, errors)))


def amd_cper_snapshot(gpu_id):
    """Collect AMD firmware CPER records when the installed AMD SMI supports it."""
    if not find_tool("amd-smi"):
        return ras_source("unavailable", detail="amd-smi is required for CPER collection")
    command = ["amd-smi", "ras", "--cper", "--gpu", str(gpu_id), "--json"]
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=False)
    except OSError as exc:
        return ras_source("unavailable", detail=str(exc))
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        status = "unsupported" if "not supported" in detail.lower() else "unavailable"
        return ras_source(status, detail=detail)
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return ras_source("unavailable", detail="amd-smi returned non-JSON CPER output")
    metrics = flatten_ras_json({"CPER": payload})
    return ras_source("supported" if metrics else "unsupported", metrics)


def gpu_pci_bdf(platform_name, gpu_id):
    if platform_name == "CUDA":
        try:
            result = subprocess.run(
                ["nvidia-smi", "-i", str(gpu_id), "--query-gpu=pci.bus_id", "--format=csv,noheader"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=False,
            )
            if result.returncode == 0:
                # nvidia-smi prints 00000000:01:00.0 and sysfs names the device
                # 0000:01:00.0, so the domain is cut to four digits.
                return nvidia_proc_bus_id(result.stdout.strip().splitlines()[0])
        except (OSError, IndexError):
            return ""
    return ""


def parse_aer_counters(text):
    """Per-counter integers from an aer_dev_* sysfs file, or None for any other layout.

    The kernel prints one "Name count" line per error type, ending with a
    TOTAL_ERR_* line, so the file as a whole is not a number.
    """
    counters = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2 or not parts[1].isdigit():
            return None
        counters[parts[0]] = int(parts[1])
    return counters or None


def linux_aer_snapshot(platform_name, gpu_id, bdf=None, sysfs_root="/sys"):
    if platform.system().lower() != "linux":
        return ras_source("unavailable", detail="PCIe AER is collected only on Linux")
    if bdf is None:
        bdf = gpu_pci_bdf(platform_name, gpu_id)
    if not bdf:
        return ras_source("unavailable", detail="GPU PCI bus identifier was unavailable")
    sysfs_root = os.path.realpath(sysfs_root)
    device_path = os.path.realpath(os.path.join(sysfs_root, "bus", "pci", "devices", bdf))
    metrics = {}
    current = device_path
    while current.startswith(sysfs_root.rstrip("/") + "/"):
        for path in glob.glob(os.path.join(current, "aer_*")):
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    text = handle.read().strip()
            except OSError:
                continue
            key = f"{os.path.basename(current)}/{os.path.basename(path)}"
            counters = parse_aer_counters(text)
            if counters:
                for name, count in counters.items():
                    metrics[f"{key}/{name}"] = ras_value(count)
            else:
                metrics[key] = ras_value(text)
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    if not metrics:
        return ras_source("unsupported", detail=f"AER counters are not exposed for {bdf}")
    return ras_source("supported", metrics, f"PCI BDF {bdf}")


def linux_aer_events():
    """Capture readable PCIe AER/poison events without modifying kernel state."""
    try:
        result = subprocess.run(["dmesg", "--time-format", "iso"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=False)
    except OSError as exc:
        return [], str(exc)
    if result.returncode:
        return [], (result.stderr or result.stdout).strip()
    # ACPI "_OSC: platform does not support [... AER ...]" is the firmware
    # declining to hand AER control to the OS at boot. It names AER but is not
    # an error event, and older releases counted it as one on cloud hosts.
    events = [
        line.strip() for line in result.stdout.splitlines()
        if re.search(r"\b(AER|PCIe Bus Error|poison(?:ed)? TLP|NVRM: Xid)\b", line, flags=re.IGNORECASE)
        and "_OSC:" not in line
    ]
    return events[-100:], ""


def event_names_device(line, bdf):
    """True when a kernel log line names the PCI device with this address.

    AER lines carry the full address (0000:01:00.0), an NVIDIA Xid line spells
    it without the function (NVRM: Xid (PCI:0000:01:00): 79, ...).
    """
    if not bdf:
        return False
    text = str(line).lower()
    if bdf in text:
        return True
    for found in re.findall(r"pci:([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2})(?![0-9a-f.])", text):
        if bdf.startswith(found + "."):
            return True
    return False


def split_events_by_gpu(events, bdf):
    """Separate the kernel log lines that name this GPU from all the others.

    dmesg is system-wide: an NVMe or NIC error, or another GPU's Xid, is not
    this GPU's. Lines that name no GPU of ours are returned second, to be
    reported once for the system and never held against a card.
    """
    mine, system = [], []
    for line in events:
        (mine if event_names_device(line, bdf) else system).append(line)
    return mine, system


def collect_ras_snapshot(platform_name, gpu_id):
    """Return a non-fatal, capability-aware RAS snapshot for one GPU."""
    if platform_name == "CUDA":
        vendor = nvidia_ras_snapshot(gpu_id)
    elif platform_name == "HIP":
        vendor = amd_ras_snapshot(gpu_id)
    else:
        vendor = ras_source("unsupported", detail=f"RAS collection is not available for {platform_name}")
    bdf = gpu_pci_bdf(platform_name, gpu_id)
    aer = linux_aer_snapshot(platform_name, gpu_id, bdf)
    events, event_error = linux_aer_events() if platform_name in ("CUDA", "HIP") else ([], "")
    if event_error:
        aer["event_status"] = "unavailable"
        aer["event_detail"] = event_error
    else:
        aer["event_status"] = "supported"
        # Only the lines that name this GPU count for it. Where the PCI address
        # is unknown (HIP) nothing can be attributed, and all of it is system-level.
        aer["events"], aer["system_events"] = split_events_by_gpu(events, bdf)
    sources = {"vendor_ras": vendor, "linux_pcie_aer": aer}
    if platform_name == "CUDA":
        sources["nvlink"] = nvidia_nvlink_counters(gpu_id)
    if platform_name == "HIP":
        sources["amd_cper"] = amd_cper_snapshot(gpu_id)
    return {
        "schema_version": 1,
        "captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform_name,
        "gpu_id": gpu_id,
        "sources": sources,
    }


def diff_ras_snapshots(before, after):
    """Compute per-workload counter deltas; lifetime counters remain in both snapshots."""
    rows = []
    sources = sorted(set(before.get("sources", {})) | set(after.get("sources", {})))
    for source_name in sources:
        prior = before.get("sources", {}).get(source_name, {})
        final = after.get("sources", {}).get(source_name, {})
        metric_names = sorted(set(prior.get("metrics", {})) | set(final.get("metrics", {})))
        for metric_name in metric_names:
            old = prior.get("metrics", {}).get(metric_name, {"status": "unavailable", "value": None, "unit": "count"})
            new = final.get("metrics", {}).get(metric_name, {"status": "unavailable", "value": None, "unit": old.get("unit", "count")})
            delta = None
            if isinstance(old.get("value"), (int, float)) and isinstance(new.get("value"), (int, float)):
                delta = new["value"] - old["value"]
            rows.append({
                "source": source_name,
                "metric": metric_name,
                "before": old.get("value"),
                "after": new.get("value"),
                "delta": delta,
                "unit": new.get("unit", old.get("unit", "count")),
                "status": new.get("status", old.get("status", "unavailable")),
            })
    before_events = set(before.get("sources", {}).get("linux_pcie_aer", {}).get("events", []))
    after_events = after.get("sources", {}).get("linux_pcie_aer", {}).get("events", [])
    before_system = set(before.get("sources", {}).get("linux_pcie_aer", {}).get("system_events", []))
    after_system = after.get("sources", {}).get("linux_pcie_aer", {}).get("system_events", [])
    return {
        "metrics": rows,
        "new_aer_events": [event for event in after_events if event not in before_events],
        "new_system_events": [event for event in after_system if event not in before_system],
    }


def summarize_ras_delta(delta, before=None, after=None):
    """Classify reliability changes without treating unsupported telemetry as clean."""
    warnings = []
    errors = []
    for item in delta.get("metrics", []):
        if item.get("status") != "supported":
            continue
        if str(item.get("metric", "")).startswith(INFORMATIONAL_RAS_PREFIXES):
            continue  # recorded in the report, not yet judged
        value = item.get("delta")
        if not isinstance(value, (int, float)) or value <= 0:
            continue
        label = f"{item.get('source')}.{item.get('metric')} +{value:g}"
        name = str(item.get("metric", "")).lower()
        # A double-bit-error page retirement (retired_pages.dbe) is the card
        # retiring memory that returned uncorrectable data.
        if any(token in name for token in ("uncorrect", "fatal", "poison", "unrecoverable", ".dbe")) \
                or name == "dbe":
            errors.append(label)
        else:
            warnings.append(label)

    for event in delta.get("new_aer_events", []):
        label = f"PCIe AER: {event}"
        if any(token in str(event).lower() for token in ("fatal", "poison", "uncorrect")):
            errors.append(label)
        else:
            warnings.append(label)

    # Lines that name no GPU of ours are reported, never judged.
    system_events = list(delta.get("new_system_events", []))
    if errors:
        return {"status": "ERROR", "details": errors + warnings, "system_events": system_events}
    if warnings:
        return {"status": "WARNING", "details": warnings, "system_events": system_events}
    snapshots = (before or {}, after or {})
    available = any(
        source.get("status") in ("supported", "partial")
        for snapshot in snapshots
        for name, source in snapshot.get("sources", {}).items()
        if name not in INFORMATIONAL_RAS_SOURCES
    )
    if not available:
        return {"status": "UNAVAILABLE", "details": ["RAS/AER telemetry is not exposed by this system"],
                "system_events": system_events}
    return {"status": "CLEAN", "details": [], "system_events": system_events}

# --------------------------------------------------------------------------
# What a published report says about the error counters.
#
# A report is published as it is written, so its error fields must not carry what
# identifies the machine: PCI bus addresses name a slot in a host, and a kernel log
# line adds a timestamp, a process id and a process name. The full snapshot, with
# every address and every line, stays in the run's own ras.json. The result row
# gets a version with the addresses replaced by what each device is to the GPU
# ("gpu", "upstream1", ...) and every kernel line reduced to its kind.
#
# The row also carries what the delta cannot say: the absolute counters at the start
# and end of the workload (a card that arrives with retired pages and then runs clean
# shows no delta), which sources the system exposed (so "no Xid" can be told from "the
# kernel log was not readable"), and the events as data.

PCI_ADDRESS = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}(?:\.[0-7])?(?![0-9a-fA-F])")
LOG_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\S+\s+")
XID_CODE = re.compile(r"\bXid\b\s*(?:\([^)]*\))?\s*:?\s*(\d+)", re.IGNORECASE)
RAS_EVENT_TEXT = {
    "poisoned": "poisoned TLP",
    "uncorrected_nonfatal": "Uncorrected (Non-Fatal) error",
    "uncorrected_fatal": "Uncorrected (Fatal) error",
    "uncorrected": "Uncorrected error",
    "corrected": "Corrected error",
}
MAX_PUBLIC_RAS_EVENTS = 20


def pci_roles(snapshot):
    """{bus address: role} for the GPU and the bridge ports above it, from one RAS snapshot.

    The AER counters are read for the GPU and then for each port above it, nearest
    first, so the order they were recorded in says which is which.
    """
    aer = (snapshot or {}).get("sources", {}).get("linux_pcie_aer", {})
    roles = {}
    found = re.search(r"PCI BDF (\S+)", str(aer.get("detail") or ""))
    if found:
        roles[found.group(1).lower()] = "gpu"
    ports = 0
    for key in aer.get("metrics", {}):
        address = key.split("/", 1)[0].lower()
        if PCI_ADDRESS.fullmatch(address) and address not in roles:
            ports += 1
            roles[address] = f"upstream{ports}"
    return roles


def redact_pci_addresses(text, roles=None):
    """Replace every PCI bus address in text by the device's role, or "<pci-device>" when it has none."""
    roles = roles or {}

    def role_of(match):
        found = match.group(0).lower()
        if found in roles:
            return roles[found]
        for address, role in roles.items():
            # An Xid line spells the address without its function: PCI:0000:01:00
            if "." not in found and address.startswith(found + "."):
                return role
        return "<pci-device>"

    return PCI_ADDRESS.sub(role_of, str(text))


def ras_event_kind(line):
    """("xid", code) or ("aer", severity) for one kernel log line about a device."""
    match = XID_CODE.search(line)
    if match:
        return "xid", int(match.group(1))
    low = line.lower()
    if "poison" in low:
        return "aer", "poisoned"
    if "non-fatal" in low or "nonfatal" in low:
        return "aer", "uncorrected_nonfatal"
    if "fatal" in low:
        return "aer", "uncorrected_fatal"
    if "uncorrect" in low:
        return "aer", "uncorrected"
    if "corrected" in low:
        return "aer", "corrected"
    return "aer", "other"


def public_ras_event_text(line, roles=None):
    """A kernel log line as a report may carry it: its kind, never its address, time, process or text."""
    kind, detail = ras_event_kind(line)
    if kind == "xid":
        return f"NVRM: Xid {detail}"
    if detail in RAS_EVENT_TEXT:
        return f"AER: {RAS_EVENT_TEXT[detail]}"
    # A line that names no severity is kept, with its time and addresses removed, so it is not lost.
    return redact_pci_addresses(LOG_TIMESTAMP.sub("", line.strip()), roles)[:160]


def public_ras_details(details, roles=None):
    """The RAS Error Delta parts of a result row, with no address or kernel log text in them."""
    cleaned = []
    for text in details:
        if text.startswith("PCIe AER: "):
            cleaned.append("PCIe AER: " + public_ras_event_text(text[len("PCIe AER: "):], roles))
        else:
            cleaned.append(redact_pci_addresses(text, roles))
    return cleaned


def public_ras_counters(before, after, roles=None):
    """The supported counters that were not zero at the start and at the end of the workload.

    Zero is left out to keep the row small; "RAS Sources" says how many counters each
    source exposed, so a counter that is supported and absent here read zero.
    """
    counters = {"start": {}, "end": {}}
    for which, snapshot in (("start", before), ("end", after)):
        for source_name, source in sorted((snapshot or {}).get("sources", {}).items()):
            for metric, item in sorted(source.get("metrics", {}).items()):
                value = item.get("value")
                if item.get("status") != "supported" or isinstance(value, bool) \
                        or not isinstance(value, (int, float)) or not value:
                    continue
                counters[which][f"{source_name}.{redact_pci_addresses(metric, roles)}"] = value
    return counters


def public_ras_sources(snapshot):
    """What the system exposed: each source's status and how many counters it read, and whether the kernel log was readable."""
    sources = {}
    snapshot_sources = (snapshot or {}).get("sources", {})
    for name, source in sorted(snapshot_sources.items()):
        counters = sum(1 for item in source.get("metrics", {}).values() if item.get("status") == "supported")
        sources[name] = {"status": source.get("status", "unavailable"), "counters": counters}
    sources["kernel_log"] = {"status": snapshot_sources.get("linux_pcie_aer", {}).get("event_status", "unavailable")}
    return sources


def public_ras_events(delta):
    """The new kernel log events of a workload as data: scope ("gpu" or "system"), kind, and Xid code or AER severity."""
    events = []
    for scope, key in (("gpu", "new_aer_events"), ("system", "new_system_events")):
        for line in delta.get(key, []):
            kind, detail = ras_event_kind(line)
            events.append({"scope": scope, "kind": kind, "code" if kind == "xid" else "severity": detail})
    return events[:MAX_PUBLIC_RAS_EVENTS]


# The three fields above hold structures. A report keeps them as JSON; the summary
# table, summary.csv and summary.xlsx hold one value per cell (Excel cannot write a
# dict), so the table gets them as JSON text and the console table leaves them out.
RAS_STRUCTURED_FIELDS = ("RAS Counters", "RAS Sources", "RAS Events")


def table_rows(rows):
    """The result rows with every dict or list value as JSON text, for the summary table and its files."""
    return [
        {key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
         for key, value in row.items()}
        for row in rows
    ]


# --------------------------------------------------------------------------
# Verdict: what a run says about the card, in one word, with the evidence.
#
# A 46-row table is where the data lives; it is not what a renter or a buyer
# reads. The verdict turns the run into HEALTHY, WATCH, FAULT or INCOMPLETE and
# lists why.

DIAGNOSTIC_TESTS = {
    "march_test", "galpat", "memory_hammer", "memory_retention",
    "memory_retention_bake", "ras_validator",
}
# Workloads that move data between GPUs, with what a failure of each one means. A
# failure here is data that arrived wrong or a run that aborted, so it is filed with the
# interconnect findings: it cannot say which end, link or switch is at fault, which a
# FAULT on one GPU would claim.
PEER_COPY_TESTS = {
    "p2p_matrix": "a peer copy arrived with wrong data or the test aborted",
    "nccl_all_reduce": "the all-reduce result was wrong or the test aborted",
}
THERMAL_WATCH_C = 90           # GPU core: within a few degrees of slowdown
MEMORY_THERMAL_WATCH_C = 95     # HBM/GDDR6X junction: same idea
# Counters that move on healthy hardware: the PCIe link cycling power states
# ticks l0_to_recovery on every run of some platforms (all 26 Blackwell RTX PRO
# cards in the public database, every run). Reported, never held against the
# card.
BENIGN_RAS_TOKENS = ("l0_to_recovery",)


def _num(value, default=0.0):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out == out else default   # NaN


def split_ras_details(delta_text):
    """Separate benign counter movement from the ones that mean something."""
    benign, serious = [], []
    for token in str(delta_text or "").split("||"):
        token = token.strip()
        if not token or token in ("None", "N/A"):
            continue
        (benign if any(b in token for b in BENIGN_RAS_TOKENS) else serious).append(token)
    return benign, serious


def limit_reason_set(value):
    """The lower-case labels of a Limit Reason such as "Power|Thermal"."""
    return {part.strip().lower() for part in str(value or "").split("|") if part.strip()}


def is_skipped_row(row):
    """True for a row of a workload that declined to run, which is not a pass."""
    return str(row.get("Status") or "").upper() == "SKIP" or row.get("Unit") == "SKIP"


# A GPU whose slowest transfer to a peer is under this share of the median GPU's
# slowest. On an 8x V100 NVLink node, run alone and with all eight sending at
# once, every GPU's score was within 0.1% of the others. 0.85 leaves room for a
# noisier platform and still catches a link that has lost a sixth of its speed.
# Not yet checked on an NVSwitch node.
P2P_MATRIX_WATCH_RATIO = 0.85


def p2p_matrix_finding(rows, gpu_id):
    """Why this GPU's links to its peers look slow beside the other GPUs', or None.

    p2p_matrix gives each GPU the speed of its slowest transfer to a peer, so
    one GPU with a slow link or a lost NVLink link reads low while the rest of
    the node reads alike. It needs three GPUs to have a median to compare with.
    """
    scores = {}
    for row in rows:
        if row.get("Test Name") != "p2p_matrix" or row.get("Failure Stage") or is_skipped_row(row):
            continue
        if row.get("Unit") != "GB/s" or str(row.get("Status") or "PASS").upper() == "FAIL":
            continue
        score = _num(row.get("Score"), None)
        if score is not None and score > 0:
            scores[row.get("GPU ID")] = score
    if len(scores) < 3 or gpu_id not in scores:
        return None
    median = statistics.median(scores.values())
    if scores[gpu_id] < P2P_MATRIX_WATCH_RATIO * median:
        return (f"p2p_matrix: the slowest transfer from GPU {gpu_id} to a peer ran at {scores[gpu_id]:.0f} GB/s; "
                f"the median GPU's slowest is {median:.0f} GB/s")
    return None


def assess_gpu(rows, gpu_id, gpu_name, interconnect=None):
    """Turn one GPU's result rows into a verdict with its evidence.

    Findings are grouped by kind, so a card that is hot on five workloads and
    slow on nine reads as two lines, worst first, rather than fourteen in the
    order the workloads happened to run.
    """
    mine = [r for r in rows if r.get("GPU ID") == gpu_id]
    faults, notes = [], []
    throttled, hot, hot_memory, incomplete = [], [], [], []
    miscompared, aborted = [], []
    peer_copy_failed = []
    ras_serious, benign_ras = {}, []
    skipped = []
    throttle_seconds = {}
    ran = 0
    for row in mine:
        test = row.get("Test Name", "?")
        if row.get("Failure Stage"):
            notes.append(f"{test} did not run ({row.get('Failure Stage')}: {row.get('Failure Reason')})")
            continue
        unit = row.get("Unit")
        failed = unit == "ERR" or str(row.get("Status") or "PASS").upper() == "FAIL"
        if failed:
            kind = row.get("Failure Kind")
            detail = str(row.get("Failure Detail") or "").split(" || ")[0]
            if test in PEER_COPY_TESTS:
                # Wrong data here cannot be pinned on one GPU: it may be the
                # other end, the link or a switch.
                peer_copy_failed.append(test)
            elif kind == "miscompare":
                # Verified wrong data, whichever workload saw it. Before the
                # failure kind was stored this was FAULT only for six memory
                # diagnostics and "did not complete" for everything else.
                miscompared.append(test)
                faults.append(f"{test} returned wrong data" + (f": {detail}" if detail else ""))
            elif kind in ("abort", "invalid"):
                # It did not finish. That is a reason to look, not evidence of
                # a defect: out of memory and a killed process end up here.
                aborted.append(test)
                incomplete.append(f"{test} ({kind}, exit {row.get('Exit Code')})")
            elif test in DIAGNOSTIC_TESTS:
                # A row written before the failure kind was stored.
                faults.append(f"{test} failed: memory errors detected or the workload aborted, see its log")
            else:
                incomplete.append(test)
            continue
        if is_skipped_row(row):
            # It declined to run; there is no measurement and nothing to judge.
            skipped.append(test)
            reason = row.get("Skip Reason")
            notes.append(f"{test} was skipped" + (f" ({reason})" if reason else ""))
            continue
        if test != "baseline_metrics":
            ran += 1

        ras_status = str(row.get("RAS Status", "")).upper()
        if ras_status == "ERROR":
            faults.append(f"{test}: uncorrectable errors ({row.get('RAS Error Delta')})")
        elif ras_status == "WARNING":
            benign, serious = split_ras_details(row.get("RAS Error Delta"))
            if serious:
                ras_serious[test] = serious
            if benign:
                benign_ras.append(test)

        # The reason is the most common label of the samples, joined with "|"
        # when a sample had several ("Power|Thermal"), so it is read as a set.
        reasons = limit_reason_set(row.get("Limit Reason"))
        tmax = _num(row.get("Max Temp (C)"))
        tmem = _num(row.get("Max Mem Temp (C)"))
        throttle_s = _num(row.get("Throttle Time (s)"))
        if "thermal" in reasons:
            throttled.append((test, tmax))
            throttle_seconds[test] = throttle_s
        elif tmax >= THERMAL_WATCH_C:
            hot.append((test, tmax))
        if throttle_s > 0 and not (reasons - {"none", "n/a", "idle"}):
            # Throttled for part of the run, but the commonest label of the
            # samples is "None", so the cause was not recorded. Not a finding
            # (power-cap throttling is normal under load), but not silent.
            notes.append(f"{test}: throttled for {throttle_s:.0f} s, cause not recorded")
        if tmem >= MEMORY_THERMAL_WATCH_C:
            hot_memory.append((test, tmem))

    watches = []
    if throttled:
        throttled.sort(key=lambda t: -t[1])
        watches.append("thermal: " + ", ".join(
            f"{t} thermally throttled, GPU at {c:.0f} C"
            + (f", {throttle_seconds[t]:.0f} s throttled" if throttle_seconds.get(t, 0) > 0 else "")
            for t, c in throttled))
    if hot:
        hot.sort(key=lambda t: -t[1])
        watches.append("hot: " + ", ".join(f"{t} GPU reached {c:.0f} C" for t, c in hot))
    if hot_memory:
        hot_memory.sort(key=lambda t: -t[1])
        watches.append("hot memory: " + ", ".join(f"{t} memory reached {c:.0f} C" for t, c in hot_memory))
    if ras_serious:
        totals, events = {}, []
        for details in ras_serious.values():
            for item in details:
                counted = re.match(r"^(.*\S)\s+\+(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)$", item)
                if not counted:
                    # An event line, not a counter: keep its words, not a "+0".
                    if item not in events:
                        events.append(item if len(item) <= 120 else item[:117] + "...")
                    continue
                name = counted.group(1)
                short = name.split(".")[-2] + "." + name.split(".")[-1] if name.count(".") >= 2 else name
                totals[short] = totals.get(short, 0) + _num(counted.group(2))
        parts = [f"{k} +{v:g}" for k, v in sorted(totals.items(), key=lambda kv: -kv[1])] + events
        watches.append(f"correctable errors on {len(ras_serious)} workload(s): " + ", ".join(parts))
    if incomplete:
        watches.append("did not complete: " + ", ".join(incomplete))
    interconnect = list(interconnect or [])
    slow_links = p2p_matrix_finding(rows, gpu_id)
    if slow_links:
        interconnect.append(slow_links)
    interconnect.extend(f"{test} failed: {PEER_COPY_TESTS[test]}, see its log" for test in peer_copy_failed)
    if interconnect:
        watches.append("interconnect: " + "; ".join(interconnect))

    if benign_ras:
        notes.append(f"PCIe link recovery events on {len(benign_ras)} workload(s): "
                     "link power-state cycling, not a fault")
    if faults:
        verdict = "FAULT"
    elif watches:
        verdict = "WATCH"
    elif ran:
        verdict = "HEALTHY"
    else:
        verdict = "INCOMPLETE"
        if skipped:
            notes.append(f"nothing ran: {len(skipped)} workload(s) skipped ({', '.join(skipped)})")
        else:
            notes.append("nothing ran: no workload beyond the idle baseline completed")

    summary_bits = []
    if faults:
        summary_bits.append(f"{len(faults)} fault(s)")
    if throttled:
        summary_bits.append(f"thermally throttled on {len(throttled)}")
    if hot or hot_memory:
        summary_bits.append(f"hot on {len(hot) + len(hot_memory)}")
    if ras_serious:
        summary_bits.append(f"correctable errors on {len(ras_serious)}")
    if incomplete:
        summary_bits.append(f"{len(incomplete)} incomplete")
    if interconnect:
        summary_bits.append("interconnect issue" if len(interconnect) == 1 else f"{len(interconnect)} interconnect issues")
    if skipped and verdict != "INCOMPLETE":
        summary_bits.append(f"{len(skipped)} skipped")
    if verdict == "INCOMPLETE" and skipped:
        summary_bits.append("nothing ran")
    if verdict == "HEALTHY":
        summary_bits.append(f"{ran} workload(s) completed")

    return {
        "gpu_id": gpu_id, "gpu_name": gpu_name, "verdict": verdict,
        "summary": "; ".join(summary_bits),
        "reasons": faults + watches, "notes": notes,
        "findings": {
            "faults": faults,
            "throttled": [{"test": t, "temp_c": c} for t, c in throttled],
            "hot": [{"test": t, "temp_c": c} for t, c in hot],
            "hot_memory": [{"test": t, "temp_c": c} for t, c in hot_memory],
            "correctable_errors": ras_serious,
            "incomplete": incomplete,
            "miscompare": miscompared,
            "aborted": aborted,
            "skipped": skipped,
            "interconnect": interconnect,
        },
        "workloads_completed": ran,
    }


def format_verdict(assessment):
    colors = {"FAULT": "\033[91m", "WATCH": "\033[93m", "HEALTHY": "\033[92m", "INCOMPLETE": ""}
    reset = "\033[0m"
    verdict = assessment["verdict"]
    lines = [f"VERDICT GPU {assessment['gpu_id']}, {assessment['gpu_name']}: "
             f"{colors.get(verdict, '')}{verdict}{reset}"
             + (f"  ({assessment['summary']})" if assessment.get("summary") else "")]
    for reason in assessment["reasons"]:
        lines.append(f"  ! {reason}")
    for note in assessment["notes"]:
        lines.append(f"  note: {note}")
    return "\n".join(lines)


TEST_REGISTRY = {
    # Existing
    "baseline_metrics": {"bin": "idle",          "args": [], "desc": "Baseline Idle Metrics (No Load)"},
    "memory_thermal_asym":  {"bin": "memory_thermal_asym",   "args": [], "desc": "Memory Asymmetric Thermal (Stack Isolator)"},
    "memory_cache_fracture":{"bin": "memory_cache_fracture", "args": [], "desc": "Memory Cache Fracturing (Queue Overload)"},
    "memory_retention_bake":{"bin": "memory_retention_bake", "args": [], "desc": "Memory Retention Bake (Charge Leak Test)"},
    "memory_retention":     {"bin": "memory_retention",      "args": [], "desc": "Memory Retention (Charge Leak Over Time)"},
    "march_test":           {"bin": "march_test",           "args": [], "desc": "March C- (Linear Memory Test)"},
    "memory_hammer":        {"bin": "memory_hammer",        "args": [], "desc": "Memory Hammer (Row Disturb)"},
    "galpat":               {"bin": "galpat",               "args": [], "desc": "GALPAT (Galloping Pattern, Region-Bounded)"},
    "memory_pc_pingpong":   {"bin": "memory_pc_pingpong",    "args": [], "desc": "Memory Pseudo-Channel Ping-Pong (Crossbar)"},
    "memory_bank_thrash":{"bin": "memory_bank_thrash", "args": [], "desc": "Memory Bank Thrasher (Row Misses)"},
    "memory_tsv_thrasher": {"bin": "memory_tsv_thrasher", "args": [], "desc": "Memory TSV Thrasher (PHY Toggle-Rate Stress)"},
    "tlb_avalanche": {"bin": "tlb_avalanche", "args": [], "desc": "TLB Avalanche (MMU Page Walk Stress)"},
    "ras_validator": {"bin": "ras_validator", "args": [], "desc": "RAS Validator (ECC Scrub Stress)"},
    "int_virus": {"bin": "int_virus", "args": [], "desc": "Integer Virus (INT32/Logic Pipeline)"},
    "scheduler": {"bin": "scheduler_virus", "args": [], "desc": "Scheduler Virus (Context Switch / KIPS)"},
    "mma_virus": {"bin": "mma_virus", "args": [], "desc": "MMA Virus (Physical Matrix/Tensor Cores)"},
    "fp64_virus": {"bin": "fp64_virus", "args": [], "desc": "FP64 Chokehold (Double Precision)"},
    "memory_write":      {"bin": "memory_write",       "args": [], "desc": "Memory Write (Standard)"},
    "memory_write_agg": {"bin": "memory_write", "args": ["--init_pattern", "crosstalk"], "desc": "Memory Write (Crosstalk Background)"},
    "memory_read":       {"bin": "memory_read",        "args": [], "desc": "Memory Read (Standard)"},
    "memory_read_agg": {"bin": "memory_read", "args": ["--init_pattern", "rail_to_rail"], "desc": "Memory Read (Rail-to-Rail Background)"},
    "voltage":        {"bin": "compute_virus",   "args": [], "desc": "Voltage Virus (ALU Hammer)"},
    "incinerator":    {"bin": "compute_virus_agg","args": [],"desc": "Incinerator (LDS Stress)"},
    "cache_lat":      {"bin": "cache_latency",   "args": [], "desc": "Cache Latency"},
    "sfu_stress":     {"bin": "sfu_stress",      "args": [], "desc": "SFU Virus (Transcendental Math)"},
    "pcie_bandwidth": {"bin": "pcie_bandwidth",  "args": [], "desc": "PCIe Thrasher (Host <-> Device)"},
    "pulse_virus":    {"bin": "pulse_virus",     "args": [], "desc": "Transient Pulse (VRM Attack 10Hz)"},
    "tensor_virus":   {"bin": "tensor_virus",    "args": [], "desc": "Tensor Virus (Packed FP16 Vector Pipe)"},
    "atomic_virus":   {"bin": "atomic_virus",    "args": [], "desc": "Atomic Virus (L2 Cache Thrash)"},
    "omni_virus":      {"bin": "omni_virus",       "args": [], "desc": "Omni Virus (Tensor + Mem + FP16/FP32 + SFU Async)"},

    # --- NEW: Specialized Hardware Blocks ---
    "p2p_thrasher":     {"bin": "p2p_thrasher",     "args": [], "desc": "P2P Thrasher (Multi-GPU Interconnect)"},
    "all_reduce":       {"bin": "all_reduce",       "args": [], "desc": "All-Reduce (Two-Rank Peer DMA Collective)"},
    "p2p_matrix":       {"bin": "p2p_matrix",       "args": [], "desc": "P2P Matrix (All-Pairs Interconnect Bandwidth)"},
    "nccl_all_reduce":  {"bin": "nccl_all_reduce",  "args": [], "desc": "NCCL All-Reduce (All GPUs, Vendor Collective)"},
    "transformer_virus":{"bin": "transformer_virus","args": [], "desc": "Transformer Virus (FP8/FP4 Engine)"},
    "llm_decode":       {"bin": "llm_decode",       "args": [], "desc": "LLM Decode (KV-Cache Gather and Projection)"},
    "llm_prefill":      {"bin": "llm_prefill",      "args": [], "desc": "LLM Prefill (Causal Attention and Projections)"},
    "kv_cache_churn":   {"bin": "kv_cache_churn",   "args": [], "desc": "KV Cache Churn (Paged/Ragged Cache Updates)"},
    "fused_attention":  {"bin": "fused_attention",  "args": [], "desc": "Fused Attention (Synthetic Path Proxy)"},
    "rope_stress":      {"bin": "rope_stress",      "args": [], "desc": "RoPE Stress (Synthetic Rotary-Math Proxy)"},
    "quantized_gemm":   {"bin": "quantized_gemm",   "args": [], "desc": "Quantized GEMM (Synthetic Projection Proxy)"},
    "serving_mix":      {"bin": "serving_mix",      "args": [], "desc": "Serving Mix (Synthetic Request-Pressure Proxy)"},
    "speculative_decode":{"bin": "speculative_decode","args": [], "desc": "Speculative Decode (Synthetic Draft/Verify Proxy)"},
    "moe_router":       {"bin": "moe_router",       "args": [], "desc": "MoE Router (Synthetic Top-K Routing Proxy)"},
    "transformer_train_step": {"bin": "transformer_train_step", "args": [], "desc": "Transformer Train Step (Forward/Backward Proxy)"},
    "allocation_fragmentation": {"bin": "allocation_fragmentation", "args": [], "desc": "Allocation Fragmentation (Synthetic Runtime Proxy)"},
    "graph_replay":      {"bin": "graph_replay",      "args": [], "desc": "Graph Replay (CUDA Graphs / HIP Graphs)"},
    "rag_embedding":    {"bin": "rag_embedding",    "args": [], "desc": "RAG Embedding (Synthetic Projection Proxy)"},
    "vision_encoder":   {"bin": "vision_encoder",   "args": [], "desc": "Vision Encoder (Synthetic Projection Proxy)"},
    "rt_virus":         {"bin": "rt_virus",         "args": [], "desc": "RT Virus (Ray Tracing BVH Stress)"},
    "media_enc_virus":  {"bin": "media_enc_virus",  "args": [], "desc": "Media Enc Virus (Fixed-Function Encoder)"}
}

SUITES = {
    "baseline": [
        "baseline_metrics"
    ],
    # About ten minutes at the default duration once kernels are built: idle
    # baseline, bandwidth against the datasheet, a march test for stuck and
    # coupled cells, a retention check, and one power-limited compute load.
    "quick": [
        "baseline_metrics", "memory_read", "march_test", "memory_retention",
        "tensor_virus"
    ],
    "core": [
        "voltage", "incinerator", "fp64_virus", "int_virus", 
        "mma_virus", "sfu_stress", "pulse_virus", "tensor_virus", 
        "transformer_virus", "omni_virus"
    ],
    "memory": [
        "memory_thermal_asym", "memory_cache_fracture", "memory_retention_bake",
        "memory_retention", "memory_bank_thrash", 
        "memory_write", "memory_write_agg", "memory_read", "memory_read_agg", 
        "cache_lat", "atomic_virus"
    ],
    "interconnect": [
        "tlb_avalanche", "scheduler", 
        "pcie_bandwidth", "p2p_thrasher", "p2p_matrix", "all_reduce", "nccl_all_reduce", "memory_pc_pingpong",
        "memory_tsv_thrasher"
    ],
    "diagnostics": [
        "march_test", "galpat", "memory_hammer", "memory_retention",
        "ras_validator"
    ],
    "fixedFunction": [
        "rt_virus", "media_enc_virus"
    ],
    "inference": [
        "llm_decode", "llm_prefill", "kv_cache_churn", "fused_attention",
        "rope_stress", "quantized_gemm", "serving_mix", "speculative_decode",
        "moe_router"
    ],
    "training": [
        "transformer_train_step"
    ],
    "runtime": [
        "allocation_fragmentation", "graph_replay"
    ],
    "ai_auxiliary": [
        "rag_embedding", "vision_encoder"
    ]
}

# These workloads require peer access or a multi-rank collective. Running
# them with one visible GPU produces a misleading zero result.
MIN_GPUS_FOR_TEST = {
    "p2p_thrasher": 2,
    "p2p_matrix": 2,
    "all_reduce": 2,
    "nccl_all_reduce": 2,
}

# Workloads whose copies have to agree on who takes part (a collective works only if every
# member calls it). Each copy is told the devices of the group and the name of the run.
COLLECTIVE_TESTS = {"nccl_all_reduce"}


def filter_gpu_compatible_tests(queue, available_gpu_count):
    """Return runnable tests and tests skipped for lack of visible GPUs."""
    runnable = []
    skipped = []
    for test_name in queue:
        required = MIN_GPUS_FOR_TEST.get(test_name, 1)
        if available_gpu_count < required:
            skipped.append((test_name, required))
        else:
            runnable.append(test_name)
    return runnable, skipped

def get_app_version():
    """Reads the version string from the VERSION file."""
    if is_frozen_app():
        # PyInstaller bundled location
        base_dir = sys._MEIPASS
    else:
        # Script location (pantheon.py is already in the base dir)
        base_dir = os.path.dirname(os.path.abspath(__file__))
        
    version_path = os.path.join(base_dir, "VERSION")
    try:
        with open(version_path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        return "vUnknown"

PANTHEON_VERSION = get_app_version()
COMMUNITY_URL = "https://github.com/pantheongpu/pantheon/discussions"

def tprint(*args, **kwargs):
    """Custom print function that automatically prepends a timestamp."""
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    msg = " ".join(str(a) for a in args)
    
    # Smart handling so structural newlines stay outside the timestamp
    if msg.startswith("\n"):
        msg = f"\n[{ts}] {msg[1:]}"
    else:
        msg = f"[{ts}] {msg}"
        
    builtins.print(msg, **kwargs)

def log(msg):
    tprint(f"[PANTHEON] {msg}")

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def rocm_bin_directories():
    """Return likely ROCm binary directories in preference order."""
    candidates = []
    for variable in ("ROCM_PATH", "HIP_PATH"):
        root = os.environ.get(variable, "").strip()
        if root:
            candidates.append(os.path.join(os.path.expanduser(root), "bin"))
    candidates.extend(("/opt/rocm/bin", "/opt/rocm/llvm/bin"))

    directories = []
    for candidate in candidates:
        normalized = os.path.abspath(candidate)
        if normalized not in directories and os.path.isdir(normalized):
            directories.append(normalized)
    return directories


def cuda_bin_directories():
    """Return standard CUDA toolkit bin directories, newest toolkit first."""
    candidates = []
    for variable in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(variable, "").strip()
        if root:
            candidates.append(os.path.join(os.path.expanduser(root), "bin"))
    candidates.append("/usr/local/cuda/bin")
    # Newest first, by version number rather than by string. Sorted as text,
    # "cuda-9.0" outranks "cuda-12.8" because '9' > '1', so a box carrying an
    # old toolkit alongside a current one would compile against the old one --
    # and on a recent part that means no matching architecture target at all.
    def toolkit_version(path):
        match = re.search(r"cuda-([0-9]+(?:\.[0-9]+)*)", path)
        if not match:
            return ()
        return tuple(int(part) for part in match.group(1).split("."))

    candidates.extend(sorted(glob.glob("/usr/local/cuda-*/bin"),
                             key=toolkit_version, reverse=True))

    directories = []
    for candidate in candidates:
        normalized = os.path.abspath(candidate)
        if normalized not in directories and os.path.isdir(normalized):
            directories.append(normalized)
    return directories


def augment_rocm_path():
    """Expose standard CUDA and ROCm tool locations to the runner and monitor."""
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    candidates = cuda_bin_directories() + rocm_bin_directories()
    additions = [directory for directory in candidates if directory not in path_entries]
    if additions:
        os.environ["PATH"] = os.pathsep.join(additions + path_entries)


def find_tool(name):
    augment_rocm_path()
    return shutil.which(name)


def path_component(value):
    safe = []
    for char in str(value):
        if char.isalnum() or char in ("-", "_", "."):
            safe.append(char)
        else:
            safe.append("_")
    return "".join(safe).strip("_") or "cache"

# --- System & GPU Info Gathering ---

def get_size(byte_count, suffix="B"):
    """Scale bytes to proper format"""
    factor = 1024
    for unit in ["", "K", "M", "G", "T", "P"]:
        if byte_count < factor:
            return f"{byte_count:.2f}{unit}{suffix}"
        byte_count /= factor

# --- Memory type and vendor, as declared by the board -------------------------
#
# The driver reports the memory vendor its VBIOS memory table was configured
# for: one value per board, chosen when the card was built. It is not a survey
# of the chips, so a repaired card fitted with another vendor's parts still
# reports the original (or whatever VBIOS the shop flashed). The field is
# therefore the DECLARED vendor; what the chips actually do is what the memory
# diagnostics measure.
#
# NVIDIA exposes it through the Resource Manager control API on /dev/nvidiactl
# (NV2080_CTRL_CMD_FB_GET_INFO_V2, indices RAM_TYPE and MEMORYINFO_VENDOR_ID),
# the same data GPU-Z shows on Windows. No root: the per-GPU node only has to
# be registered to the control fd first, or the driver refuses the device
# allocation with NV_ERR_INSUFFICIENT_PERMISSIONS. Verified on the proprietary
# and the open kernel modules, GDDR6, GDDR7, x86 and arm64. AMD publishes the
# vendor through amdgpu (rocm-smi --showmemvendor). Both use the JEDEC
# manufacturer codes below.

NVIDIA_MEMORY_TYPES = {
    0x01: "SDRAM", 0x02: "DDR1", 0x03: "SDDR2", 0x04: "GDDR2", 0x05: "GDDR3",
    0x06: "GDDR4", 0x07: "SDDR3", 0x08: "GDDR5", 0x09: "LPDDR2", 0x0C: "SDDR4",
    0x0D: "LPDDR4", 0x0E: "HBM1", 0x0F: "HBM2", 0x10: "GDDR5X", 0x11: "GDDR6",
    0x12: "GDDR6X", 0x13: "LPDDR5", 0x14: "HBM3", 0x15: "GDDR7", 0x16: "HBM4",
}
MEMORY_VENDOR_CODES = {
    0x1: "Samsung", 0x2: "Qimonda", 0x3: "Elpida", 0x4: "Etron", 0x5: "Nanya",
    0x6: "SK hynix", 0x7: "Mosel", 0x8: "Winbond", 0x9: "ESMT", 0xF: "Micron",
}
AMD_MEMORY_VENDOR_NAMES = {
    "samsung": "Samsung", "infineon": "Infineon", "elpida": "Elpida", "etron": "Etron",
    "nanya": "Nanya", "hynix": "SK hynix", "mosel": "Mosel", "winbond": "Winbond",
    "esmt": "ESMT", "micron": "Micron",
}
MEMORY_INFO_UNAVAILABLE = {"memory_type": "N/A", "memory_vendor": "N/A", "memory_vendor_source": "unavailable"}

_NV_IOCTL_MAGIC = ord("F")
_NV_ESC_REGISTER_FD, _NV_ESC_RM_FREE, _NV_ESC_RM_CONTROL, _NV_ESC_RM_ALLOC = 201, 0x29, 0x2A, 0x2B
_NV01_ROOT, _NV01_DEVICE_0, _NV20_SUBDEVICE_0 = 0x0, 0x80, 0x2080
_NV2080_CTRL_CMD_FB_GET_INFO_V2 = 0x20801303
_NV_FB_INFO_INDEX_RAM_TYPE, _NV_FB_INFO_INDEX_VENDOR_ID = 0x0D, 0x1C
# FB_GET_INFO_V2 carries a fixed-length list whose length has grown with the
# driver, and RM refuses a control whose parameters are not exactly the size its
# own header says, with NV_ERR_INVALID_ARGUMENT, before reading them. From
# NVIDIA's open-gpu-kernel-modules headers (NV2080_CTRL_FB_INFO_MAX_LIST_SIZE):
# 128 from 580, 57 on 560-575, 55 on 545-550, 54 on 525-535. Tried newest
# first; a wrong guess costs one rejected ioctl. Sending only the 580 size is
# why every Lambda host (570.148.08) reported the vendor as unavailable.
_NV_FB_INFO_LIST_SIZES = (0x80, 0x39, 0x37, 0x36)
_NV_ERR_INVALID_ARGUMENT = 0x1F


class _NVOS21_PARAMETERS(ctypes.Structure):  # RM alloc
    _fields_ = [("hRoot", ctypes.c_uint32), ("hObjectParent", ctypes.c_uint32), ("hObjectNew", ctypes.c_uint32),
                ("hClass", ctypes.c_uint32), ("pAllocParms", ctypes.c_uint64), ("paramsSize", ctypes.c_uint32),
                ("status", ctypes.c_uint32)]


class _NVOS54_PARAMETERS(ctypes.Structure):  # RM control
    _fields_ = [("hClient", ctypes.c_uint32), ("hObject", ctypes.c_uint32), ("cmd", ctypes.c_uint32),
                ("flags", ctypes.c_uint32), ("params", ctypes.c_uint64), ("paramsSize", ctypes.c_uint32),
                ("status", ctypes.c_uint32)]


class _NVOS00_PARAMETERS(ctypes.Structure):  # RM free
    _fields_ = [("hRoot", ctypes.c_uint32), ("hObjectParent", ctypes.c_uint32), ("hObjectOld", ctypes.c_uint32),
                ("status", ctypes.c_uint32)]


class _NV0080_ALLOC_PARAMETERS(ctypes.Structure):
    _fields_ = [("deviceId", ctypes.c_uint32), ("hClientShare", ctypes.c_uint32), ("hTargetClient", ctypes.c_uint32),
                ("hTargetDevice", ctypes.c_uint32), ("flags", ctypes.c_uint32), ("vaSpaceSize", ctypes.c_uint64),
                ("vaStartInternal", ctypes.c_uint64), ("vaLimitInternal", ctypes.c_uint64), ("vaMode", ctypes.c_uint32)]


class _NV2080_ALLOC_PARAMETERS(ctypes.Structure):
    _fields_ = [("subDeviceId", ctypes.c_uint32)]


class _NV2080_CTRL_FB_INFO(ctypes.Structure):
    _fields_ = [("index", ctypes.c_uint32), ("data", ctypes.c_uint32)]


_FB_GET_INFO_V2_PARAMS = {}


def _fb_get_info_v2_params(list_size):
    """NV2080_CTRL_FB_GET_INFO_V2_PARAMS for a driver whose list holds `list_size` entries."""
    if list_size not in _FB_GET_INFO_V2_PARAMS:
        _FB_GET_INFO_V2_PARAMS[list_size] = type(
            f"_NV2080_CTRL_FB_GET_INFO_V2_PARAMS_{list_size}", (ctypes.Structure,),
            {"_fields_": [("fbInfoListSize", ctypes.c_uint32),
                          ("fbInfoList", _NV2080_CTRL_FB_INFO * list_size)]})
    return _FB_GET_INFO_V2_PARAMS[list_size]


class _NV_IOCTL_REGISTER_FD(ctypes.Structure):
    _fields_ = [("ctl_fd", ctypes.c_int)]


def _nv_iowr(nr, size):
    return (3 << 30) | (size << 16) | (_NV_IOCTL_MAGIC << 8) | nr


def _nv_rm_alloc(ctl, root, parent, cls, params=None):
    request = _NVOS21_PARAMETERS(
        hRoot=root, hObjectParent=parent, hObjectNew=0, hClass=cls,
        pAllocParms=ctypes.addressof(params) if params is not None else 0,
        paramsSize=ctypes.sizeof(params) if params is not None else 0)
    fcntl.ioctl(ctl, _nv_iowr(_NV_ESC_RM_ALLOC, ctypes.sizeof(request)), request)
    if request.status:
        raise RuntimeError(f"RM alloc of class 0x{cls:x} failed with status 0x{request.status:x}")
    return request.hObjectNew


def decode_memory_info(ram_code, vendor_code):
    """Map the driver's RAM type and vendor codes to names; unknown codes stay visible as hex."""
    memory_type = NVIDIA_MEMORY_TYPES.get(ram_code, "N/A" if ram_code == 0 else f"type 0x{ram_code:x}")
    if vendor_code == 0xFFFFFFFF:
        vendor = "N/A"
    else:
        vendor = MEMORY_VENDOR_CODES.get(vendor_code, f"vendor 0x{vendor_code:x}")
    return memory_type, vendor


def nvidia_proc_bus_id(bus_id):
    """nvidia-smi prints 00000000:00:1E.0; /proc/driver/nvidia/gpus uses 0000:00:1e.0."""
    text = str(bus_id or "").strip().lower()
    if not text:
        return ""
    domain, _, rest = text.partition(":")
    return f"{domain[-4:].rjust(4, '0')}:{rest}" if rest else text


def nvidia_device_minor(bus_id, proc_root="/proc"):
    """The /dev/nvidia<N> minor and RM device id for a GPU, from its /proc entry."""
    info = os.path.join(proc_root, "driver", "nvidia", "gpus", nvidia_proc_bus_id(bus_id), "information")
    with open(info, encoding="utf-8") as handle:
        for line in handle:
            if line.lower().startswith("device minor"):
                return int(line.split(":", 1)[1].strip())
    raise ValueError(f"no Device Minor line in {info}")


def nvidia_memory_info(gpu_index, bus_id=None, dev_root="/dev", proc_root="/proc"):
    """Declared memory type and vendor of one NVIDIA GPU, or N/A with the reason."""
    if fcntl is None:
        return dict(MEMORY_INFO_UNAVAILABLE, memory_vendor_source="unavailable: not Linux")
    ctl = dev = None
    try:
        minor = gpu_index
        if bus_id:
            try:
                minor = nvidia_device_minor(bus_id, proc_root)
            except (OSError, ValueError):
                pass
        ctl = os.open(os.path.join(dev_root, "nvidiactl"), os.O_RDWR | os.O_CLOEXEC)
        dev = os.open(os.path.join(dev_root, f"nvidia{minor}"), os.O_RDWR | os.O_CLOEXEC)
        fcntl.ioctl(dev, _nv_iowr(_NV_ESC_REGISTER_FD, ctypes.sizeof(_NV_IOCTL_REGISTER_FD)),
                    _NV_IOCTL_REGISTER_FD(ctl_fd=ctl))
        root = _nv_rm_alloc(ctl, 0, 0, _NV01_ROOT)
        try:
            device = _nv_rm_alloc(ctl, root, root, _NV01_DEVICE_0,
                                  _NV0080_ALLOC_PARAMETERS(deviceId=minor, hClientShare=root))
            subdevice = _nv_rm_alloc(ctl, root, device, _NV20_SUBDEVICE_0, _NV2080_ALLOC_PARAMETERS(subDeviceId=0))
            for list_size in _NV_FB_INFO_LIST_SIZES:
                query = _fb_get_info_v2_params(list_size)(fbInfoListSize=2)
                query.fbInfoList[0].index = _NV_FB_INFO_INDEX_RAM_TYPE
                query.fbInfoList[1].index = _NV_FB_INFO_INDEX_VENDOR_ID
                control = _NVOS54_PARAMETERS(hClient=root, hObject=subdevice, cmd=_NV2080_CTRL_CMD_FB_GET_INFO_V2,
                                             flags=0, params=ctypes.addressof(query),
                                             paramsSize=ctypes.sizeof(query))
                fcntl.ioctl(ctl, _nv_iowr(_NV_ESC_RM_CONTROL, ctypes.sizeof(control)), control)
                if control.status != _NV_ERR_INVALID_ARGUMENT:
                    break
            if control.status:
                raise RuntimeError(f"FB_GET_INFO_V2 returned status 0x{control.status:x}")
            memory_type, vendor = decode_memory_info(query.fbInfoList[0].data, query.fbInfoList[1].data)
            return {"memory_type": memory_type, "memory_vendor": vendor, "memory_vendor_source": "nvidia-rm"}
        finally:
            release = _NVOS00_PARAMETERS(hRoot=root, hObjectParent=root, hObjectOld=root)
            try:
                fcntl.ioctl(ctl, _nv_iowr(_NV_ESC_RM_FREE, ctypes.sizeof(release)), release)
            except OSError:
                pass
    except Exception as error:  # an optional field must never take the run down
        return dict(MEMORY_INFO_UNAVAILABLE, memory_vendor_source=f"unavailable: {error}")
    finally:
        for handle in (dev, ctl):
            if handle is not None:
                os.close(handle)


# What an AMD tool prints for a value it does not have.
_AMD_NO_VALUE = ("", "n/a", "unknown")
AMD_DRIVER_PLACEHOLDER = "ROCm Driver"


def _json_from(text):
    """The JSON object in a tool's output, ignoring a warning line printed before it."""
    return json.loads(text[text.index("{"):] if "{" in text else text)


def amd_memory_info(card, vram=None):
    """Declared memory type and vendor of one AMD GPU.

    The vendor comes from a rocm-smi --showmemvendor --json card entry. rocm-smi
    does not know the memory type, so `vram` (the matching amd-smi entry from
    amd_smi_vram) supplies it, and the vendor when rocm-smi has none.
    memory_vendor_source names the tool each value came from.
    """
    raw = str(card.get("GPU memory vendor", "")).strip().lower()
    vendor = AMD_MEMORY_VENDOR_NAMES.get(raw, raw.title()) if raw not in _AMD_NO_VALUE else None
    sources = ["rocm-smi"] if vendor else []
    memory_type = None
    if vram:
        kind = str(vram.get("type", "")).strip()
        if kind.lower() not in _AMD_NO_VALUE:
            memory_type = kind
        smi_vendor = str(vram.get("vendor", "")).strip().lower()
        if vendor is None and smi_vendor not in _AMD_NO_VALUE:
            vendor = AMD_MEMORY_VENDOR_NAMES.get(smi_vendor, smi_vendor.title())
        if memory_type or (vendor and not sources):
            sources.append("amd-smi")
    if not vendor and not memory_type:
        return dict(MEMORY_INFO_UNAVAILABLE, memory_vendor_source="unavailable: rocm-smi reports no vendor")
    return {"memory_type": memory_type or "N/A", "memory_vendor": vendor or "N/A",
            "memory_vendor_source": "+".join(sources)}


# amd-smi answers all of this without waking a sleeping card; sysfs and rocm-smi return EBUSY for the same questions.
AMD_SMI_STATIC_FULL = ["amd-smi", "static", "--bus", "--vram", "--asic", "--ifwi", "--limit",
                       "--clock", "SYS", "MEM", "--json"]
AMD_SMI_STATIC_VRAM = ["amd-smi", "static", "--bus", "--vram", "--json"]


def _smi_value(node):
    """The number in an amd-smi value: 186, "2855 MHz" or {"value": 186, "unit": "W"}; None for N/A."""
    if isinstance(node, dict):
        node = node.get("value")
    if isinstance(node, bool) or node is None:
        return None
    if isinstance(node, (int, float)):
        return node
    match = re.search(r"-?\d+(?:\.\d+)?", str(node))
    if not match:
        return None
    number = float(match.group(0))
    return int(number) if number == int(number) else number


def _smi_level_max(levels):
    """The highest frequency in an amd-smi frequency_levels table, or None."""
    values = [_smi_value(level) for level in (levels or {}).values()] if isinstance(levels, dict) else []
    values = [value for value in values if value is not None]
    return max(values) if values else None


def amd_smi_vram():
    """Every AMD GPU's VRAM and rated limits from amd-smi static, one entry per GPU.

    Each entry is {"index", "bdf", "type", "vendor", "size_mb", ...} plus the rated facts a report publishes
    (bit_width, compute_units, max_pcie_width, max_pcie_speed, vbios_version, slowdown_temp, shutdown_temp,
    power_limit_enforced, max_graphics_clock, max_memory_clock) where this amd-smi release prints them, None
    where it does not. Empty when amd-smi is not installed or fails, so the rocm-smi path alone still answers.
    """
    if not find_tool("amd-smi"):
        return []
    data = None
    for argv in (AMD_SMI_STATIC_FULL, AMD_SMI_STATIC_VRAM):   # an older amd-smi may not know every flag
        try:
            data = _json_from(subprocess.check_output(argv, encoding="utf-8", stderr=subprocess.DEVNULL))
            break
        except Exception:
            continue
    if data is None:
        return []
    try:
        gpus = data["gpu_data"] if isinstance(data, dict) else data
        entries = []
        for position, gpu in enumerate(gpus):
            vram = gpu.get("vram") or {}
            size = vram.get("size")
            bus = gpu.get("bus") or {}
            limit = gpu.get("limit") or {}
            clock = gpu.get("clock") or {}
            entries.append({
                "index": gpu.get("gpu", position),
                "bdf": str(bus.get("bdf", "")).strip().lower(),
                "type": vram.get("type", ""),
                "vendor": vram.get("vendor", ""),
                "size_mb": size.get("value") if isinstance(size, dict) else None,
                "bit_width": _smi_value(vram.get("bit_width")),
                "compute_units": _smi_value((gpu.get("asic") or {}).get("num_compute_units")),
                "max_pcie_width": _smi_value(bus.get("max_pcie_width")),
                "max_pcie_speed": _smi_value(bus.get("max_pcie_speed")),
                "vbios_version": ((gpu.get("ifwi") or {}).get("part_number") or None),
                "slowdown_temp": next((value for value in (_smi_value(limit.get("slowdown_hotspot_temperature")),
                                                           _smi_value(limit.get("slowdown_edge_temperature")))
                                       if value is not None), None),
                "shutdown_temp": next((value for value in (_smi_value(limit.get("shutdown_hotspot_temperature")),
                                                           _smi_value(limit.get("shutdown_edge_temperature")))
                                       if value is not None), None),
                "power_limit_enforced": _smi_value((limit.get("ppt0") or {}).get("socket_power_limit")),
                "max_graphics_clock": _smi_level_max((clock.get("sys") or {}).get("frequency_levels")),
                "max_memory_clock": _smi_level_max((clock.get("mem") or {}).get("frequency_levels")),
            })
        return entries
    except Exception:
        return []


def amd_device_specs(card, index, smi_entry=None, pci_root=SYSFS_PCI_ROOT, drm_root=SYSFS_DRM_ROOT):
    """The rated limits and settings of one AMD card, for gpu_static_info.

    `card` is the rocm-smi entry, `smi_entry` the matching amd_smi_vram entry. amd-smi supplies most of it; sysfs
    fills the VBIOS version, the default power cap and the NUMA node. Every DEVICE_SPEC_KEYS key is present and
    anything nothing could read is "N/A", never a guess.
    """
    specs = {key: "N/A" for key in DEVICE_SPEC_KEYS}
    entry = smi_entry or {}
    found = {
        "max_graphics_clock_mhz": entry.get("max_graphics_clock"),
        "max_memory_clock_mhz": entry.get("max_memory_clock"),
        "memory_bus_width_bits": entry.get("bit_width"),
        "pcie_max_gen": PCIE_GENERATIONS.get(float(entry["max_pcie_speed"])) if entry.get("max_pcie_speed") else None,
        "pcie_max_width": entry.get("max_pcie_width"),
        "compute_units": entry.get("compute_units"),
        "vbios_version": entry.get("vbios_version"),
        "power_limit_enforced": entry.get("power_limit_enforced"),
        "temp_slowdown_c": entry.get("slowdown_temp"),
        "temp_shutdown_c": entry.get("shutdown_temp"),
    }
    bus = str(card.get("PCI Bus", "")).strip().lower() or entry.get("bdf") or None
    device_dir = amd_device_dir(bus, rank=index, drm_root=drm_root, pci_root=pci_root)
    if device_dir:
        found["vbios_version"] = found["vbios_version"] or _sysfs_text(os.path.join(device_dir, "vbios_version"))
        hwmons = sorted(glob.glob(os.path.join(device_dir, "hwmon", "hwmon*")))
        if hwmons:
            microwatts = _sysfs_number(os.path.join(hwmons[0], "power1_cap_default"))
            if microwatts:
                found["power_limit_default"] = round(microwatts / 1e6, 1)
    node = numa_node_of(bus, pci_root)
    if node is not None:
        found["numa_node"] = node
    for key, value in found.items():
        if value not in (None, ""):
            specs[key] = value
    return specs


def match_amd_smi_vram(card, index, entries):
    """The amd-smi entry that describes this rocm-smi card, or None.

    Matched by PCI address, which both tools print. Without one, the entry at the
    same index is used only when its VRAM size equals rocm-smi's: the two tools
    number devices independently, and a wrong match would publish another card's
    memory type.
    """
    bus = str(card.get("PCI Bus", "")).strip().lower()
    if bus and any(entry["bdf"] for entry in entries):
        return next((entry for entry in entries if entry["bdf"] == bus), None)
    try:
        total_mb = int(card.get("VRAM Total Memory (B)", "")) // (1024 * 1024)
    except (TypeError, ValueError):
        return None
    return next((entry for entry in entries if entry["index"] == index and entry["size_mb"] == total_mb), None)


def rocm_driver_version():
    """The amdgpu driver version rocm-smi reports, or the "ROCm Driver" placeholder.

    The placeholder names a stack, not a version, and the website treats it as no
    value; it is kept only for a tool that cannot say.
    """
    try:
        version = str(_json_from(subprocess.check_output(
            ["rocm-smi", "--showdriverversion", "--json"], encoding="utf-8", stderr=subprocess.DEVNULL)
        )["system"]["Driver version"]).strip()
    except Exception:
        return AMD_DRIVER_PLACEHOLDER
    return version or AMD_DRIVER_PLACEHOLDER


# What nvidia-smi prints instead of a value. "[N/A]" is the common one for a field
# the driver cannot read, and it is not "[Not Supported]".
SMI_PLACEHOLDERS = ("", "n/a", "[n/a]", "not supported", "[not supported]", "[unknown error]")


def smi_present(value):
    """Whether nvidia-smi printed a value rather than one of its placeholders."""
    return str(value).strip().lower() not in SMI_PLACEHOLDERS


def smi_number(value):
    """A number nvidia-smi printed, or "N/A" for a placeholder it printed instead."""
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return "N/A"


def get_gpu_static_info(platform_name=None):
    """Detects static GPU details (Name, VRAM, Driver, TDP) via CLI tools."""
    if platform_name == "MOCK":
        return [{
            "id": 0,
            "type": "MOCK",
            "manufacturer": "Pantheon",
            "name": "Mock GPU",
            "memory_total": "2048 MB",
            "driver_version": "Mock",
            "power_limit": "N/A",
            "uuid": "MOCK-GPU-0",
            "serial": "Mock",
            "memory_type": "Mock",
            "memory_vendor": "Mock",
            "memory_vendor_source": "mock"
        }]

    gpu_list = []
    
    # 1. Try NVIDIA
    if platform_name in (None, "CUDA") and find_tool("nvidia-smi"):
        try:
            cmd = ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version,power.limit,uuid,serial,pci.bus_id", "--format=csv,noheader,nounits"]
            out = subprocess.check_output(cmd, encoding="utf-8").strip()

            vendor_out = subprocess.check_output(["nvidia-smi", "-q"], encoding="utf-8")
            vendors = [line.split(":")[-1].strip() for line in vendor_out.split('\n') if "Subsystem Vendor" in line]

            for i, line in enumerate(out.split('\n')):
                parts = line.split(", ")
                if len(parts) < 7:
                    continue
                # One card at a time. A single unreadable field used to raise
                # inside the loop's shared try and discard the whole list, so a
                # power limit printed as "[N/A]" on one GPU left the report with
                # no GPU identity for any of them.
                try:
                    entry = {
                        "id": int(parts[0]),
                        "type": "NVIDIA",
                        "manufacturer": vendors[i] if i < len(vendors) else "NVIDIA",
                        "name": parts[1],
                        "memory_total": f"{parts[2]} MB",
                        "driver_version": parts[3],
                        "power_limit": smi_number(parts[4]),
                        "uuid": parts[5],
                        "serial": parts[6] if smi_present(parts[6]) else "Unknown"
                    }
                    entry.update(nvidia_memory_info(int(parts[0]), parts[7] if len(parts) > 7 else None))
                    entry.update(nvidia_device_specs(int(parts[0]), parts[7] if len(parts) > 7 else None))
                except Exception as e:
                    print(f"[PANTHEON DEBUG] Skipping unparseable NVIDIA GPU line {line!r}: {e}")
                    continue
                gpu_list.append(entry)
        except Exception as e: 
            print(f"[PANTHEON DEBUG] NVIDIA parsing failed: {e}")

    # 2. Try AMD
    if platform_name in (None, "HIP") and find_tool("rocm-smi") and not gpu_list:
        try:
            out = subprocess.check_output([
                "rocm-smi",
                "--showproductname",
                "--showmeminfo", "vram",
                "--showmaxpower",
                "--showserial",
                "--showuniqueid",
                "--showmemvendor",
                "--showbus",
                "--json"
            ], encoding="utf-8")
            data = json.loads(out)
            driver_version = rocm_driver_version()
            vram_entries = amd_smi_vram()
            for key, val in data.items():
                if not key.startswith("card"): continue
                idx = int(key.replace("card", ""))
                name = val.get("Card Series", "Unknown AMD GPU")
                vram = val.get("VRAM Total Memory (B)", "0")
                if vram != "0":
                    vram = f"{int(vram) // (1024*1024)} MB"

                # Extract AMD Power Limit
                pwr_limit = "N/A"
                for k, v in val.items():
                    if "Max Graphics Package Power" in k or "Max Power Limit" in k or "Power Cap" in k:
                        try: pwr_limit = float(v); break
                        except: pass
               
                # Extract Serial and Unique ID
                serial = val.get("Serial Number", "Unknown")
                uuid = val.get("Unique ID", "Unknown")

                # Extract AMD OEM
                manufacturer = "AMD"
                if "Oem id" in val:
                    manufacturer = val["Oem id"]

                entry = {
                    "id": idx,
                    "type": "AMD",
                    "manufacturer": manufacturer,
                    "name": name,
                    "memory_total": vram,
                    "driver_version": driver_version,
                    "power_limit": pwr_limit,
                    "uuid": uuid,
                    "serial": serial
                }
                smi_entry = match_amd_smi_vram(val, idx, vram_entries)
                entry.update(amd_memory_info(val, smi_entry))
                entry.update(amd_device_specs(val, idx, smi_entry))
                gpu_list.append(entry)
        except: pass

    return gpu_list

def get_toolkit_version(platform_name):
    """Get CUDA or ROCm/HIP version."""
    version = "Unknown"
    if platform_name == "CUDA":
        try:
            out = subprocess.check_output(["nvcc", "--version"], encoding="utf-8")
            for line in out.split('\n'):
                if "release" in line:
                    version = line.split("release ")[1].split(",")[0]
        except: pass
    elif platform_name == "HIP":
        try:
            # Try to read local version file common on ROCm installs
            if os.path.exists("/opt/rocm/.info/version"):
                with open("/opt/rocm/.info/version") as f:
                    version = f.read().strip()
            else:
                out = subprocess.check_output([find_tool("hipcc") or "hipcc", "--version"], encoding="utf-8")
                version = "HIPCC Detected"
        except: pass
    return version

RUN_SETTING_ENV = "PANTHEON_RUN_SETTING"
RUN_SETTING_MAX_CHARS = 200


def run_setting(environ=None):
    """The setting the operator says the card is run at, or None.

    A locked graphics clock (nvidia-smi -lgc), a chosen memory clock level or any other change of how the card is set cannot be read back
    from the card: NVML has no query for a locked clock. So the operator declares it, in words, with PANTHEON_RUN_SETTING, and Pantheon writes
    the text into every report of the run as "run_setting". It is what was declared, not what was measured; the clocks the run actually saw
    are in the report next to it. A report without the key ran at the settings the card shipped with. A lowered power limit needs no
    declaration: the report records the enforced and the default limit.

    Whitespace is collapsed, control characters are dropped and the text is cut at RUN_SETTING_MAX_CHARS characters.
    """
    raw = (environ if environ is not None else os.environ).get(RUN_SETTING_ENV, "")
    text = " ".join("".join(ch for ch in str(raw) if ch.isprintable() or ch.isspace()).split())
    return text[:RUN_SETTING_MAX_CHARS].rstrip() or None


# What the run executed inside of. A card behind a hypervisor or in a container is not the same measurement as a
# bare-metal one (a virtual GPU hides counters, a hypervisor adds launch latency), so the report says which it was.
# Names only: systemd-detect-virt prints short lowercase words (letters and hyphens), and anything else, such as
# an address or a path, is dropped rather than published.
VIRT_NAME = re.compile(r"[a-z][a-z-]{0,31}")


def systemd_virt(flag, run=subprocess.run, which=shutil.which):
    """What `systemd-detect-virt <flag>` says ("kvm", "amazon", "docker", "none"), None when it cannot say.

    It exits 1 and prints "none" on a host with nothing to detect, so a failing exit status is not an error here.
    The output is kept only when it looks like one of its short names.
    """
    if not which("systemd-detect-virt"):
        return None
    try:
        result = run(["systemd-detect-virt", flag], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                     universal_newlines=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    text = (result.stdout or "").strip().lower()
    return text if VIRT_NAME.fullmatch(text) else None


def cpuinfo_hypervisor(path="/proc/cpuinfo"):
    """True when the x86 "hypervisor" cpu flag is set, False when the flags line lacks it, None when unknown.

    arm64 kernels print no flags line, and an unreadable file says nothing either.
    """
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.lower().startswith("flags"):
                    return "hypervisor" in line.partition(":")[2].split()
    except OSError:
        pass
    return None


def container_marker(roots=("/.dockerenv", "/run/.containerenv")):
    """"docker" or "podman" from the marker file the runtime leaves in the container, None when there is none."""
    for path, name in zip(roots, ("docker", "podman")):
        if os.path.exists(path):
            return name
    return None


def mps_daemon_running(proc_root="/proc"):
    """True when an nvidia-cuda-mps process exists, False when none does, None where /proc cannot be listed.

    The kernel cuts a process name to 15 characters, so nvidia-cuda-mps-control and -server both read
    "nvidia-cuda-mps". A run inside a container sees only that container's processes.
    """
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return None
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(os.path.join(proc_root, entry, "comm"), encoding="utf-8", errors="replace") as handle:
                if handle.read().strip().startswith("nvidia-cuda-mps"):
                    return True
        except OSError:
            continue
    return False


def run_environment(virt=systemd_virt, hypervisor=cpuinfo_hypervisor, marker=container_marker, mps=mps_daemon_running):
    """What the run executed inside of, for the report's `environment` key.

    virtualization: the hypervisor's name ("kvm", "amazon", "microsoft"), "none" on bare metal, "vm" when only the
      cpu flag says there is one, "N/A" when nothing could tell. container: the runtime's name or "none".
    mps_running: whether an NVIDIA MPS daemon was running. Nothing here names the host: no host name, address or path.
    """
    vm = virt("--vm")
    if vm is None:
        flag = hypervisor()
        vm = "N/A" if flag is None else ("vm" if flag else "none")
    container = virt("--container")
    if container is None:
        container = marker() or "N/A"
    running = mps()
    return {"virtualization": vm, "container": container, "mps_running": "N/A" if running is None else running}


def get_system_snapshot(platform_name):
    """Aggregates all system info into a dictionary.

    Reports built from this snapshot are committed to the public website
    repository, so it must never include host identifiers such as the
    hostname or IP address.
    """
    snapshot = {
        "pantheon_version": PANTHEON_VERSION,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "os_info": {
            "system": platform.system(),
            "release": platform.release(), # Kernel Version
            "version": platform.version(),
            "arch": platform.machine(),
        },
        "cpu_info": "psutil_missing",
        "ram_info": "psutil_missing",
        "gpu_static_info": visible_gpu_static_info(get_gpu_static_info(platform_name)),
        "toolkit_version": get_toolkit_version(platform_name),
        "environment": run_environment(),
    }

    declared_setting = run_setting()
    if declared_setting:
        snapshot["run_setting"] = declared_setting

    if psutil:
        vm = psutil.virtual_memory()
        snapshot["cpu_info"] = {
            "model": get_cpu_model(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "freq": f"{psutil.cpu_freq().current:.2f}Mhz" if psutil.cpu_freq() else "N/A"
        }
        snapshot["ram_info"] = {
            "total": get_size(vm.total),
            "available": get_size(vm.available)
        }

    return snapshot


def get_cpu_model(cpuinfo_path="/proc/cpuinfo"):
    """The host CPU's product name, or "N/A".

    Two runs of one GPU on different host CPUs can differ on launch-bound
    workloads, so the host has to be identifiable. x86 kernels publish the name
    as "model name" in /proc/cpuinfo; arm64 kernels do not, and lscpu derives
    the core design from the implementer and part codes instead.
    """
    try:
        with open(cpuinfo_path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                key, _, value = line.partition(":")
                if key.strip().lower() == "model name" and value.strip():
                    return " ".join(value.split())
    except OSError:
        pass
    if shutil.which("lscpu"):
        try:
            listing = subprocess.run(["lscpu"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     universal_newlines=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            listing = ""
        for line in listing.splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "Model name" and value.strip() not in ("", "-"):
                return " ".join(value.split())
    return platform.processor() or "N/A"


def write_incremental_workload_reports(snapshot, rows, run_id, sequence):
    """Publish atomically completed workload rows for incremental consumers.

    Each file is a complete report for one workload/GPU pair.  This lets the
    website importer publish finished work while the overall ``--test all``
    run is still active.  A report is never written with a partial row, and
    the final aggregate report remains the source of record at the end.
    """
    ensure_dir(DATABASE_DIR)
    for row in rows:
        test_name = path_component(str(row.get("Test Name", "unknown")))
        gpu_id = row.get("GPU ID", 0)
        filename = (
            f"pantheon_report_{run_id}_{sequence:04d}_{test_name}_gpu{gpu_id}.json"
        )
        payload = dict(snapshot)
        payload["run_id"] = run_id
        payload["record_kind"] = "completed_workload"
        payload["run_status"] = "complete"
        payload["completed_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        payload["test_results"] = [row]

        target = os.path.join(DATABASE_DIR, filename)
        temporary = f"{target}.tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=4, cls=NumpyEncoder, allow_nan=False)
        os.replace(temporary, target)
        log(f"Incremental report saved: {target}")

# --- Core Logic ---

def detect_platform(preferred="auto"):
    augment_rocm_path()
    if preferred != "auto":
        return preferred.upper()

    # 1. The backend named by the environment. An installation whose workloads
    #    were compiled ahead of time (see --build-only) has no compiler on the
    #    PATH at run time, so a module file or a wrapper names the backend here.
    requested = os.environ.get("PANTHEON_PLATFORM", "").strip().lower()
    if requested and requested != "auto":
        if requested not in ("cuda", "hip", "mock"):
            print(f"[ERROR] PANTHEON_PLATFORM={requested!r}: expected cuda, hip or mock.")
            sys.exit(1)
        return requested.upper()

    # 2. Force Mock Mode via Environment Variable (for CI)
    if os.environ.get("PANTHEON_MOCK") == "1":
        return "MOCK"
    
    # 3. Try Auto-Detect. Prefer the compiler matching the detected GPU vendor
    # when both CUDA and HIP toolchains are installed.
    has_nvcc = find_tool("nvcc") is not None
    has_hipcc = find_tool("hipcc") is not None
    has_nvidia_gpu = find_tool("nvidia-smi") is not None
    has_amd_gpu = find_tool("rocm-smi") is not None or find_tool("amd-smi") is not None

    if has_nvidia_gpu and has_nvcc:
        return "CUDA"
    if has_amd_gpu and has_hipcc:
        return "HIP"
    if has_nvcc:
        return "CUDA"
    if has_hipcc:
        return "HIP"
    
    # 4. A GPU is present but its compiler is not. Do not quietly simulate.
    #
    # The mock backend runs every workload on the CPU. It still prints
    # throughput, still writes a report, and still reaches a HEALTHY verdict,
    # while the GPU sits at idle temperature the whole time -- so a run that
    # measured nothing looks very much like a run that measured something.
    # That is worth an error rather than a warning line in a long log: on a
    # machine with no GPU at all the fallback is genuinely useful, but here it
    # can only mislead. PANTHEON_PLATFORM and --platform were handled above,
    # so an installation with precompiled workloads and no compiler still runs.
    if has_nvidia_gpu or has_amd_gpu:
        vendor, compiler = ("NVIDIA", "nvcc") if has_nvidia_gpu else ("AMD", "hipcc")
        print(f"[ERROR] {vendor} GPU detected, but {compiler} was not found.")
        print("        Searched PATH and:")
        for directory in (cuda_bin_directories() if has_nvidia_gpu
                          else rocm_bin_directories()):
            print(f"          {directory}")
        if has_nvidia_gpu:
            print("        Set CUDA_HOME to the toolkit root, or add its bin")
            print("        directory to PATH, then run again.")
        else:
            print("        Set ROCM_PATH to the ROCm root, or add its bin")
            print("        directory to PATH, then run again.")
        print("        To measure the CPU mock deliberately, pass --platform mock.")
        sys.exit(1)

    # 5. No GPU at all. The mock backend is the useful answer here.
    if find_tool("g++"):
        print("[PANTHEON] Warning: No GPU compiler found. Defaulting to CPU Mock mode.")
        return "MOCK"
        
    return "UNKNOWN"


def normalize_cuda_arch(value):
    """The target name for a compute capability: '9.0', 'sm_90' and '90' all give '90'.

    A suffix written by the user is kept; otherwise cuda_arch_suffix() adds it.
    """
    text = str(value or "").strip().lower()
    if text.startswith("sm_"):
        text = text[3:]
    text = text.replace(".", "")
    if not text:
        return ""
    if not re.fullmatch(r"[0-9]+[a-z]?", text):
        print(f"[ERROR] PANTHEON_CUDA_ARCH={value!r}: expected a compute capability such as 8.0, sm_90 or 120.")
        sys.exit(1)
    return text


_CUDA_ARCH_SUFFIX_CACHE = {}


def cached_cuda_arch_suffix(arch):
    """The suffix of an existing build for this architecture, or None.

    A node that runs workloads compiled elsewhere (see --build-only) has no
    nvcc to probe, so the suffix is read from what the build wrote: the
    per-target directory under the cache root, or the target recorded in the
    source tree's build cache file.
    """
    version_dir = os.path.join(build_cache_root(), path_component(PANTHEON_VERSION))
    for suffix in ("a", ""):
        marker = os.path.join(version_dir, f"cuda-{path_component(arch + suffix)}",
                              ".pantheon_build_cache.json")
        if os.path.isfile(marker):
            return suffix
    try:
        with open(os.path.join(SOURCE_BUILD_DIR, ".pantheon_build_cache.json"),
                  "r", encoding="utf-8") as f:
            target = json.load(f).get("target", "")
    except (OSError, ValueError):
        return None
    for suffix in ("a", ""):
        if target == arch + suffix:
            return suffix
    return None


def cuda_arch_suffix(arch):
    """The family-specific ("a") suffix for a compute capability, or "".

    Some architectures expose their matrix-core instructions only under the
    "a" suffix -- sm_90a, and the Blackwell targets. Which suffixes exist
    depends on the toolkit as well as the architecture, so the Makefile and
    this function ask nvcc instead of carrying a list.

    The value is part of the build cache key, so it has to be the same at
    build time and at run time. With nvcc present it comes from the probe. On
    a node that only runs precompiled workloads there is no nvcc, so it comes
    from the cache directory the build wrote. With neither, sm_90 keeps the
    "a" it always had and nothing else is assumed.
    """
    nvcc = find_tool("nvcc")
    if not nvcc:
        cached = cached_cuda_arch_suffix(arch)
        if cached is not None:
            return cached
        return "a" if arch == "90" else ""

    if arch in _CUDA_ARCH_SUFFIX_CACHE:
        return _CUDA_ARCH_SUFFIX_CACHE[arch]
    try:
        with tempfile.TemporaryDirectory() as tmp:
            probe = os.path.join(tmp, "probe.cu")
            open(probe, "w", encoding="utf-8").close()
            subprocess.check_call(
                [nvcc, f"--gpu-architecture=sm_{arch}a", "-ptx",
                 probe, "-o", os.path.join(tmp, "probe.ptx")],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        suffix = "a"
    except Exception:
        suffix = ""
    _CUDA_ARCH_SUFFIX_CACHE[arch] = suffix
    return suffix


def detect_build_target(platform_name):
    """Mirror the Makefile's architecture target selection for cache safety."""
    if platform_name == "CUDA":
        # A build node without a GPU names the target through the environment
        # (see --build-only); otherwise it is read from the card that is present.
        requested = normalize_cuda_arch(os.environ.get("PANTHEON_CUDA_ARCH", ""))
        if requested:
            if requested[-1].isdigit():
                requested += cuda_arch_suffix(requested)
            return requested
        detected_arch = ""
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                encoding="utf-8",
                stderr=subprocess.DEVNULL,
            )
            detected_arch = out.splitlines()[0].strip().replace(".", "")
        except:
            detected_arch = ""
        detected_arch = detected_arch or "86"
        return detected_arch + cuda_arch_suffix(detected_arch)

    if platform_name == "HIP":
        target_gfx = os.environ.get("TARGET_GFX", "").strip()
        if target_gfx:
            match = re.search(r"\bgfx[0-9a-z]+", target_gfx, flags=re.IGNORECASE)
            return match.group(0).lower() if match else target_gfx
        for cmd in (["amdgpu-arch"], ["rocm_agent_enumerator"]):
            try:
                executable = find_tool(cmd[0])
                if not executable:
                    continue
                out = subprocess.check_output([executable], encoding="utf-8", stderr=subprocess.DEVNULL)
                for line in out.splitlines():
                    line = line.strip()
                    match = re.search(r"\bgfx[0-9a-z]+", line, flags=re.IGNORECASE)
                    if match and match.group(0).lower() != "gfx000":
                        return match.group(0).lower()
            except:
                pass
        return "gfx942"

    return "mock"


def build_cache_root():
    """Return the root for persistent compiled workload binaries."""
    override = os.environ.get("PANTHEON_BUILD_CACHE_DIR", "").strip()
    if override:
        return os.path.abspath(os.path.expanduser(override))
    if is_packaged_app():
        cache_home = os.environ.get("XDG_CACHE_HOME", "").strip()
        if not cache_home:
            cache_home = os.path.join(os.path.expanduser("~"), ".cache")
        return os.path.abspath(os.path.join(cache_home, "pantheongpu", "builds"))
    return SOURCE_BUILD_DIR


def configure_build_directory(platform_name):
    """Select the build directory for this platform/target before cache checks."""
    global BUILD_DIR, BUILD_CACHE_FILE

    if is_packaged_app() or os.environ.get("PANTHEON_BUILD_CACHE_DIR", "").strip():
        target = path_component(detect_build_target(platform_name))
        platform_part = path_component(platform_name.lower())
        version_part = path_component(PANTHEON_VERSION)
        BUILD_DIR = os.path.join(build_cache_root(), version_part, f"{platform_part}-{target}")
    else:
        BUILD_DIR = SOURCE_BUILD_DIR

    BUILD_CACHE_FILE = os.path.join(BUILD_DIR, ".pantheon_build_cache.json")
    return BUILD_DIR


def iter_build_inputs():
    """Files that should invalidate cached kernel binaries when changed."""
    paths = [os.path.join(BASE_DIR, "Makefile")]
    patterns = ("*.cpp", "*.h", "*.hpp", "*.cuh")
    for pattern in patterns:
        paths.extend(glob.glob(os.path.join(KERNEL_DIR, "**", pattern), recursive=True))
    return sorted(path for path in paths if os.path.isfile(path))


def build_inputs_digest():
    digest = hashlib.sha256()
    for path in iter_build_inputs():
        rel_path = os.path.relpath(path, BASE_DIR).replace(os.sep, "/")
        digest.update(rel_path.encode("utf-8"))
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def expected_build_binaries():
    return sorted({
        os.path.join(BUILD_DIR, config["bin"])
        for config in TEST_REGISTRY.values()
    })


def build_cache_key(platform_name):
    return {
        "platform": platform_name,
        "target": detect_build_target(platform_name),
        "target_gfx": os.environ.get("TARGET_GFX", ""),
        "enable_hiprt": os.environ.get("ENABLE_HIPRT", ""),
        "inputs_digest": build_inputs_digest(),
        "binaries": [os.path.basename(path) for path in expected_build_binaries()],
    }


def is_build_cache_current(platform_name):
    try:
        with open(BUILD_CACHE_FILE, "r", encoding="utf-8") as f:
            cached = json.load(f)
    except:
        return False

    if cached != build_cache_key(platform_name):
        return False

    return all(os.path.isfile(path) and os.access(path, os.X_OK) for path in expected_build_binaries())


def write_build_cache(platform_name):
    ensure_dir(BUILD_DIR)
    with open(BUILD_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(build_cache_key(platform_name), f, indent=2, sort_keys=True)


def stale_workload_binaries():
    """Workload binaries in BUILD_DIR that are older than what they are built from.

    Only meaningful after a failed `make -k`: make rebuilds an out-of-date
    binary or fails, so a binary that is older than its source, the Makefile
    or a shared header is one whose rebuild failed. Maps the binary name to
    the file that is newer.
    """
    shared = [os.path.join(BASE_DIR, "Makefile")]
    for pattern in ("*.h", "*.hpp", "*.cuh"):
        shared.extend(glob.glob(os.path.join(KERNEL_DIR, "common", "**", pattern), recursive=True))
    sources = {}
    for path in glob.glob(os.path.join(KERNEL_DIR, "**", "*.cpp"), recursive=True):
        if os.path.relpath(path, KERNEL_DIR).split(os.sep)[0] != "common":
            sources[os.path.splitext(os.path.basename(path))[0]] = path
    stale = {}
    for name in {config["bin"] for config in TEST_REGISTRY.values()}:
        binary = os.path.join(BUILD_DIR, name)
        try:
            built = os.path.getmtime(binary)
        except OSError:
            continue
        inputs = list(shared)
        if name in sources:
            inputs.append(sources[name])
        for path in inputs:
            try:
                if os.path.getmtime(path) > built:
                    stale[name] = os.path.relpath(path, BASE_DIR).replace(os.sep, "/")
                    break
            except OSError:
                continue
    return stale


def build_kernels(platform):
    configure_build_directory(platform)
    try:
        ensure_dir(BUILD_DIR)
    except PermissionError:
        print(f"[ERROR] Cannot write Pantheon build cache: {BUILD_DIR}")
        print("        Re-run with sudo, or set PANTHEON_BUILD_CACHE_DIR to a writable directory.")
        sys.exit(1)

    if is_build_cache_current(platform):
        log(f"Detected Platform: {platform}. Kernel build cache is current at {BUILD_DIR}; skipping compilation.")
        return {}

    log(f"Detected Platform: {platform}. Compiling kernels into {BUILD_DIR}...")
    # Keep building independent targets after a compiler error. A single
    # vendor-specific or optional workload must not prevent the rest of the
    # selected suite from being available.
    cmd = ["make", "-k", f"PLATFORM={platform}", f"BUILD_DIR={BUILD_DIR}"]
    if platform == "CUDA":
        # The Makefile detects the target with nvidia-smi too; passing the
        # runner's choice keeps both the same, also on a build node without a
        # GPU where PANTHEON_CUDA_ARCH names the target.
        cmd.append(f"DETECTED_ARCH={detect_build_target(platform)}")
    if platform == "HIP":
        hipcc = find_tool("hipcc")
        if not hipcc:
            print("[ERROR] AMD GPU detected, but hipcc was not found.")
            print("        Install the ROCm HIP compiler or add its bin directory to PATH.")
            print("        Pantheon also searches $ROCM_PATH/bin, $HIP_PATH/bin, and /opt/rocm/bin.")
            sys.exit(1)
        target_gfx = detect_build_target(platform)
        cmd.extend([f"HIPCC={hipcc}", f"TARGET_GFX={target_gfx}"])
        rocm_path = os.environ.get("ROCM_PATH", "").strip()
        if not rocm_path:
            rocm_path = os.path.dirname(os.path.dirname(os.path.realpath(hipcc)))
        cmd.append(f"ROCM_PATH={rocm_path}")
    # Add cwd=BASE_DIR to force execution in the correct folder
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, cwd=BASE_DIR)
    if result.returncode != 0:
        build_log = os.path.join(BUILD_DIR, "build.log")
        with open(build_log, "w", encoding="utf-8") as handle:
            handle.write(result.stdout or "")
            if result.stderr:
                handle.write("\n--- stderr ---\n")
                handle.write(result.stderr)

        stale = stale_workload_binaries()
        unavailable = {}
        for test_name, config in TEST_REGISTRY.items():
            binary = os.path.join(BUILD_DIR, config["bin"])
            if not (os.path.isfile(binary) and os.access(binary, os.X_OK)):
                unavailable[test_name] = (
                    f"Compilation did not produce {config['bin']}. "
                    f"See {build_log} for compiler output."
                )
            elif config["bin"] in stale:
                # An older binary is still on disk, but the source it was
                # built from has changed and its rebuild failed. Running it
                # would measure code nobody asked for, and the cache would
                # call it current.
                unavailable[test_name] = (
                    f"Compilation of {config['bin']} failed, and the binary left in "
                    f"{BUILD_DIR} is older than its source ({stale[config['bin']]}). "
                    f"See {build_log} for compiler output."
                )
        if not unavailable:
            # `make -k` can return non-zero after an optional target fails
            # even though every registered workload binary is usable.
            write_build_cache(platform)
            log("Build completed with non-workload target warnings.")
            return {}

        print("[PANTHEON] Some workload builds failed; continuing with available workloads.")
        print(f"[PANTHEON] Full compiler output: {build_log}")
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr)
        for test_name in sorted(unavailable):
            print(f"[PANTHEON] Will skip {test_name}: {unavailable[test_name]}")
        return unavailable
    write_build_cache(platform)
    log("Build Complete.")
    return {}


def extract_profiler_data(test_name, gpu_id, artifact_dir):
    """Extract rocprof counter data into this workload/GPU's artifact bundle."""
    prof_dir = os.path.join(artifact_dir, "rocprof")

    csv_candidates = sorted(
        path for path in glob.glob(os.path.join(prof_dir, "**", "*.csv"), recursive=True)
        if "pmc" in os.path.basename(path).lower() or "counter" in os.path.basename(path).lower()
    )
    if csv_candidates:
        csv_path = os.path.join(artifact_dir, "hardware_counters.csv")
        shutil.copyfile(csv_candidates[0], csv_path)
        print(f"[PANTHEON] Extracted hardware counters to: {csv_path}")
        return csv_path
    
    # Hunt for the SQLite file generated by rocprofv3
    db_files = sorted(glob.glob(os.path.join(prof_dir, "*.db")))
    if not db_files:
        return
        
    db_path = db_files[0]
    
    try:
        conn = sqlite3.connect(db_path)
        tables_df = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table';", conn)
        
        # Find the specific performance counter table
        pmc_table = next((t for t in tables_df['name'] if 'pmc' in t.lower() or 'counter' in t.lower()), None)
        
        if pmc_table:
            quoted_table = pmc_table.replace('"', '""')
            df = pd.read_sql_query(f'SELECT * FROM "{quoted_table}"', conn)
            
            csv_path = os.path.join(artifact_dir, "hardware_counters.csv")
            df.to_csv(csv_path, index=False)
            print(f"[PANTHEON] Extracted hardware counters to: {csv_path}")
            return csv_path
            
    except Exception as e:
        print(f"[ERROR] Failed to extract profiler DB: {e}")
    finally:
        if 'conn' in locals():
            conn.close()
    return None



def parse_profile_metric_list(raw_value):
    """Parse a comma/newline-separated profiler metric list."""
    metrics = []
    for item in str(raw_value or "").replace("\n", ",").split(","):
        metric = item.strip()
        if metric and metric not in metrics:
            metrics.append(metric)
    return metrics


# Workloads that cannot finish a counter pass, and why. Each reason is what was seen, not a guess at the cause.
PROFILE_UNSUPPORTED = {
    "CUDA": {
        "scheduler": "scheduler does not finish under Nsight Compute (every counter pass of it on seven NVIDIA cards was killed after 720 s). "
                     "Run it without --profile; PANTHEON_PROFILE_ALL=1 makes --profile try it anyway.",
    },
}


def profile_skip_reason(test_name, platform_name):
    """Why --profile does not run this workload on this platform, or "" when it does."""
    if os.environ.get("PANTHEON_PROFILE_ALL", "").strip().lower() in ("1", "true", "yes"):
        return ""
    return PROFILE_UNSUPPORTED.get(platform_name, {}).get(test_name, "")


def build_profile_skip_row(test_name, gpu, duration, mem_pct, reason):
    """The report row of a workload that --profile does not run: a skip, which is not a pass and not a failure."""
    row = build_result_row(test_name, gpu, duration, mem_pct, 0.0, "SKIP", {}, status="SKIP")
    row["Skip Reason"] = reason
    row["RAS Status"] = "NOT RUN"
    row["RAS Error Delta"] = "Workload did not start"
    return row


def get_profile_metrics(platform_name):
    if platform_name == "CUDA":
        override = os.environ.get("PANTHEON_CUDA_METRICS", "").strip()
        if override:
            return parse_profile_metric_list(override)
        metrics = list(DEFAULT_CUDA_PROFILE_METRICS)
        metrics.extend(parse_profile_metric_list(os.environ.get("PANTHEON_CUDA_METRICS_APPEND", "")))
        return list(dict.fromkeys(metrics))
    if platform_name == "HIP":
        override = os.environ.get("PANTHEON_HIP_METRICS", "").strip()
        if override:
            return parse_profile_metric_list(override)
        metrics = list(DEFAULT_HIP_PROFILE_METRICS)
        metrics.extend(parse_profile_metric_list(os.environ.get("PANTHEON_HIP_METRICS_APPEND", "")))
        return list(dict.fromkeys(metrics))
    return []


CUDA_CLOCK_CONTROL_ENV = "PANTHEON_CUDA_CLOCK_CONTROL"


def cuda_clock_control():
    """How Nsight Compute treats the GPU clocks during the counter pass: "base" or "none".

    "base" is ncu's own default: it locks the clocks to the base clock so counters are repeatable, and unlocks them when it exits.
    "none" (PANTHEON_CUDA_CLOCK_CONTROL=none) leaves the clocks alone, for a GPU whose clocks were locked on purpose with
    nvidia-smi -lgc. Any other value means "base".
    """
    return "none" if os.environ.get(CUDA_CLOCK_CONTROL_ENV, "").strip().lower() == "none" else "base"


def release_profiler_clocks(proc_info):
    """Reset the GPU clocks after a counter pass that Nsight Compute did not get to finish. Returns the lines to show.

    ncu locks the clocks to base while it profiles and unlocks them as it exits, so a counter pass that was stopped by a signal (Ctrl-C, a
    timeout, a watchdog, SIGKILL) could leave the card at base clock, and every later workload, and the clean telemetry pass that carries the
    score, would then run slower than the card can go. The reset is a precaution: it is harmless on a card that is not locked, and a SIGKILL
    of ncu on a Tesla T4 was not seen to leave a lock (see the pull request). A pass that ended by itself, even with an error, is left alone. With PANTHEON_CUDA_CLOCK_CONTROL=none
    ncu never locked anything, so nothing is released: the lock on the card is the user's own.
    """
    proc = proc_info.get("process")
    if proc_info.get("profiler") != "CUDA" or proc is None or cuda_clock_control() != "base":
        return []
    returncode = proc.poll()
    # Killed by a signal (negative), or exited with the status a program conventionally returns after catching SIGINT or SIGTERM.
    if returncode is None or not (returncode < 0 or returncode in (128 + int(signal.SIGINT), 128 + int(signal.SIGTERM))):
        return []
    gpu = proc_info["gpu"]
    lines = []
    failed = []
    for flag, what in (("-rgc", "graphics"), ("-rmc", "memory")):
        try:
            result = subprocess.run(
                ["nvidia-smi", "-i", str(gpu), flag], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                universal_newlines=True, timeout=30, check=False,
            )
            detail = " ".join(((result.stdout or "") + " " + (result.stderr or "")).split())
            ok = result.returncode == 0
        except (OSError, subprocess.SubprocessError) as exc:
            detail, ok = str(exc), False
        # Not every card can lock its memory clock, so only the graphics clock decides whether this worked.
        if not ok and flag == "-rgc":
            failed.append(detail or "nvidia-smi failed")
    if failed:
        lines.append(
            f"[WARNING] Nsight Compute was stopped on GPU {gpu} and may have left the clocks locked at base; resetting them failed "
            f"({failed[0]}). Run `sudo nvidia-smi -i {gpu} -rgc` before measuring anything else on this card."
        )
    else:
        lines.append(f"[PANTHEON] Nsight Compute was stopped on GPU {gpu}; reset the GPU clocks (nvidia-smi -rgc, -rmc) in case it left them locked at base.")
    return lines


def build_counter_command(platform_name, tools, metrics, artifact_dir, workload_cmd):
    """Build the exhaustive counter collection pass for one workload/GPU."""
    if platform_name == "CUDA":
        # Do not limit launch count: --profile is deliberately exhaustive.
        clock_control = ["--clock-control", "none"] if cuda_clock_control() == "none" else []
        return [
            tools["counter"], "--csv", "--set", CUDA_PROFILE_ANALYSIS_SET,
            "--metrics", ",".join(metrics),
        ] + clock_control + workload_cmd
    if platform_name == "HIP":
        counter_dir = os.path.join(artifact_dir, "rocprof")
        ensure_dir(counter_dir)
        return [
            tools["counter"], "--pmc", ",".join(metrics), "--runtime-trace",
            "--output-format", "csv", "--output-config", "-d", counter_dir, "--",
        ] + workload_cmd
    raise ProfileUnavailableError(f"No profiler command is available for {platform_name}.")


def build_trace_command(platform_name, tools, artifact_dir, workload_cmd):
    """Build a separate timeline trace pass; vendor counter passes are not nested."""
    if platform_name == "CUDA":
        trace_prefix = os.path.join(artifact_dir, "trace")
        return [
            # Nsight Systems exposes these options in the short form across
            # the installed 2024.x builds.  The long forms can be parsed as
            # ambiguous abbreviations because related options such as
            # --trace-fork-before-exec and --samples-per-backtrace exist.
            tools["trace"], "profile", "-t", "cuda,nvtx,osrt", "-s", "none",
            "--cpuctxsw=none", "--force-overwrite=true", "--output", trace_prefix,
        ] + workload_cmd
    if platform_name == "HIP":
        # The counter pass above includes the runtime trace, so a second pass is unnecessary.
        return []
    return []


def collect_trace_artifacts(artifact_dir):
    patterns = ("*.nsys-rep", "*.qdrep", "*.qdstrm", "*.sqlite", "*.pftrace", "*trace*.csv")
    files = []
    for pattern in patterns:
        files.extend(glob.glob(os.path.join(artifact_dir, "**", pattern), recursive=True))
    return sorted(dict.fromkeys(files))


def import_nsys_qdstrm(artifact_dir):
    """Import raw Nsight Systems streams when nsys did not create a report.

    Some ARM64 Nsight Systems packages collect a valid .qdstrm file but cannot
    launch their bundled importer automatically.  Preserve the raw stream and
    invoke the package's importer explicitly so --profile still delivers the
    portable .nsys-rep artifact promised by the CLI.
    """
    streams = sorted(glob.glob(os.path.join(artifact_dir, "*.qdstrm")))
    if not streams:
        return [], "no Nsight Systems stream found"

    importers = sorted(glob.glob("/usr/lib/nsight-systems/host-*/QdstrmImporter"))
    if not importers:
        return [], "Nsight Systems importer was not found"

    imported = []
    errors = []
    for stream in streams:
        report = os.path.splitext(stream)[0] + ".nsys-rep"
        if os.path.isfile(report):
            imported.append(report)
            continue
        result = subprocess.run(
            [importers[0], "--input-file", stream, "--output-file", report, "--force-overwrite"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=False,
        )
        if result.returncode or not os.path.isfile(report):
            detail = (result.stderr or result.stdout or f"exit code {result.returncode}").strip()
            errors.append(f"{os.path.basename(stream)}: {detail}")
        else:
            imported.append(report)
    return imported, "; ".join(errors)


def shell_join(cmd):
    return " ".join(shlex.quote(str(part)) for part in cmd)


def run_test(test_name, gpu_ids, duration, mem_pct, platform, run_dir, profile=False, verify=False, inject_error=False, ras_before=None, inject_spec=None):
    global ACTIVE_PROCS
    config = TEST_REGISTRY[test_name]
    binary = os.path.join(BUILD_DIR, config["bin"])
    procs = []
    run_token = uuid.uuid4().hex[:12]    # names this launch to the copies of a collective
    
    for gpu in gpu_ids:
        ordinal, workload_env = workload_launch(test_name, gpu, platform, peers=gpu_ids, token=run_token)
        workload_cmd = [binary, str(ordinal), str(duration), str(mem_pct)] + config["args"]
        cmd = list(workload_cmd)
       
        if verify:
            workload_cmd.append("--verify")
            cmd.append("--verify")
        if inject_error:
            workload_cmd.append("--inject_error")
            cmd.append("--inject_error")
        if inject_spec:
            # A software fault model with a recorded ground truth. Workloads
            # without the model ignore the flag, as they ignore any other.
            workload_cmd.extend(["--inject_spec", inject_spec])
            cmd.extend(["--inject_spec", inject_spec])

        profiler = None
        profile_tools = {}
        profile_metrics = []
        artifact_dir = ""
        manifest_path = ""
        trace_cmd = []

        # 2. Inject Hardware Profilers
        if profile:
            profile_tools = discover_profile_tools(platform)
            validate_profile_tools(platform, profile_tools)
            requested_metrics = get_profile_metrics(platform)
            profile_metrics, skipped_metrics, metric_validation = filter_supported_profile_metrics(
                platform, profile_tools, gpu, requested_metrics,
            )
            counters_unavailable = ""
            if platform == "HIP":
                counters_work, counters_unavailable = probe_hip_counter_collection(
                    profile_tools, gpu, profile_metrics, workload_env=workload_env,
                )
                if not counters_work:
                    skipped_metrics = list(requested_metrics)
                    profile_metrics = []
                    metric_validation = f"counters unavailable on this GPU: {counters_unavailable}"
                    tprint(f"[WARNING] Hardware counters cannot be collected on GPU {gpu} with {os.path.basename(profile_tools['counter'])} "
                           f"({tool_version(profile_tools['counter'])}): {counters_unavailable}. "
                           "--profile continues with a runtime trace and the clean telemetry pass only.")
            artifact_dir, manifest_path, _ = create_profile_manifest(
                run_dir, test_name, gpu, platform, profile_tools, requested_metrics, workload_cmd,
                supported_metrics=profile_metrics,
                skipped_metrics=skipped_metrics, metric_validation=metric_validation,
                ras_before=(ras_before or {}).get(gpu),
            )
            profiler = platform
            log(f"Collecting exhaustive {platform} counters for {test_name} on GPU {gpu}...")
            if counters_unavailable and not profile_metrics:
                # No counter pass is possible, so the first run is a one-second run under a runtime trace (kernel, HIP API and allocation
                # trace, which rocprofv3 can do on these cards); the clean telemetry pass that follows carries the measurements.
                trace_dir = os.path.join(artifact_dir, "rocprof")
                ensure_dir(trace_dir)
                cmd = [profile_tools["counter"], "--runtime-trace", "--output-format", "csv", "-d", trace_dir, "--",
                       binary, str(ordinal), "1", str(mem_pct)] + config["args"] + (["--verify"] if verify else [])
            else:
                cmd = build_counter_command(platform, profile_tools, profile_metrics, artifact_dir, workload_cmd)
            trace_cmd = build_trace_command(platform, profile_tools, artifact_dir, workload_cmd)

        device_note = "" if ordinal == gpu else f", device {ordinal} to the workload"
        log(f"Launching {test_name} on GPU {gpu}{device_note} (Alloc: {mem_pct}% VRAM)...")
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 universal_newlines=True, start_new_session=True, env=workload_env)
        except OSError as exc:
            message = f"Could not launch {test_name} on GPU {gpu}: {exc}"
            tprint(f"[ERROR] {message}")
            procs.append({
                "gpu": gpu,
                "process": None,
                "workload_env": workload_env,
                "test_name": test_name,
                "workload_cmd": shell_join(workload_cmd),
                "workload_argv": list(workload_cmd),
                "profile_cmd": shell_join(cmd) if profiler else "",
                "profiler": profiler,
                "profile_files": [],
                "profile_metrics": profile_metrics,
                "profile_tools": profile_tools,
                "profile_artifact_dir": artifact_dir,
                "profile_manifest": manifest_path,
                "trace_cmd": trace_cmd,
                "trace_files": [],
                "stdout": "",
                "stderr": message,
                "launch_error": message,
                "output_thread": None,
            })
            continue
        p.stop_grace = PROFILER_STOP_GRACE_S if profiler else PROCESS_STOP_GRACE_S
        proc_info = {
            "gpu": gpu,
            "process": p,
            "workload_env": workload_env,
            "test_name": test_name,
            "workload_cmd": shell_join(workload_cmd),
            "workload_argv": list(workload_cmd),
            "profile_cmd": shell_join(cmd) if profiler else "",
            "profiler": profiler,
            "profile_files": [],
            "profile_metrics": profile_metrics,
            "profile_tools": profile_tools,
            "profile_artifact_dir": artifact_dir,
            "profile_manifest": manifest_path,
            "trace_cmd": trace_cmd,
            "trace_files": [],
            "stdout": "",
            "stderr": "",
        }

        def drain_output(info=proc_info):
            try:
                info["stdout"], info["stderr"] = info["process"].communicate()
            except Exception as exc:
                info["stderr"] = f"Failed to collect process output: {exc}"

        output_thread = threading.Thread(target=drain_output, daemon=True)
        proc_info["output_thread"] = output_thread
        procs.append(proc_info)
        ACTIVE_PROCS.append(p)
        output_thread.start()

    return procs


def resolve_test_queue(test_arg):
    """Resolve a CLI test selector into concrete registry test names."""
    if test_arg == "all":
        return list(TEST_REGISTRY.keys())
    if test_arg in SUITES:
        return list(SUITES[test_arg])
    if test_arg in TEST_REGISTRY:
        return [test_arg]
    raise ValueError(f"Unknown test or suite: {test_arg}")


# --------------------------------------------------------------------------
# Which GPUs this run may use.
#
# Pantheon numbers GPUs as nvidia-smi does, and reads each card's telemetry and
# error counters by that number. A workload is a CUDA program, and CUDA numbers
# only the cards CUDA_VISIBLE_DEVICES leaves visible, in the order the variable
# lists them. A scheduler that gives a job one card of four sets that variable
# and nothing else: nvidia-smi still shows four. Passing Pantheon's number
# straight through then starts the workload on a card the job may not touch,
# CUDA answers "invalid device ordinal", and a healthy card is reported as
# failed. So the variable decides which cards are tested, and each card's
# number is translated to CUDA's before a workload is started.

VISIBLE_DEVICES_VARIABLE = {"CUDA": "CUDA_VISIBLE_DEVICES"}
# Read by the AMD runtimes. Pantheon does not translate these yet, so it says so
# rather than let a hidden card look like a faulty one without explanation.
UNTRANSLATED_DEVICE_VARIABLES = {"HIP": ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")}

# GPU id -> the device number a workload must be given. Empty means the two
# are the same, which is the case whenever nothing is hidden.
DEVICE_ORDINALS = {}
# The GPU ids this run may use, or None when nothing is hidden.
VISIBLE_GPU_IDS = None


def resolve_visible_devices(platform_name, gpu_count, gpu_uuids=None, environ=None):
    """Work out which GPUs the environment leaves visible to a workload.

    Returns a dict with:
      restricted  True when a variable hides at least the possibility of a card
      variable    the variable that was read, or None
      value       its value, or None
      allowed     GPU ids in the order the workload will number them
      ordinals    GPU id -> device number inside the workload
      notes       things the user should be told
    """
    environ = os.environ if environ is None else environ
    gpu_uuids = list(gpu_uuids or [])
    everything = {
        "restricted": False, "variable": None, "value": None,
        "allowed": list(range(gpu_count)),
        "ordinals": {gpu: gpu for gpu in range(gpu_count)},
        "notes": [],
    }

    for variable in UNTRANSLATED_DEVICE_VARIABLES.get(platform_name, ()):
        if environ.get(variable) is not None:
            everything["notes"].append(
                f"{variable}={environ[variable]} is set. Pantheon does not translate it yet: "
                "a workload started on a card it hides will fail, and that card is not faulty."
            )

    variable = VISIBLE_DEVICES_VARIABLE.get(platform_name)
    if variable is None or environ.get(variable) is None:
        return everything

    value = environ[variable]
    tokens = [token.strip() for token in value.split(",")]
    if any(token.upper().startswith("MIG-") for token in tokens):
        everything["notes"].append(
            f"{variable} names a MIG device. Pantheon cannot match a MIG device to a card, "
            "so it runs on every GPU nvidia-smi reports."
        )
        return everything

    allowed = []
    for token in tokens:
        gpu = None
        if re.fullmatch(r"[0-9]+", token):
            if int(token) < gpu_count:
                gpu = int(token)
        elif token.upper().startswith("GPU-"):
            matches = [
                index for index, uuid in enumerate(gpu_uuids)
                if uuid and str(uuid).lower().startswith(token.lower())
            ]
            if len(matches) == 1:
                gpu = matches[0]
        # CUDA stops reading at the first identifier it cannot use: the cards
        # named before it are visible, the ones after it are not.
        if gpu is None or gpu in allowed:
            break
        allowed.append(gpu)

    return {
        "restricted": True, "variable": variable, "value": value,
        "allowed": allowed,
        "ordinals": {gpu: ordinal for ordinal, gpu in enumerate(allowed)},
        "notes": everything["notes"],
    }


def device_ordinal(gpu):
    """The device number a workload must be given to run on this GPU."""
    return DEVICE_ORDINALS.get(gpu, gpu)


def find_pip_nccl():
    """The NCCL a pip install carries (nvidia-nccl-cu12, which PyTorch pulls in), or None.

    The package keeps libnccl.so.2 inside itself, outside the loader's path, so a
    workload that loads NCCL at run time is told where it is."""
    try:
        spec = importlib.util.find_spec("nvidia.nccl")
    except (ImportError, ValueError):
        return None
    for root in (spec.submodule_search_locations or []) if spec else []:
        candidate = os.path.join(root, "lib", "libnccl.so.2")
        if os.path.isfile(candidate):
            return candidate
    return None


def collective_environment(environ, peers, token, platform_name):
    """The environment of one copy of a collective workload: the devices that take part
    (as the workload numbers them), what this run is called, and where NCCL is."""
    shared = dict(environ)
    shared["PANTHEON_PEER_GPUS"] = ",".join(str(device_ordinal(peer)) for peer in peers)
    shared["PANTHEON_RUN_TOKEN"] = token
    if platform_name == "CUDA" and not shared.get("PANTHEON_NCCL_LIB"):
        found = find_pip_nccl()
        if found:
            shared["PANTHEON_NCCL_LIB"] = found
    return shared


def workload_launch(test_name, gpu, platform_name, environ=None, peers=None, token=None):
    """The device number and environment a workload is started with.

    A CUDA program told to use device 2 still opens a context on device 0 first,
    about 400 MiB, before it switches. Workloads started together, one per card
    and each taking 99% of its card's memory, then take each other's headroom on
    GPU 0, and a small allocation there fails with "out of memory". So each
    workload is started with only its own card visible, as device 0.

    Returns (device number, environment). The environment is None, meaning the
    workload inherits ours and gets the translated number, when it must see more
    than its own card:
      * the platform is not CUDA (the AMD variables are not translated yet);
      * the workload needs peers or a collective (MIN_GPUS_FOR_TEST);
      * CUDA_VISIBLE_DEVICES names a MIG device, which Pantheon cannot match to a card.
    A collective (COLLECTIVE_TESTS) given the cards that take part (`peers`) and the name
    of the run (`token`) gets its own environment that says so.
    """
    environ = os.environ if environ is None else environ
    if (platform_name != "CUDA"
            or MIN_GPUS_FOR_TEST.get(test_name, 1) > 1
            or "MIG-" in (environ.get("CUDA_VISIBLE_DEVICES") or "").upper()):
        if test_name in COLLECTIVE_TESTS and peers and token:
            return device_ordinal(gpu), collective_environment(environ, peers, token, platform_name)
        return device_ordinal(gpu), None
    isolated = dict(environ)
    # Pantheon numbers cards as nvidia-smi does, and main() sets this order so
    # CUDA's numbers are the same.
    isolated["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    isolated["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return 0, isolated


def visible_gpu_static_info(gpu_info):
    """Drop the cards this run may not use from a list of GPU descriptions."""
    if VISIBLE_GPU_IDS is None:
        return gpu_info
    return [gpu for gpu in gpu_info if gpu.get("id") in VISIBLE_GPU_IDS]


def parse_gpu_selection(gpu_arg, gpu_count, visible=None):
    """Resolve and validate a CLI GPU selector.

    `visible` is what resolve_visible_devices returned. When it hides cards,
    "all" means the visible ones, in nvidia-smi's order, and asking for a
    hidden card by number is an error that says why.
    """
    restricted = bool(visible and visible.get("restricted"))
    if gpu_arg == "all":
        if restricted:
            if not visible["allowed"]:
                raise ValueError(
                    f"{visible['variable']}={visible['value']!r} leaves no GPU visible to this run"
                )
            return sorted(visible["allowed"])
        return list(range(gpu_count))

    gpu_ids = []
    for raw in str(gpu_arg).split(","):
        raw = raw.strip()
        if not raw:
            continue
        try:
            gpu_id = int(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid GPU ID: {raw}") from exc
        if gpu_id < 0 or gpu_id >= gpu_count:
            raise ValueError(f"GPU ID {gpu_id} is outside the detected range 0-{max(0, gpu_count - 1)}")
        if restricted and gpu_id not in visible["allowed"]:
            raise ValueError(
                f"GPU {gpu_id} is hidden from this run by {visible['variable']}={visible['value']!r}"
            )
        if gpu_id not in gpu_ids:
            gpu_ids.append(gpu_id)

    if not gpu_ids:
        raise ValueError("No GPU IDs selected")
    return gpu_ids


def validate_run_parameters(duration, mem_pct):
    """Validate shared runtime limits before launching kernels."""
    if int(duration) < 1:
        raise ValueError("--duration must be at least 1 second")
    if not 1 <= int(mem_pct) <= 99:
        raise ValueError("--mem must be between 1 and 99")


def cooldown_after_workload(duration):
    """Allow the GPU to cool between workload runs without unbounded delay."""
    cooldown_seconds = min(float(duration) / 10.0, 60.0)
    if cooldown_seconds <= 0:
        return 0.0
    log(f"Cooling down GPU(s) for {cooldown_seconds:.1f}s before the next workload...")
    time.sleep(cooldown_seconds)
    return cooldown_seconds


def find_skip_reason(out, err=""):
    """The line in which a workload says it decided not to run, or None.

    A kernel that skips on purpose prints a line that starts with "Skipping"
    and exits 0. The older kernels print "[PANTHEON] ... Skipping ..." instead,
    some of them on stderr, so both streams are read and both spellings count.
    """
    for text in (out, err):
        for line in (text or "").splitlines():
            line = line.strip()
            if line.startswith("Skipping"):
                return line
            if "Skipping" in line and ("[PANTHEON]" in line or line.startswith("->")):
                return line
    return None


FAILURE_DETAIL_CHARS = 600


def classify_failure(out, err, returncode):
    """Why a failed workload failed, for the report row.

    A row used to keep only ``Unit: ERR`` and ``Status: FAIL``, so a report
    could not say whether the workload read wrong data or never finished, and
    a failure could not be explained once the run directory was gone. Three
    kinds are told apart:

    * ``miscompare``: the workload's own check found wrong data (an
      ``[SDC FAULT]`` line or ``Verification: FAIL``). This is the finding the
      suite exists for.
    * ``abort``: a non-zero exit or a signal with no mismatch reported: out of
      memory, an illegal access, a driver error, a kill.
    * ``invalid``: the process exited 0 but its result cannot be used (zero or
      non-finite throughput).

    The detail is the evidence, shortened and with host paths removed.
    """
    lines = [line.strip() for line in (out or "").splitlines() if line.strip()]
    mismatches = [line for line in lines if "[SDC FAULT]" in line]
    failed_checks = [
        line for line in lines
        if line.startswith("Verification:")
        and line.split("Verification:", 1)[1].strip().upper().startswith("FAIL")
    ]
    if mismatches or failed_checks:
        kind = "miscompare"
        evidence = mismatches[:3] + failed_checks[:1]
    elif returncode not in (0, None):
        kind = "abort"
        err_lines = [line.strip() for line in (err or "").splitlines() if line.strip()]
        evidence = err_lines[-3:] or lines[-3:]
    else:
        kind = "invalid" if returncode == 0 else "abort"
        evidence = [line for line in lines if "Throughput:" in line][-1:] or lines[-2:]
    exit_code = returncode if returncode is not None else "launch"
    if isinstance(returncode, int) and returncode < 0:
        try:
            exit_code = f"signal {signal.Signals(-returncode).name}"
        except ValueError:
            exit_code = f"signal {-returncode}"
    detail = redact_host_paths(" || ".join(evidence))
    if len(detail) > FAILURE_DETAIL_CHARS:
        detail = detail[:FAILURE_DETAIL_CHARS - 3] + "..."
    return {"Failure Kind": kind, "Exit Code": exit_code, "Failure Detail": detail}


def parse_kernel_output(out, err, returncode, test_name=None):
    throughput = "N/A"
    unit = ""
    status = "PASS"
    had_error = False
    pantheon_lines = []
    throughput_line = False

    skipped_reason = find_skip_reason(out, err)
    if returncode != 0:
        throughput = 0.0
        unit = "ERR"
        status = "FAIL"
        had_error = True

    if out:
        for line in out.split('\n'):
            if "Throughput:" in line:
                try:
                    raw_val = line.split("Throughput:")[1].strip()
                    # Any whitespace, not one space: split(' ') dropped the unit
                    # after a double space and the score after a tab, while
                    # throughput_variance_percent read the same line correctly.
                    parts = raw_val.split()
                    value = float(parts[0])
                except (ValueError, IndexError):
                    continue
                if not math.isfinite(value):
                    # nan and inf float() fine, and a score that is neither
                    # cannot be written to the JSON reports. Fail the workload
                    # here so the rest of the run is not lost to a write error.
                    if not had_error:
                        pantheon_lines.append(
                            f"[PANTHEON] Workload reported a non-finite throughput ({parts[0]}); "
                            "recorded as a failure.")
                    throughput = 0.0
                    unit = "ERR"
                    status = "FAIL"
                    had_error = True
                    continue
                if not had_error:
                    throughput = value
                    throughput_line = True
                    if len(parts) > 1:
                        unit = parts[1]
            elif "[SDC FAULT]" in line:
                throughput = 0.0
                unit = "ERR"
                status = "FAIL"
                had_error = True
                pantheon_lines.append(line.strip())
            elif line.strip().startswith("Verification:"):
                # A workload reporting FAIL must be recorded as failed even if it
                # exits 0. Previously only [SDC FAULT] and a non-zero exit marked
                # a run bad, so this line was decorative: a verdict of FAIL with a
                # clean exit was filed as PASS, throughput and all.
                verdict = line.split("Verification:", 1)[1].strip().upper()
                if verdict.startswith("FAIL"):
                    throughput = 0.0
                    unit = "ERR"
                    status = "FAIL"
                    had_error = True
                pantheon_lines.append(line.strip())
            elif "[PANTHEON]" in line or line.strip().startswith("->"):
                pantheon_lines.append(line.strip())

    if skipped_reason and not had_error:
        # The kernel decided at runtime that it cannot run here -- P2P between
        # GPUs with no link between them, for example. It still prints
        # Throughput: 0.0, which would otherwise be recorded as a real
        # measurement and be indistinguishable from catastrophically slow
        # hardware.
        throughput = 0.0
        unit = "SKIP"
        status = "SKIP"
        if skipped_reason not in pantheon_lines:
            pantheon_lines.append(skipped_reason)
    elif (not had_error and throughput_line and throughput == 0.0
          and test_name not in (None, "baseline_metrics")):
        # Zero is a measurement only for the idle baseline. Anywhere else it
        # means nothing ran, and a workload that does not say it skipped has
        # not earned a PASS.
        unit = "ERR"
        status = "FAIL"
        had_error = True
        pantheon_lines.append(
            "[PANTHEON] Workload reported zero throughput without saying it skipped; "
            "recorded as a failure.")

    if err and returncode != 0:
        pantheon_lines.append(err.strip())

    return throughput, unit, status, had_error, pantheon_lines


def throughput_variance_percent(out):
    """Return coefficient of variation for repeated workload throughput samples."""
    samples = []
    for line in (out or "").splitlines():
        if "Throughput:" not in line:
            continue
        try:
            value = float(line.split("Throughput:", 1)[1].strip().split()[0])
        except (ValueError, IndexError):
            continue
        if math.isfinite(value):
            samples.append(value)
    if len(samples) < 2 or np.mean(samples) == 0:
        return "N/A"
    return round(float(np.std(samples) / abs(np.mean(samples)) * 100.0), 2)


def redact_host_paths(text, build_paths=True):
    """Make a path-bearing string safe to publish.

    Reports are published, and a command line or a failure message carries the
    absolute path of the build directory, which contains the operator's home
    directory and so their user name. The build directory is shown as
    ./build, the source directory as ., and any other home directory as ~.
    Files the run wrote (``build_paths=False``) keep their location, since
    that is where the reader would look; only home directories are masked.
    """
    text = str(text)
    prefixes = ((BUILD_DIR, "./build"), (BASE_DIR, ".")) if build_paths else ()
    for prefix, short in prefixes + ((os.path.expanduser("~"), "~"),):
        prefix = os.path.abspath(prefix).rstrip(os.sep) if os.path.isabs(prefix) else ""
        if len(prefix) > 1:
            text = re.sub(re.escape(prefix) + r"(?=/|$|[^\w.-])", short, text)
    return re.sub(r"(?<![\w.~])(?:/mnt/[a-z])?/(?:home|Users)/[^/\s'\"]+", "~", text)


def build_result_row(test_name, gpu, duration, mem_pct, throughput, unit, stats, status="PASS", commands=None, profile_commands=None, profile_files=None, counter_summary=None, throughput_variance="N/A"):
    eff = 0
    # avg_pwr is "N/A" when the card exposed no power sensor, so this cannot
    # assume a number. Comparing a string to 0 raises in Python 3.
    avg_pwr = stats.get("avg_pwr", 0)
    if not isinstance(avg_pwr, (int, float)):
        avg_pwr = 0
    if throughput != "N/A" and avg_pwr > 0:
        if unit == "GB/s":
            eff = round((throughput * 1024) / avg_pwr, 2)
        elif unit == "TFLOPS":
            eff = round((throughput * 1000) / avg_pwr, 2)
        else:
            eff = round(throughput / avg_pwr, 2)

    row = {
        "Test Name": test_name,
        "Version": PANTHEON_VERSION,
        "Description": TEST_REGISTRY[test_name]["desc"] if test_name in TEST_REGISTRY else "Tuning workload mix",
        "GPU ID": gpu,
        "Duration (s)": duration,
        "Mem Usage (%)": mem_pct,
        "Score": throughput,
        "Unit": unit,
        "Throughput Variance (%)": throughput_variance,
        "Avg Temp (C)": stats.get("avg_temp", 0),
        "Max Temp (C)": stats.get("max_temp", 0),
        "Avg Mem Temp (C)": stats.get("avg_mem_temp", 0),
        "Max Mem Temp (C)": stats.get("max_mem_temp", 0),
        "Avg Power (W)": stats.get("avg_pwr", 0),
        "Max Power (W)": stats.get("max_pwr", 0),
        "Avg Clock(MHz)": stats.get("avg_clk", 0),
        "Min Clock (MHz)": stats.get("min_clk", 0),
        "Max Clock (MHz)": stats.get("max_clk", 0),
        "Avg GPU Util (%)": stats.get("avg_gpu_util", 0),
        "Max GPU Util (%)": stats.get("max_gpu_util", 0),
        "Avg CPU Util (%)": stats.get("avg_cpu_util", "N/A"),
        "Max CPU Util (%)": stats.get("max_cpu_util", "N/A"),
        "Avg Busiest Core (%)": stats.get("avg_cpu_busiest_core", "N/A"),
        "Max Busiest Core (%)": stats.get("max_cpu_busiest_core", "N/A"),
        "Avg CPU Clock (MHz)": stats.get("avg_cpu_clk", "N/A"),
        "Peak Memory (MiB)": stats.get("peak_mem_used", 0),
        "Memory Total (MiB)": stats.get("mem_total", 0),
        "Energy (Wh)": stats.get("energy_wh", 0),
        "Thermal Rise (C)": stats.get("thermal_rise", 0),
        "Throttle Time (s)": stats.get("throttle_time", 0),
        "Efficiency": eff,
        "PCIe Gen": stats.get("pcie_gen", 0),
        "PCIe Width": stats.get("pcie_width", 0),
        "Limit Reason": stats.get("throttle_reason", "N/A"),
        "Max Fan (%)": stats.get("max_fan", 0),
        "Volts Core (mV)": stats.get("max_volts_core", 0),
        "Volts SoC (mV)": stats.get("max_volts_soc", 0),
        # What limited the card, how close it ran to its limits, and what state it started in. All "N/A" where a
        # card or driver does not say; none of these is ever a zero standing in for "not read".
        "Avg Mem Clock (MHz)": stats.get("avg_mem_clk", "N/A"),
        "Max Mem Clock (MHz)": stats.get("max_mem_clk", "N/A"),
        "Max Edge Temp (C)": stats.get("max_edge_temp", "N/A"),
        "Max Hotspot Temp (C)": stats.get("max_hotspot_temp", "N/A"),
        "Thermal Margin (C)": stats.get("thermal_margin", "N/A"),
        "Throttle Power (s)": stats.get("throttle_power_s", "N/A"),
        "Throttle Thermal (s)": stats.get("throttle_thermal_s", "N/A"),
        "Throttle Power Brake (s)": stats.get("throttle_brake_s", "N/A"),
        "Power Violation (s)": stats.get("power_violation_s", "N/A"),
        "Thermal Violation (s)": stats.get("thermal_violation_s", "N/A"),
        "Start Temp (C)": stats.get("start_temp", "N/A"),
        "Start Power (W)": stats.get("start_pwr", "N/A"),
        "Start GPU Util (%)": stats.get("start_gpu_util", "N/A"),
        "Start Mem Used (MiB)": stats.get("start_mem_used", "N/A"),
        "Start Clock (MHz)": stats.get("start_clk", "N/A"),
        "Start Mem Clock (MHz)": stats.get("start_mem_clk", "N/A"),
        "Other GPU Processes": stats.get("other_gpu_processes", "N/A"),
        "Host Load 1m (start)": stats.get("host_load_start", "N/A"),
        # How steady the clock was, how much of the run it was near its rating, and how much traffic crossed the
        # PCIe link. "N/A" where the clock, the rating or the counter was not readable, never a zero.
        "Clock Stability (MHz)": stats.get("clock_stddev", "N/A"),
        "Time Near Rated Clock (%)": stats.get("time_near_rated_pct", "N/A"),
        "PCIe Tx Avg (MB/s)": stats.get("pcie_tx_avg", "N/A"),
        "PCIe Rx Avg (MB/s)": stats.get("pcie_rx_avg", "N/A"),
    }
    if status != "PASS":
        row["Status"] = status
    if commands:
        row["Command Lines"] = redact_host_paths(" || ".join(commands or []))
    if profile_commands:
        row["Profiler Command Lines"] = redact_host_paths(" || ".join(profile_commands or []))
    if profile_files:
        row["Profiler Counter Files"] = redact_host_paths(" || ".join(profile_files or []), build_paths=False)
    row.update(counter_summary or {})
    return row


def build_failure_row(test_name, gpu, duration, mem_pct, reason, stage):
    """Create a report row for a workload that could not be built or launched."""
    row = build_result_row(
        test_name, gpu, duration, mem_pct, 0.0, "ERR", {}, status="FAIL",
    )
    row["Failure Stage"] = stage
    row["Failure Reason"] = redact_host_paths(reason)
    row["RAS Status"] = "NOT RUN"
    row["RAS Error Delta"] = "Workload did not start"
    return row


def read_hardware_counter_file(path):
    """Read counter CSV while tolerating profiler and workload preamble output."""
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame()
    try:
        # Nsight Compute prepends profiler and workload output before its CSV
        # header.  Find the real header so those lines cannot turn into a
        # malformed DataFrame and silently drop every collected counter.
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            lines = handle.readlines()
        header_index = next(
            (
                index for index, line in enumerate(lines)
                if "Metric Name" in line and "Metric Value" in line
            ),
            None,
        )
        source = io.StringIO("".join(lines[header_index:])) if header_index is not None else path
        return pd.read_csv(source, comment="#")
    except:
        try:
            return pd.read_csv(path)
        except:
            return pd.DataFrame()


# Columns ncu has used to name the kernel a metric row belongs to, and to
# number the launch. A CSV carrying none of them cannot be attributed, and
# the summariser says so rather than guessing.
KERNEL_NAME_COLUMNS = ("kernel name", "demangled name", "kernel", "function name")
LAUNCH_ID_COLUMNS = ("id", "launch id")

# Whichever of these the profiler emitted; both are per-launch wall time.
DURATION_METRICS = ("duration", "gpu__time_duration.sum")

# ncu picks a time unit per row by magnitude, so one CSV mixes nsecond and
# usecond freely. Summing without normalising makes a kernel look a
# thousand times longer than its neighbour and hands it the attribution.
TIME_UNIT_NS = {
    "": 1.0, "nan": 1.0,
    "ns": 1.0, "nsecond": 1.0, "nseconds": 1.0,
    "us": 1e3, "usecond": 1e3, "useconds": 1e3, "\u00b5s": 1e3,
    "ms": 1e6, "msecond": 1e6, "mseconds": 1e6,
    "s": 1e9, "second": 1e9, "seconds": 1e9,
}


def _to_number(value):
    """Parse a profiler cell, tolerating thousands separators."""
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def counter_frame_columns(df):
    """Locate the columns this CSV actually has, by any name ncu has used."""
    columns = {str(col).strip().lower(): col for col in df.columns}
    pick = lambda names: next((columns[n] for n in names if n in columns), None)
    return {
        "metric": pick(("metric name", "metric")),
        "value": pick(("metric value", "value")),
        "unit": pick(("metric unit", "unit")),
        "kernel": pick(KERNEL_NAME_COLUMNS),
        "launch": pick(LAUNCH_ID_COLUMNS),
    }


def dominant_profiled_kernel(df, cols):
    """Name the kernel that owns most of the profiled runtime.

    --profile deliberately does not limit launch count, so one CSV holds
    the workload's stress kernel beside every fill, checksum and teardown
    kernel around it. The counters worth reporting are the stress kernel's,
    and "the stress kernel" means the one that owns the runtime -- not the
    one launched most often, which a cheap helper in a tight loop wins.

    Returns (kernel, runtime_share, launches), all None when the CSV
    carries no kernel names to attribute by.
    """
    kernel_col, metric_col = cols["kernel"], cols["metric"]
    if not kernel_col or not metric_col:
        return None, None, None

    names = df[metric_col].astype(str).str.strip().str.lower()
    timing = df[names.isin(DURATION_METRICS)]
    if timing.empty:
        return None, None, None

    units = (timing[cols["unit"]].astype(str).str.strip().str.lower()
             if cols["unit"] else pd.Series("", index=timing.index))
    nanoseconds = [
        (_to_number(value) or 0.0) * TIME_UNIT_NS.get(unit, 1.0)
        for value, unit in zip(timing[cols["value"]], units)
    ]
    per_kernel = pd.DataFrame({
        "kernel": timing[kernel_col].astype(str),
        "ns": nanoseconds,
    }).groupby("kernel")["ns"].sum()

    total = float(per_kernel.sum())
    if total <= 0:
        return None, None, None
    kernel = str(per_kernel.idxmax())

    launches = timing[timing[kernel_col].astype(str) == kernel]
    count = (int(launches[cols["launch"]].nunique()) if cols["launch"]
             else int(len(launches)))
    return kernel, float(per_kernel.max()) / total, count


def summarize_hardware_counter_file(path):
    """Flatten profiler CSV output into summary columns for the main report.

    One value per metric, taken from the launches of the kernel that owned
    the run, aggregated by median across them.

    This used to assign into `summary` inside a per-row loop, which made it
    last-launch-wins: whichever kernel ncu happened to profile last set
    every counter in the report. Measured on a T4 and an L4 2026-09-09,
    that published `tensor_virus` with
    `sm__inst_executed_pipe_tensor.sum = 0` and a Grid Size belonging to a
    verification kernel -- while the HTML dashboard, which already
    aggregated, reported 253,440,000 tensor instructions for the same
    workload on a GH200. Two code paths over one CSV, opposite answers.
    """
    df = read_hardware_counter_file(path)
    if df.empty:
        return {}

    cols = counter_frame_columns(df)
    metric_col, value_col, unit_col = cols["metric"], cols["value"], cols["unit"]

    if metric_col and value_col:
        kernel, share, launches = dominant_profiled_kernel(df, cols)
        if kernel is not None:
            df = df[df[cols["kernel"]].astype(str) == kernel]

        summary = {}
        # fillna BEFORE astype on both columns: they arrive as nullable
        # StringArrays, so astype(str) keeps pd.NA as NA rather than turning
        # it into "nan", and groupby drops NA keys by default. Skipping this
        # silently discarded all 18 unitless metrics -- Grid Size, Block
        # Size, # TPCs, Enabled TPC IDs and the rest.
        names = df[metric_col].fillna("").astype(str).str.strip()
        units = (df[unit_col].fillna("").astype(str).str.strip()
                 if unit_col else pd.Series("", index=df.index))

        def aggregate(rows):
            """One value for one metric: the median, or the usual reading."""
            numbers = [n for n in (_to_number(v) for v in rows[value_col])
                       if n is not None]
            if numbers:
                value = float(statistics.median(numbers))
                return int(value) if value.is_integer() else value
            # Some metrics are strings -- cache configurations, enabled TPC
            # ids. A median cannot describe those, so the most common
            # reading stands in for them.
            readings = [str(v).strip() for v in rows[value_col]
                        if str(v).strip() and str(v).strip().lower() != "nan"]
            return max(set(readings), key=readings.count) if readings else None

        for metric_name, group in df.groupby(names, sort=False, dropna=False):
            if not metric_name or metric_name.lower() == "nan":
                continue
            here = units.loc[group.index]

            # Split a name only when it carries two REAL units. ncu reports
            # "Memory Throughput" twice per kernel, once as a percent of peak
            # and once in byte/s, under one display name -- averaging those
            # together is how a T4 came to publish "151161307673.66 %".
            #
            # A blank unit is not a second unit. "Local Memory Spilling
            # Requests" arrives with "inst" on some rows and nothing on
            # others, same metric and same values, and splitting on that
            # would fragment one column into two identical ones.
            real = sorted({u for u in here if u})
            if len(real) > 1:
                for unit, rows in group.groupby(here, sort=False, dropna=False):
                    value = aggregate(rows)
                    if value is None:
                        continue
                    label = f"{metric_name} [{unit or 'unitless'}]"
                    summary[f"Counter {label}"] = f"{value} {unit}".strip()
                continue

            value = aggregate(group)
            if value is None:
                continue
            unit = real[0] if real else ""
            summary[f"Counter {metric_name}"] = f"{value} {unit}".strip()

        # Provenance, and only when there was something to attribute by: a
        # counter block that does not say which kernel it describes cannot
        # be checked by whoever reads it later.
        if kernel is not None:
            summary["Counter Kernel"] = kernel
            summary["Counter Kernel Launches"] = launches
            summary["Counter Kernel Runtime Share"] = f"{share * 100:.1f} %"
        return summary

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    summary = {}
    for col in numeric_cols:
        values = pd.to_numeric(df[col], errors="coerce").dropna()
        if values.empty:
            continue
        summary[f"Counter {col} Avg"] = round(float(values.mean()), 4)
        summary[f"Counter {col} Max"] = round(float(values.max()), 4)
    return summary


def profile_counter_table(paths):
    """Return one readable aggregate row per counter across profiler replay passes."""
    frames = [read_hardware_counter_file(path) for path in paths or []]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return []
    df = pd.concat(frames, ignore_index=True)
    columns = {str(col).strip().lower(): col for col in df.columns}
    metric_col = next((columns[name] for name in ("metric name", "metric") if name in columns), None)
    value_col = next((columns[name] for name in ("metric value", "value") if name in columns), None)
    unit_col = next((columns[name] for name in ("metric unit", "unit") if name in columns), None)
    if not metric_col or not value_col:
        return []

    rows = []
    for metric_name, group in df.groupby(metric_col, dropna=True, sort=True):
        if not str(metric_name).strip() or str(metric_name).strip().lower() == "nan":
            continue
        numeric_values = pd.to_numeric(group[value_col], errors="coerce").dropna()
        if numeric_values.empty:
            continue
        unit = ""
        if unit_col:
            unit_values = group[unit_col].dropna().astype(str)
            unit = unit_values.iloc[0].strip() if not unit_values.empty else ""
        median = float(numeric_values.median())
        value = int(median) if median.is_integer() else round(median, 4)
        rows.append({
            "metric": str(metric_name), "value": value, "unit": unit,
            "samples": int(len(numeric_values)),
            "min": float(numeric_values.min()), "max": float(numeric_values.max()),
        })
    return rows


def format_profile_value(value, unit=""):
    if value is None:
        return "N/A"
    elif isinstance(value, (int, np.integer)):
        rendered = f"{value:,}"
    elif isinstance(value, (float, np.floating)):
        rendered = f"{value:,.4f}".rstrip("0").rstrip(".")
    else:
        rendered = str(value)
    return f"{rendered} {unit}".strip()


def generate_profile_html(artifact_dir, workload_summary, counter_paths):
    """Write a portable, human-readable dashboard beside every profile artifact."""
    result = workload_summary.get("result", {})
    counters = profile_counter_table(counter_paths)
    counter_map = {item["metric"]: item for item in counters}
    cards = [
        ("Workload score", format_profile_value(result.get("Score", "N/A"), result.get("Unit", ""))),
        ("Average temperature", format_profile_value(result.get("Avg Temp (C)", "N/A"), "°C")),
        ("Peak temperature", format_profile_value(result.get("Max Temp (C)", "N/A"), "°C")),
        ("Average power", format_profile_value(result.get("Avg Power (W)", "N/A"), "W")),
    ]
    for metric, label in (
        ("dram__throughput.avg.pct_of_peak_sustained_elapsed", "DRAM throughput"),
        ("sm__throughput.avg.pct_of_peak_sustained_elapsed", "SM throughput"),
        ("sm__warps_active.avg.pct_of_peak_sustained_active", "Active warps"),
        ("smsp__issue_active.avg.pct_of_peak_sustained_active", "Scheduler issue active"),
    ):
        if metric in counter_map:
            item = counter_map[metric]
            cards.append((label, format_profile_value(item["value"], item["unit"])))

    card_html = "".join(
        f'<div class="card"><div class="label">{html.escape(label)}</div><div class="value">{html.escape(value)}</div></div>'
        for label, value in cards
    )
    rows_html = "".join(
        "<tr>"
        f"<td><code>{html.escape(item['metric'])}</code></td>"
        f"<td>{html.escape(format_profile_value(item['value'], item['unit']))}</td>"
        f"<td>{item['samples']}</td>"
        f"<td>{html.escape(format_profile_value(item['min'], item['unit']))} – {html.escape(format_profile_value(item['max'], item['unit']))}</td>"
        "</tr>"
        for item in counters
    ) or '<tr><td colspan="4">No machine-readable profiler counters were found.</td></tr>'
    ras_report = workload_summary.get("ras", {})
    ras_rows = ras_report.get("delta", {}).get("metrics", [])
    ras_sources = ras_report.get("after", {}).get("sources", {})
    ras_source_html = "".join(
        f"<li><code>{html.escape(str(name))}</code>: {html.escape(str(source.get('status', 'unavailable')))}"
        f"{(': ' + html.escape(str(source.get('detail')))) if source.get('detail') else ''}</li>"
        for name, source in sorted(ras_sources.items())
    ) or "<li>No RAS source was available.</li>"
    ras_rows_html = "".join(
        "<tr>"
        f"<td>{html.escape(str(item['source']))}</td>"
        f"<td><code>{html.escape(str(item['metric']))}</code></td>"
        f"<td>{html.escape(format_profile_value(item.get('before', 'N/A'), item.get('unit', '')))}</td>"
        f"<td>{html.escape(format_profile_value(item.get('after', 'N/A'), item.get('unit', '')))}</td>"
        f"<td>{html.escape(format_profile_value(item.get('delta', 'N/A'), item.get('unit', '')))}</td>"
        f"<td>{html.escape(str(item.get('status', 'unavailable')))}</td>"
        "</tr>"
        for item in ras_rows
    ) or '<tr><td colspan="6">No supported RAS counters were exposed by this GPU and host.</td></tr>'
    aer_events = ras_report.get("delta", {}).get("new_aer_events", [])
    aer_event_html = "".join(f"<li><code>{html.escape(str(event))}</code></li>" for event in aer_events) or "<li>None</li>"
    status = html.escape(str(workload_summary.get("status", result.get("Status", "PASS"))))
    test_name = html.escape(str(workload_summary.get("test", result.get("Test Name", "unknown"))))
    gpu_id = html.escape(str(workload_summary.get("gpu_id", result.get("GPU ID", "?"))))
    supported_count = len(counters)
    artifact_files = []
    for pattern in ("*.csv", "*.json", "*.log", "*.nsys-rep", "*.qdrep", "*.sqlite", "*.pftrace"):
        artifact_files.extend(glob.glob(os.path.join(artifact_dir, pattern)))
    artifact_links = " · ".join(
        f'<a href="{html.escape(os.path.basename(path))}">{html.escape(os.path.basename(path))}</a>'
        for path in sorted(dict.fromkeys(artifact_files))
        if os.path.basename(path) != "profile_summary.html"
    ) or "No profile artifacts were found."
    report = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pantheon profile — {test_name} GPU {gpu_id}</title><style>
:root{{color-scheme:dark;--bg:#0b1020;--panel:#151c31;--text:#e8edf8;--muted:#9aa8c5;--line:#2a3657;--good:#67e8a8}}*{{box-sizing:border-box}}body{{margin:0;background:radial-gradient(circle at top right,#1d335e 0,transparent 34%),var(--bg);color:var(--text);font:15px/1.5 Segoe UI,Arial,sans-serif}}main{{max-width:1180px;margin:auto;padding:40px 24px 64px}}h1{{margin:0 0 4px}}h2{{font-size:18px}}.sub,.note{{color:var(--muted)}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:24px 0}}.card,section{{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;margin-top:16px}}.label{{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.06em}}.value{{color:var(--good);font-size:23px;font-weight:700;margin-top:4px;overflow-wrap:anywhere}}table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{text-align:left;padding:10px 8px;border-bottom:1px solid var(--line);vertical-align:top}}th{{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.05em}}code{{color:#65d5ff;overflow-wrap:anywhere}}a{{color:#65d5ff}}</style></head><body><main>
<h1>Pantheon profile</h1><p class="sub">Workload: <code>{test_name}</code> · GPU {gpu_id} · Status: {status} · Duration: {html.escape(str(result.get('Duration (s)', 'N/A')))} seconds · Memory target: {html.escape(str(result.get('Mem Usage (%)', 'N/A')))}%</p>
<div class="grid">{card_html}</div>
<section><h2>Collected counters</h2><p class="note">{supported_count} unique machine-readable counters. Values are medians across profiler replay samples; min–max shows replay variation.</p><table><thead><tr><th>Metric</th><th>Median</th><th>Samples</th><th>Replay range</th></tr></thead><tbody>{rows_html}</tbody></table></section>
<section><h2>RAS and PCIe reliability</h2><p class="note">Counters are snapshots before and after this workload. Delta is the workload interval change; unavailable hardware is never shown as zero.</p><h3>Source availability</h3><ul>{ras_source_html}</ul><table><thead><tr><th>Source</th><th>Metric</th><th>Before</th><th>After</th><th>Delta</th><th>Status</th></tr></thead><tbody>{ras_rows_html}</tbody></table><h3>New Linux AER events</h3><ul>{aer_event_html}</ul></section>
<section><h2>Raw artifacts</h2><p>{artifact_links}</p></section>
</main></body></html>'''
    output_path = os.path.join(artifact_dir, "profile_summary.html")
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(report)
    return output_path


def merge_counter_summaries(paths):
    merged = {}
    counts = {}
    for path in paths or []:
        for key, value in summarize_hardware_counter_file(path).items():
            if key not in merged:
                merged[key] = value
            else:
                counts[key] = counts.get(key, 1) + 1
                merged[f"{key} #{counts[key]}"] = value
    return merged


def process_timeout_seconds(test_name, duration, profile):
    """Wall-clock budget for kernel subprocesses (init + warmup + duration)."""
    if profile:
        return None
    if test_name == "tlb_avalanche":
        return duration * 4 + 1800
    if test_name == "cache_lat":
        return duration * 12 + 3600
    if test_name in ("ras_validator", "memory_read", "memory_read_agg",
                     "memory_write", "memory_write_agg"):
        return duration * 12 + 3600
    return duration * 2 + 300


def wait_for_processes(procs, timeout):
    start_wait = time.time()
    while True:
        all_done = True
        for proc_info in procs:
            p = proc_info["process"]
            if p is None:
                continue
            if p.poll() is None:
                all_done = False

        if all_done:
            return False

        if timeout is not None and time.time() - start_wait > timeout:
            tprint(f"\n[WATCHDOG] Test exceeded {timeout}s limit. Terminating...")
            for proc_info in procs:
                p = proc_info["process"]
                if p is None:
                    continue
                if p.poll() is None:
                    terminate_process_tree(p)
            return True

        time.sleep(1)


def run_profile_telemetry_pass(test_name, proc_infos, gpu_ids, duration, monitor, telemetry_dir):
    """Run a clean workload pass for profile throughput and hardware telemetry.

    Nsight Compute replays kernels and spends substantial time in setup and
    report generation. Its process-level stdout and telemetry therefore are
    not suitable for the benchmark row. A direct pass gives the profile the
    same workload-only measurements as a normal run while preserving the
    profiler artifacts from the counter and trace passes.
    """
    monitor.start_collection(gpu_ids, telemetry_dir, test_name)
    outputs = {}
    errors = []
    try:
        for proc_info in proc_infos:
            gpu = proc_info["gpu"]
            try:
                process = subprocess.Popen(
                    proc_info["workload_argv"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    universal_newlines=True,
                    start_new_session=True,
                    # The argv carries the device number that environment gives.
                    env=proc_info.get("workload_env"),
                )
                # It runs in a session of its own, so an interrupt that does
                # not reach it would leave it loading the GPU.
                ACTIVE_PROCS.append(process)
                try:
                    stdout, stderr = process.communicate(
                        timeout=process_timeout_seconds(test_name, duration, False),
                    )
                except subprocess.TimeoutExpired:
                    terminate_process_tree(process)
                    stdout, stderr = process.communicate()
                    errors.append(f"Telemetry pass timed out for GPU {gpu}.")
                outputs[gpu] = (stdout or "", stderr or "", process.returncode)
                if process.returncode:
                    errors.append(f"Telemetry pass failed for GPU {gpu} (code {process.returncode}).")
            except OSError as exc:
                errors.append(f"Telemetry pass could not launch on GPU {gpu}: {exc}")
    finally:
        stats = monitor.stop_collection()
    return stats, outputs, errors


def execute_test(test_name, gpu_ids, duration, mem_pct, platform, run_dir, monitor, profile=False, verify=False, inject_error=False, inject_spec=None):
    """Run one workload on the selected GPUs."""
    global ACTIVE_PROCS
    ACTIVE_PROCS = []
    procs = []
    rows = []
    run_had_errors = False
    ras_before_by_gpu = {}
    reliability_dirs = {}

    telemetry_dir = run_dir
    if profile and len(gpu_ids) == 1:
        telemetry_dir = profile_artifact_dir(run_dir, test_name, gpu_ids[0])
        ensure_dir(telemetry_dir)
    for gpu in gpu_ids:
        reliability_dir = (
            profile_artifact_dir(run_dir, test_name, gpu)
            if profile else reliability_artifact_dir(run_dir, test_name, gpu)
        )
        ensure_dir(reliability_dir)
        reliability_dirs[gpu] = reliability_dir
        ras_before_by_gpu[gpu] = collect_ras_snapshot(platform, gpu)
    log(f"Collecting RAS and PCIe reliability snapshots for {test_name}...")
    monitor.start_collection(gpu_ids, telemetry_dir, test_name)
    try:
        procs.extend(run_test(
            test_name, gpu_ids, duration, mem_pct, platform, run_dir,
            profile, verify, inject_error, ras_before_by_gpu, inject_spec,
        ))

        # Nsight Compute legitimately replays a workload once per counter group.
        # A normal stress-test timeout would abort a complete --profile capture.
        wait_for_processes(procs, process_timeout_seconds(test_name, duration, profile))
    except KeyboardInterrupt:
        print("\n[PANTHEON] Interrupted by user.")
        for proc_info in procs:
            # A GPU whose launch failed has no process. Calling .poll() on it
            # raised AttributeError, which main() handles as an ordinary workload
            # error: the run recorded a failure and started the next test, and
            # every workload after the failed one was left running.
            terminate_process_tree(proc_info.get("process"))
        raise
    finally:
        hw_stats = monitor.stop_collection()
        for proc_info in procs:
            for line in release_profiler_clocks(proc_info):
                tprint(line)

    telemetry_outputs = {}
    if profile:
        telemetry_infos = [item for item in procs if item.get("process") is not None and item["process"].returncode == 0]
        if telemetry_infos:
            telemetry_stats, telemetry_outputs, telemetry_errors = run_profile_telemetry_pass(
                test_name, telemetry_infos, gpu_ids, duration, monitor, telemetry_dir,
            )
            hw_stats = telemetry_stats
            if telemetry_errors:
                run_had_errors = True
                for detail in telemetry_errors:
                    tprint(f"[ERROR] {detail}")

    trial_status_by_gpu = {gpu: "PASS" for gpu in gpu_ids}
    failure_by_gpu = {}
    reported_system_events = set()
    skip_reasons = {}
    parsed = []
    for proc_info in procs:
        gpu = proc_info["gpu"]
        p = proc_info["process"]
        component_name = proc_info["test_name"]
        proc_info["output_thread"].join() if proc_info.get("output_thread") else None
        profiler_out = proc_info.get("stdout", "")
        telemetry_sample = telemetry_outputs.get(gpu)
        if telemetry_sample is not None:
            out, err, returncode = telemetry_sample
            throughput, unit, status, had_error, pantheon_lines = parse_kernel_output(
                out, err, returncode, test_name=component_name)
        elif proc_info.get("launch_error"):
            out = ""
            err = proc_info["launch_error"]
            throughput, unit, status, had_error = 0.0, "ERR", "FAIL", True
            pantheon_lines = [err]
        else:
            out = profiler_out
            err = proc_info["stderr"]
            throughput, unit, status, had_error, pantheon_lines = parse_kernel_output(
                out, err, p.returncode, test_name=component_name)
        if status == "SKIP" and not had_error:
            # The row says SKIP and why, so it is neither a measurement nor a
            # pass: the verdict does not count it as a workload that ran.
            skip_reasons[gpu] = find_skip_reason(out, err) or "workload skipped itself"
            trial_status_by_gpu[gpu] = "SKIP"
        if had_error:
            run_had_errors = True
            trial_status_by_gpu[gpu] = "FAIL"
            exit_code = p.returncode if p is not None else "launch"
            failure_by_gpu[gpu] = classify_failure(
                out, err, returncode if telemetry_sample is not None else (p.returncode if p is not None else None))
            tprint(f"[ERROR] GPU {gpu} Test Failed ({test_name}, code {exit_code}, {failure_by_gpu[gpu]['Failure Kind']}):")
        for line in pantheon_lines:
            if line:
                tprint(line)

        if p is not None and p.returncode == 0 and proc_info["profiler"]:
            if proc_info["profiler"] == "HIP":
                csv_path = extract_profiler_data(component_name, gpu, proc_info["profile_artifact_dir"])
                if csv_path:
                    proc_info["profile_files"].append(csv_path)
                if not proc_info["profile_metrics"]:
                    # No counters were collected (see probe_hip_counter_collection): the runtime trace of the short first run is the profiler output.
                    proc_info["trace_files"] = collect_trace_artifacts(proc_info["profile_artifact_dir"])
            elif proc_info["profiler"] == "CUDA":
                csv_path = os.path.join(
                    proc_info["profile_artifact_dir"],
                    "hardware_counters.csv",
                )
                with open(csv_path, "w", encoding="utf-8") as f:
                    f.write(profiler_out)
                proc_info["profile_files"].append(csv_path)
                print(f"[PANTHEON] Extracted NVIDIA hardware counters to: {csv_path}")

            if proc_info["trace_cmd"]:
                trace_log = os.path.join(proc_info["profile_artifact_dir"], "trace.log")
                log(f"Collecting {platform} timeline trace for {component_name} on GPU {gpu}...")
                trace_result = subprocess.run(
                    proc_info["trace_cmd"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=False,
                )
                with open(trace_log, "w", encoding="utf-8") as handle:
                    handle.write(trace_result.stdout or "")
                    if trace_result.stderr:
                        handle.write("\n--- stderr ---\n")
                        handle.write(trace_result.stderr)
                if trace_result.returncode:
                    run_had_errors = True
                    trial_status_by_gpu[gpu] = "FAIL"
                    tprint(f"[ERROR] Timeline trace failed for GPU {gpu} (code {trace_result.returncode}).")
                proc_info["trace_files"] = collect_trace_artifacts(proc_info["profile_artifact_dir"])
                if not trace_result.returncode and not any(path.endswith(".nsys-rep") for path in proc_info["trace_files"]):
                    imported_reports, import_error = import_nsys_qdstrm(proc_info["profile_artifact_dir"])
                    if imported_reports:
                        proc_info["trace_files"] = collect_trace_artifacts(proc_info["profile_artifact_dir"])
                        tprint(f"[PANTHEON] Imported Nsight Systems trace report for GPU {gpu}.")
                    else:
                        run_had_errors = True
                        trial_status_by_gpu[gpu] = "FAIL"
                        detail = f": {import_error}" if import_error else ""
                        tprint(f"[ERROR] Timeline trace did not produce an Nsight Systems report for GPU {gpu}{detail}")

            update_profile_manifest(
                proc_info["profile_manifest"],
                status="complete" if trial_status_by_gpu[gpu] in ("PASS", "SKIP") else "failed",
                artifacts={
                    "counter_files": proc_info["profile_files"],
                    "trace_files": proc_info["trace_files"],
                    "logs": [trace_log] if proc_info["trace_cmd"] else [],
                },
                commands={
                    "counter": proc_info["profile_cmd"],
                    "trace": shell_join(proc_info["trace_cmd"]) if proc_info["trace_cmd"] else "",
                },
            )

        elif proc_info["profiler"]:
            counter_log = os.path.join(proc_info["profile_artifact_dir"], "counter.log")
            with open(counter_log, "w", encoding="utf-8") as handle:
                handle.write(out or "")
                if err:
                    handle.write("\n--- stderr ---\n")
                    handle.write(err)
            run_had_errors = True
            trial_status_by_gpu[gpu] = "FAIL"
            update_profile_manifest(
                proc_info["profile_manifest"],
                status="failed",
                artifacts={"counter_files": [], "trace_files": [], "logs": [counter_log]},
                commands={"counter": proc_info["profile_cmd"], "trace": ""},
            )

        parsed.append((gpu, throughput, unit, status, throughput_variance_percent(out)))

    for gpu in gpu_ids:
        stats = hw_stats.get(gpu, {})
        gpu_result = next((item for item in parsed if item[0] == gpu), None)
        throughput = gpu_result[1] if gpu_result else 0.0
        unit = gpu_result[2] if gpu_result else ""
        throughput_variance = gpu_result[4] if gpu_result else "N/A"
        if trial_status_by_gpu[gpu] == "FAIL":
            throughput = 0.0
            unit = "ERR"
        gpu_proc_infos = [item for item in procs if item["gpu"] == gpu]
        commands = [item["workload_cmd"] for item in gpu_proc_infos]
        profile_commands = [item["profile_cmd"] for item in gpu_proc_infos if item["profile_cmd"]]
        profile_files = [path for item in gpu_proc_infos for path in item["profile_files"]]
        counter_summary = merge_counter_summaries(profile_files)

        row = build_result_row(
            test_name,
            gpu,
            duration,
            mem_pct,
            throughput,
            unit,
            stats,
            status=trial_status_by_gpu[gpu],
            commands=commands,
            profile_commands=profile_commands,
            profile_files=profile_files,
            counter_summary=counter_summary,
            throughput_variance=throughput_variance,
        )
        if trial_status_by_gpu[gpu] == "SKIP":
            row["Skip Reason"] = skip_reasons.get(gpu, "workload skipped itself")
        if trial_status_by_gpu[gpu] == "FAIL":
            # Kept in the row, so the report still explains the failure after
            # the run directory is gone.
            row.update(failure_by_gpu.get(gpu) or {
                "Failure Kind": "abort", "Exit Code": "N/A",
                "Failure Detail": "the profiler or trace step failed; the workload itself reported no error"})
        launch_errors = [item["launch_error"] for item in gpu_proc_infos if item.get("launch_error")]
        if launch_errors:
            row["Failure Stage"] = "launch"
            row["Failure Reason"] = " || ".join(launch_errors)
        ras_after = collect_ras_snapshot(platform, gpu)
        ras_delta = diff_ras_snapshots(ras_before_by_gpu.get(gpu, {}), ras_after)
        ras_report = {
            "before": ras_before_by_gpu.get(gpu, {}),
            "after": ras_after,
            "delta": ras_delta,
        }
        ras_path = os.path.join(reliability_dirs[gpu], "ras.json")
        with open(ras_path, "w", encoding="utf-8") as handle:
            json.dump(ras_report, handle, indent=2, cls=NumpyEncoder, allow_nan=False)
        ras_summary = summarize_ras_delta(ras_delta, ras_before_by_gpu.get(gpu, {}), ras_after)
        row["RAS Status"] = ras_summary["status"]
        # The row is what gets published; the full snapshot is in ras.json.
        ras_roles = pci_roles(ras_after)
        ras_roles.update({a: r for a, r in pci_roles(ras_before_by_gpu.get(gpu, {})).items() if a not in ras_roles})
        row["RAS Error Delta"] = " || ".join(public_ras_details(ras_summary["details"], ras_roles)) or "None"
        row["RAS Counters"] = public_ras_counters(ras_before_by_gpu.get(gpu, {}), ras_after, ras_roles)
        row["RAS Sources"] = public_ras_sources(ras_after)
        row["RAS Events"] = public_ras_events(ras_delta)
        row["RAS Report"] = redact_host_paths(ras_path, build_paths=False)
        if ras_summary["status"] != "CLEAN":
            tprint(f"[RAS] GPU {gpu} {ras_summary['status']}: {row['RAS Error Delta']}")
        for event in ras_summary.get("system_events", []):
            if event not in reported_system_events:
                reported_system_events.add(event)
                tprint(f"[RAS] System-level kernel log line (names none of the GPUs under test, "
                       f"not counted against a GPU): {event}")

        if profile and gpu_proc_infos:
            proc_info = gpu_proc_infos[0]
            row["Profile Artifact Directory"] = redact_host_paths(proc_info["profile_artifact_dir"], build_paths=False)
            row["Profile Manifest"] = redact_host_paths(proc_info["profile_manifest"], build_paths=False)
            row["Profiler Trace Files"] = redact_host_paths(" || ".join(proc_info["trace_files"]), build_paths=False)
            workload_summary = {
                "test": test_name,
                "gpu_id": gpu,
                "status": trial_status_by_gpu[gpu],
                "result": row,
                "counter_summary": counter_summary,
                "ras": ras_report,
            }
            with open(
                os.path.join(proc_info["profile_artifact_dir"], "summary.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(workload_summary, handle, indent=2, cls=NumpyEncoder, allow_nan=False)
            html_summary = generate_profile_html(
                proc_info["profile_artifact_dir"], workload_summary, profile_files,
            )
            row["Profile HTML Summary"] = html_summary
            update_profile_manifest(
                proc_info["profile_manifest"],
                html_summary=html_summary,
                ras_before=ras_before_by_gpu.get(gpu, {}),
                ras_after=ras_after,
                ras_report=ras_path,
            )
        rows.append(row)
        tprint(f"[RESULT] GPU {gpu} | {row['Score']} {row['Unit']} | {row['Avg Temp (C)']}C Avg / {row['Max Temp (C)']}C Max | {row['Avg Power (W)']}W Avg / {row['Max Power (W)']}W Max")

    return rows, run_had_errors


def build_arg_parser():
    parser = argparse.ArgumentParser(description="PANTHEON: Universal GPU Stress Suite")
    parser.add_argument("--version", action="version", version=f"%(prog)s {PANTHEON_VERSION}")
    parser.add_argument("--test", type=str, default="all",
                        help=f"Target: a test name, a suite name ({', '.join(SUITES)}), or 'all'")
    parser.add_argument("--duration", type=int, default=30, help="Duration in seconds per test")
    parser.add_argument("--gpu", type=str, default="all", help="Comma separated list of GPU IDs (e.g. 0,1) or 'all'")
    parser.add_argument("--mem", type=int, default=99, help="Percentage of free VRAM to use (Default: 99)")
    parser.add_argument("--profile", action="store_true", help="Wrap execution in ncu/rocprof to dump hardware counters")
    verify_group = parser.add_mutually_exclusive_group()
    verify_group.add_argument(
        "--verify", dest="verify", action="store_true", default=True,
        help="Run validation after each workload to check for Silent Data Corruption (default)",
    )
    verify_group.add_argument(
        "--skip_verify", dest="verify", action="store_false",
        help="Skip validation after each workload",
    )
    parser.add_argument("--inject_error", action="store_true", help="Inject a hardware fault to test SDC verification")
    parser.add_argument(
        "--inject_spec", type=str, default=None, metavar="SPEC",
        help="Software fault model for evaluating detection, e.g. class=stuck0,index=4096,bit=7 "
             "(see kernels/common/fault_inject.h). Only workloads that carry the model apply it.",
    )
    parser.add_argument("--platform", choices=["auto", "cuda", "hip", "mock"], default="auto", help="Compiler backend override")
    parser.add_argument(
        "--build-only", action="store_true",
        help="Compile the workloads for the platform into the build cache and exit, without touching a GPU. "
             "For installations that compile ahead of time: set PANTHEON_BUILD_CACHE_DIR, and PANTHEON_CUDA_ARCH "
             "(for example 9.0) or TARGET_GFX (for example gfx942) for the cards the binaries are for.",
    )
    return parser


def main():
    run_had_errors = False
    args = build_arg_parser().parse_args()
    install_termination_handlers()

    try:
        validate_run_parameters(args.duration, args.mem)
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    if args.inject_error and not args.verify:
        print("[ERROR] --inject_error requires --verify")
        sys.exit(1)
    if args.inject_spec and not args.verify:
        print("[ERROR] --inject_spec requires --verify")
        sys.exit(1)

    try:
        queue = resolve_test_queue(args.test)
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        print(f"Available suites: {', '.join(SUITES.keys())}")
        sys.exit(1)

    # --- Setup ---
    platform = detect_platform(args.platform)
    if platform == "UNKNOWN": sys.exit("Error: No compiler found.")

    if args.build_only:
        unavailable = build_kernels(platform)
        print(f"[PANTHEON] Workloads for {platform} are in {BUILD_DIR}")
        if unavailable:
            print(f"[ERROR] {len(unavailable)} workload(s) did not compile; see above.")
            sys.exit(1)
        sys.exit(0)

    monitor = HardwareMonitor(platform)

    # --- GPU Discovery ---
    global DEVICE_ORDINALS, VISIBLE_GPU_IDS
    avail_count = monitor.get_gpu_count()
    gpu_info = get_gpu_static_info(platform)
    monitor.temp_limits = {g.get("id"): g.get("temp_slowdown_c") for g in gpu_info}
    monitor.rated_clocks = {g.get("id"): g.get("max_graphics_clock_mhz") for g in gpu_info}
    uuids_by_id = {g.get("id"): g.get("uuid") for g in gpu_info}
    visible = resolve_visible_devices(
        platform, avail_count, [uuids_by_id.get(index) for index in range(avail_count)],
    )
    if platform == "CUDA":
        # nvidia-smi lists cards in PCI bus order and CUDA, left alone, lists
        # the fastest first. On a machine with two kinds of card those differ,
        # and a workload would run on one card while Pantheon read another.
        previous_order = os.environ.get("CUDA_DEVICE_ORDER")
        if previous_order not in (None, "PCI_BUS_ID"):
            log(f"CUDA_DEVICE_ORDER={previous_order} replaced by PCI_BUS_ID, so GPU numbers match nvidia-smi.")
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    for note in visible["notes"]:
        log(note)
    try:
        target_gpus = parse_gpu_selection(args.gpu, avail_count, visible)
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)
    if visible["restricted"]:
        DEVICE_ORDINALS = dict(visible["ordinals"])
        VISIBLE_GPU_IDS = set(visible["allowed"])
        hidden = [gpu for gpu in range(avail_count) if gpu not in VISIBLE_GPU_IDS]
        log(
            f"{visible['variable']}={visible['value']}: this run may use GPU "
            f"{', '.join(str(gpu) for gpu in sorted(VISIBLE_GPU_IDS))}"
            + (f"; GPU {', '.join(str(gpu) for gpu in hidden)} hidden from it." if hidden else ".")
        )

    queue, skipped_tests = filter_gpu_compatible_tests(queue, len(target_gpus))
    for test_name, required_gpu_count in skipped_tests:
        log(
            f"Skipping {test_name}: requires at least {required_gpu_count} "
            f"selected GPUs; found {len(target_gpus)}."
        )

    if args.profile:
        try:
            validate_profile_tools(platform, discover_profile_tools(platform))
        except ProfileUnavailableError as exc:
            print(f"[ERROR] {exc}")
            sys.exit(1)

    build_failures = build_kernels(platform)

    # --- NEW: Display GPU Information ---
    print("\n" + "="*60)
    print(f"PANTHEON SYSTEM DETECTED (v{PANTHEON_VERSION})")
    print("="*60)
    gpu_info = visible_gpu_static_info(gpu_info)
    if not gpu_info:
        print(f"Platform: {platform} (No detailed GPU info available via SMI)")
    else:
        for g in gpu_info:
            memory = ""
            if g.get("memory_vendor") not in (None, "N/A"):
                memory = f" | {g.get('memory_type', 'N/A')} ({g['memory_vendor']})"
            print(f"GPU {g['id']}: [{g['manufacturer']}] {g['name']} | {g['memory_total']} VRAM{memory} | UUID: {g['uuid']}")
    print(f"Questions and results: {COMMUNITY_URL}")
    print("="*60 + "\n")

    # --- Result Folder Setup ---
    timestamp_str = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(RESULTS_BASE_DIR, timestamp_str)
    ensure_dir(run_dir)
    ensure_dir(DATABASE_DIR)
    
    log(f"Run ID: {timestamp_str}")
    incremental_snapshot = get_system_snapshot(platform)
    if incremental_snapshot.get("run_setting"):
        log(f"Run setting declared with {RUN_SETTING_ENV} and written to every report: {incremental_snapshot['run_setting']}")
    incremental_sequence = 0
    interconnect_before = nvidia_interconnect_snapshot() if platform == "CUDA" else None
    interconnect_line = describe_interconnect(interconnect_before)
    if interconnect_line:
        log(interconnect_line)

    if args.test in SUITES:
        log(f"Running test suite: {args.test.upper()} ({len(queue)} tests)")
    if args.profile:
        log("--profile collects exhaustive counters and traces; selected GPUs run serially.")

    # --- Main Loop ---
    final_results = []

    for test in queue:
        log(f"--- STARTING TEST: {test.upper()} ---")
        if test in build_failures:
            reason = build_failures[test]
            for gpu in target_gpus:
                final_results.append(build_failure_row(
                    test, gpu, args.duration, args.mem, reason, "compile",
                ))
            run_had_errors = True
            incremental_sequence += 1
            write_incremental_workload_reports(
                incremental_snapshot, final_results[-len(target_gpus):],
                timestamp_str, incremental_sequence,
            )
            log(f"--- SKIPPED TEST: {test.upper()} (compile failure) ---\n")
            continue

        skip_reason = profile_skip_reason(test, platform) if args.profile else ""
        if skip_reason:
            tprint(f"[SKIP] {test}: {skip_reason}")
            skip_rows = [build_profile_skip_row(test, gpu, args.duration, args.mem, skip_reason) for gpu in target_gpus]
            final_results.extend(skip_rows)
            incremental_sequence += 1
            write_incremental_workload_reports(
                incremental_snapshot, skip_rows, timestamp_str, incremental_sequence,
            )
            log(f"--- SKIPPED TEST: {test.upper()} (not profiled) ---\n")
            continue

        gpu_batches = [[gpu] for gpu in target_gpus] if args.profile else [target_gpus]
        for gpu_batch in gpu_batches:
            try:
                rows, had_errors = execute_test(
                    test, gpu_batch, args.duration, args.mem, platform, run_dir,
                    monitor, args.profile, args.verify, args.inject_error,
                    args.inject_spec,
                )
            except KeyboardInterrupt:
                # 130, SIGINT's code. Exit 0 is what a clean pass returns, so a run
                # stopped halfway through the queue was indistinguishable from one
                # that finished.
                sys.exit(130)
            except Exception as exc:
                reason = f"Unhandled workload setup error: {exc}"
                tprint(f"[ERROR] {test} on GPU(s) {gpu_batch}: {reason}")
                rows = [
                    build_failure_row(
                        test, gpu, args.duration, args.mem, reason, "launch",
                    )
                    for gpu in gpu_batch
                ]
                had_errors = True
            run_had_errors = run_had_errors or had_errors
            final_results.extend(rows)
            incremental_sequence += 1
            write_incremental_workload_reports(
                incremental_snapshot, rows, timestamp_str, incremental_sequence,
            )
            cooldown_after_workload(args.duration)

        log(f"--- FINISHED TEST: {test.upper()} ---\n")

    # --- Report Generation ---
    df = pd.DataFrame(table_rows(final_results))
    
    print("\n" + "="*80)
    print("FINAL SUMMARY REPORT")
    print("="*80)
    
    # CONSOLE: Drop the noisy columns
    cols_to_hide = [
        "Description", "Max Fan (%)", "PCIe Width", "PCIe Gen",
        "Volts Core (mV)", "Volts SoC (mV)", "Limit Reason", "Efficiency",
        "Version", "Command Lines", "Profiler Command Lines",
        "Profiler Counter Files",
        "Avg Mem Clock (MHz)", "Max Mem Clock (MHz)", "Max Edge Temp (C)", "Max Hotspot Temp (C)",
        "Thermal Margin (C)", "Throttle Power (s)", "Throttle Thermal (s)", "Throttle Power Brake (s)",
        "Power Violation (s)", "Thermal Violation (s)", "Start Temp (C)", "Start Power (W)",
        "Start GPU Util (%)", "Start Mem Used (MiB)", "Start Clock (MHz)", "Start Mem Clock (MHz)",
        "Other GPU Processes", "Host Load 1m (start)",
        *RAS_STRUCTURED_FIELDS,
    ]
    
    # CONSOLE: Abbreviate headers so the table fits horizontally
    compact_headers = {
        "Duration (s)": "Dur(s)",
        "Mem Usage (%)": "Mem(%)",
        "Avg Temp (C)": "AvgT",
        "Max Temp (C)": "MaxT",
        "Avg Mem Temp (C)": "AvgMemT",
        "Max Mem Temp (C)": "MaxMemT",
        "Avg Power (W)": "AvgPwr",
        "Max Power (W)": "MaxPwr",
        "Avg Clock(MHz)": "Clk(MHz)"
    }
    
    console_df = df.drop(columns=cols_to_hide, errors='ignore').rename(columns=compact_headers)
    
    # Print the compact version to the terminal (rounded to 1 decimal place to save space)
    table_str = console_df.round(1).to_string(index=False)
    # ANSI Color Codes
    RED = '\033[91m'
    RESET = '\033[0m'
    # Print line by line, painting the row red if it contains the "ERR" unit flag
    for line in table_str.split('\n'):
        if " ERR " in line:
            print(f"{RED}{line}{RESET}")
        else:
            print(line)


    print("="*80)

    # The verdict: one word per GPU and the evidence.
    interconnect_after = nvidia_interconnect_snapshot() if platform == "CUDA" else None
    interconnect_found = interconnect_findings(interconnect_before, interconnect_after) if interconnect_before else {}
    verdicts = []
    for gid in target_gpus:
        name = next((g.get("name") for g in (gpu_info or []) if g.get("id") == gid), None) or f"GPU {gid}"
        assessment = assess_gpu(final_results, gid, name, interconnect=interconnect_found.get(gid))
        verdicts.append(assessment)
        print(format_verdict(assessment))
    print("="*80)

    # FILES: Save EVERYTHING (including full names and hidden metrics)
    csv_path = os.path.join(run_dir, "summary.csv")
    xlsx_path = os.path.join(run_dir, "summary.xlsx")
    df.to_csv(csv_path, index=False)
    try:
        df.to_excel(xlsx_path, index=False)
    except ImportError:
        # openpyxl is an optional extra on purpose -- it is reachable only
        # from this one call, and requiring it would put a spreadsheet
        # writer on every machine that only ever reads the CSV and JSON
        # written beside it. Say that, rather than printing a raw
        # ModuleNotFoundError that reads like a failed run.
        print(f"[PANTHEON] Skipped {os.path.basename(xlsx_path)} (optional): "
              f"install openpyxl for it, e.g. pip install 'pantheon-gpu[reports]'. "
              f"The same rows are in {os.path.basename(csv_path)}.")
    except Exception as exc:
        print(f"[PANTHEON] Warning: Could not write Excel report {xlsx_path}: {exc}")

    # 2. Save Full Database Snapshot (JSON) in database/ folder
    log("Generating Database Snapshot...")
    full_snapshot = get_system_snapshot(platform)
    full_snapshot["test_results"] = final_results
    full_snapshot["verdicts"] = verdicts
    if interconnect_before is not None:
        full_snapshot["interconnect"] = {
            "before": interconnect_before,
            "after": interconnect_after,
            "findings": {str(gpu): reasons for gpu, reasons in sorted(interconnect_found.items())},
        }
    
    db_file = os.path.join(DATABASE_DIR, f"pantheon_report_{timestamp_str}.json")
    
    with open(db_file, "w") as f:
        # Added cls=NumpyEncoder to automatically convert int64/float64 types
        json.dump(full_snapshot, f, indent=4, cls=NumpyEncoder)
    
    log(f"Snapshot saved to: {db_file}")
    log(f"Share this report or ask a question: {COMMUNITY_URL}")

    # --- SYSTEM EXIT HOOK ---
    if run_had_errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
