#!/usr/bin/env python3
"""
Cross-Platform Real OS Process RAM (RSS / PSS / Private) Measurement Harness (CW2).

Spawns real local worker processes and a single-process multiplexed loopback coordinator
to measure actual OS memory footprints (Linux /proc/<pid>/smaps_rollup PSS & RSS;
Windows PROCESS_MEMORY_COUNTERS_EX WorkingSetSize & PrivateUsage), fits an empirical
affine model, and compares measured footprints transparently against the paper's
modeled engineering constants (780 + K*160 MiB Local RO vs Thin Cloud Control Plane).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Sequence

from verify_engine_v3 import (
    cloud_client_ram_mib,
    compute_client_scaling,
    local_ro_shared_ram_mib,
)

MIB = 1024.0 * 1024.0
KIB_PER_MIB = 1024.0

_WORKER_CODE = """\
import ast, hashlib, http.client, json, re, sqlite3, sys, time
# Minimal read-only local agent runtime footprint (stdlib parser/index/json buffers)
buf = [f"def fn_{i}(x): return x + {i}" for i in range(4000)]
parsed = ast.parse("\\n".join(buf[:200]))
_digest = hashlib.sha256("\\n".join(buf).encode("utf-8")).hexdigest()
sys.stdout.write(f"READY {len(buf)} {len(parsed.body)}\\n")
sys.stdout.flush()
for _line in sys.stdin:
    if _line.strip() == "QUIT":
        break
"""

_COORDINATOR_CODE = """\
import asyncio, json, sys

async def run(stream_count: int) -> None:
    # 64k-token equivalent UTF-8 spine buffer (~256 KiB) + JSON result slots + K live loopback streams
    spine = ("shared_repo_spine_token " * 11000).encode("utf-8")
    slots = [json.dumps({"shard_id": f"s-{i:04d}", "severity": "NONE", "line_refs": [1, 2], "rationale": "ok"}) for i in range(stream_count)]

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await reader.read(64)
            await asyncio.sleep(30.0)
        except Exception:
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    clients = []
    for i in range(stream_count):
        r, w = await asyncio.open_connection("127.0.0.1", port)
        w.write(b"PING")
        await w.drain()
        clients.append((r, w))

    sys.stdout.write(f"READY {len(clients)} {len(spine)} {len(slots)}\\n")
    sys.stdout.flush()

    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, sys.stdin.readline)

    for _r, w in clients:
        w.close()
    server.close()

asyncio.run(run(int(sys.argv[1])))
"""


def parse_linux_smaps_rollup(text: str) -> dict[str, float]:
    """Parse Linux /proc/<pid>/smaps_rollup KiB fields into MiB values."""
    vals_kib: dict[str, float] = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z_]+):\s+(\d+)\s+kB", line.strip())
        if m:
            vals_kib[m.group(1)] = float(m.group(2))
    if "Rss" not in vals_kib or "Pss" not in vals_kib:
        raise ValueError("smaps_rollup text missing required Rss/Pss entries")
    priv_dirty = vals_kib.get("Private_Dirty", 0.0) / KIB_PER_MIB
    priv_clean = vals_kib.get("Private_Clean", 0.0) / KIB_PER_MIB
    return {
        "rss_mib": round(vals_kib["Rss"] / KIB_PER_MIB, 4),
        "pss_mib": round(vals_kib["Pss"] / KIB_PER_MIB, 4),
        "private_dirty_mib": round(priv_dirty, 4),
        "private_mib": round(priv_dirty + priv_clean, 4),
    }


def _measure_windows_memory(pid: int) -> dict[str, Any]:
    """Query Windows WorkingSetSize (RSS) and PrivateUsage via psapi.GetProcessMemoryInfo."""
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, int(pid))
    if not handle:
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        raise OSError(f"OpenProcess failed for pid={pid}")
    try:
        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if not ok:
            raise OSError(f"GetProcessMemoryInfo failed for pid={pid}")
        rss_mib = round(counters.WorkingSetSize / MIB, 4)
        priv_mib = round(counters.PrivateUsage / MIB, 4)
        return {
            "pid": int(pid),
            "rss_mib": rss_mib,
            "pss_mib": None,
            "pss_supported": False,
            "private_mib": priv_mib,
            "effective_mib": priv_mib,
            "effective_metric": "PrivateUsage",
            "platform": sys.platform,
            "provenance": "MEASURED_OS_PROCESS",
        }
    finally:
        kernel32.CloseHandle(handle)


def _measure_linux_memory(pid: int) -> dict[str, Any]:
    """Query Linux /proc/<pid>/smaps_rollup (PSS+RSS) with fallback to /proc/<pid>/status VmRSS."""
    rollup_path = Path(f"/proc/{pid}/smaps_rollup")
    if rollup_path.is_file():
        try:
            parsed = parse_linux_smaps_rollup(rollup_path.read_text(encoding="utf-8"))
            return {
                "pid": int(pid),
                "rss_mib": parsed["rss_mib"],
                "pss_mib": parsed["pss_mib"],
                "pss_supported": True,
                "private_mib": parsed["private_mib"],
                "effective_mib": parsed["pss_mib"],
                "effective_metric": "PSS",
                "platform": sys.platform,
                "provenance": "MEASURED_OS_PROCESS",
            }
        except (OSError, ValueError):
            pass

    status_path = Path(f"/proc/{pid}/status")
    text = status_path.read_text(encoding="utf-8")
    m = re.search(r"^VmRSS:\s+(\d+)\s+kB", text, flags=re.M)
    if not m:
        raise OSError(f"Could not read VmRSS for pid={pid}")
    rss_mib = round(float(m.group(1)) / KIB_PER_MIB, 4)
    return {
        "pid": int(pid),
        "rss_mib": rss_mib,
        "pss_mib": None,
        "pss_supported": False,
        "private_mib": None,
        "effective_mib": rss_mib,
        "effective_metric": "VmRSS",
        "platform": sys.platform,
        "provenance": "MEASURED_OS_PROCESS",
    }


def measure_process_memory(pid: int) -> dict[str, Any]:
    """Measure real OS memory of a live process ID without fabricating unsupported metrics."""
    if sys.platform == "win32":
        return _measure_windows_memory(pid)
    if sys.platform.startswith("linux"):
        return _measure_linux_memory(pid)
    # POSIX fallback via ps -o rss=
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
    rss_mib = round(float(out) / KIB_PER_MIB, 4)
    return {
        "pid": int(pid),
        "rss_mib": rss_mib,
        "pss_mib": None,
        "pss_supported": False,
        "private_mib": None,
        "effective_mib": rss_mib,
        "effective_metric": "ps_rss",
        "platform": sys.platform,
        "provenance": "MEASURED_OS_PROCESS",
    }


def fit_affine_ram_model(samples: Sequence[tuple[int, float]]) -> dict[str, float]:
    """Ordinary least squares affine fit y = intercept_mib + slope_mib_per_worker * n."""
    xs = [float(n) for n, _ in samples]
    ys = [float(m) for _, m in samples]
    if len(set(xs)) < 2:
        raise ValueError("fit_affine_ram_model requires at least 2 distinct worker counts")
    n_pts = len(xs)
    x_bar = sum(xs) / n_pts
    y_bar = sum(ys) / n_pts
    s_xx = sum((x - x_bar) ** 2 for x in xs)
    s_xy = sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys))
    slope = s_xy / s_xx
    intercept = y_bar - slope * x_bar
    ss_tot = sum((y - y_bar) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 if ss_tot == 0.0 else max(0.0, 1.0 - ss_res / ss_tot)
    return {
        "intercept_mib": round(intercept, 4),
        "slope_mib_per_worker": round(slope, 4),
        "r2": round(r2, 6),
    }


def _wait_ready(proc: subprocess.Popen[str], timeout_s: float = 10.0) -> str:
    assert proc.stdout is not None
    if timeout_s <= 0:
        raise TimeoutError(f"Child process pid={proc.pid} did not emit READY within {timeout_s}s")
    stdout = proc.stdout
    q: queue.Queue[str] = queue.Queue(maxsize=1)

    def _reader() -> None:
        try:
            q.put(stdout.readline())
        except Exception:
            q.put("")

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()
    try:
        line = q.get(timeout=timeout_s)
    except queue.Empty:
        raise TimeoutError(
            f"Child process pid={proc.pid} did not emit READY within {timeout_s}s"
        ) from None
    reader_thread.join(timeout=0.1)
    if not line.startswith("READY"):
        raise RuntimeError(f"Unexpected child startup line from pid={proc.pid}: {line!r}")
    return line.strip()


def _terminate_procs(procs: list[subprocess.Popen[str]]) -> None:
    for p in procs:
        try:
            if p.stdin:
                p.stdin.write("QUIT\n")
                p.stdin.flush()
                p.stdin.close()
        except OSError:
            pass
    for p in procs:
        try:
            p.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=3.0)


def run_ram_benchmark(
    worker_counts: Sequence[int] = (1, 2, 4),
    stream_counts: Sequence[int] = (32, 100),
) -> dict[str, Any]:
    """Run live OS memory measurements for worker processes and multiplexed coordinator."""
    worker_sweeps: list[dict[str, Any]] = []
    fit_points: list[tuple[int, float]] = []

    for n in worker_counts:
        procs: list[subprocess.Popen[str]] = []
        try:
            for _ in range(int(n)):
                p = subprocess.Popen(
                    [sys.executable, "-c", _WORKER_CODE],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                procs.append(p)
            for p in procs:
                _wait_ready(p)
            per_pid = [measure_process_memory(p.pid) for p in procs]
            tot_rss = round(sum(m["rss_mib"] for m in per_pid), 3)
            tot_eff = round(sum(m["effective_mib"] for m in per_pid), 3)
            worker_sweeps.append({
                "worker_count": int(n),
                "total_rss_mib": tot_rss,
                "total_effective_mib": tot_eff,
                "effective_metric": per_pid[0]["effective_metric"],
                "pss_supported": per_pid[0]["pss_supported"],
                "per_pid": per_pid,
            })
            fit_points.append((int(n), tot_eff))
        finally:
            _terminate_procs(procs)

    coord_sweeps: list[dict[str, Any]] = []
    for k in stream_counts:
        proc: subprocess.Popen[str] | None = None
        try:
            proc = subprocess.Popen(
                [sys.executable, "-c", _COORDINATOR_CODE, str(int(k))],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            _wait_ready(proc)
            mem = measure_process_memory(proc.pid)
            coord_sweeps.append({
                "stream_count": int(k),
                "rss_mib": mem["rss_mib"],
                "pss_mib": mem["pss_mib"],
                "private_mib": mem["private_mib"],
                "effective_mib": mem["effective_mib"],
                "effective_metric": mem["effective_metric"],
                "pss_supported": mem["pss_supported"],
            })
        finally:
            if proc is not None:
                _terminate_procs([proc])

    affine_fit = fit_affine_ram_model(fit_points)
    coord_by_k = {c["stream_count"]: c["effective_mib"] for c in coord_sweeps}
    pred_w32 = affine_fit["intercept_mib"] + 32.0 * affine_fit["slope_mib_per_worker"]
    pred_w100 = affine_fit["intercept_mib"] + 100.0 * affine_fit["slope_mib_per_worker"]
    c32 = coord_by_k.get(32, coord_sweeps[0]["effective_mib"])
    c100 = coord_by_k.get(100, coord_sweeps[-1]["effective_mib"])
    meas_ratio_32 = round(pred_w32 / max(0.1, c32), 2)
    meas_ratio_100 = round(pred_w100 / max(0.1, c100), 2)

    modeled = compute_client_scaling()
    mod_32 = modeled["ram_ratio_ro_vs_cloud_k32"]
    mod_100 = modeled["ram_ratio_ro_vs_cloud_k100"]
    matches_35_85 = (meas_ratio_32 >= 35.0) and (meas_ratio_100 >= 85.0)

    assumption_note = (
        f"Measured bare stdlib Python workers average {affine_fit['slope_mib_per_worker']:.2f} MiB/worker "
        f"({worker_sweeps[0]['effective_metric']}) vs the paper's modeled 160 MiB/worker + 600 MiB shared LSP "
        f"engineering estimate (780 + 160*K MiB). Measured single-process async coordinator uses {c32:.2f} MiB "
        f"(K=32) and {c100:.2f} MiB (K=100) vs modeled 166.8 / 196.0 MiB. Extrapolated bare-Python ratios "
        f"({meas_ratio_32}x at K=32, {meas_ratio_100}x at K=100) confirm linear worker growth vs flat coordinator "
        f"RAM, while the paper's headline 35.4x-85.6x range remains a modeled full-IDE/LSP engineering assumption."
    )

    return {
        "provenance": "MEASURED_OS_PROCESS",
        "host_os": platform.system(),
        "python_version": platform.python_version(),
        "worker_sweeps": worker_sweeps,
        "coordinator_sweeps": coord_sweeps,
        "measured_worker_affine_fit": affine_fit,
        "modeled_reference": {
            "provenance": modeled["provenance"],
            "local_ro_k32_mib": round(local_ro_shared_ram_mib(32), 1),
            "local_ro_k100_mib": round(local_ro_shared_ram_mib(100), 1),
            "cloud_k32_mib": round(cloud_client_ram_mib(32), 1),
            "cloud_k100_mib": round(cloud_client_ram_mib(100), 1),
            "ram_ratio_ro_vs_cloud_k32": mod_32,
            "ram_ratio_ro_vs_cloud_k100": mod_100,
        },
        "model_comparison": {
            "modeled_ratio_ro_vs_cloud_k32": mod_32,
            "modeled_ratio_ro_vs_cloud_k100": mod_100,
            "measured_extrapolated_ratio_k32": meas_ratio_32,
            "measured_extrapolated_ratio_k100": meas_ratio_100,
            "matches_modeled_35x_85x": matches_35_85,
            "assumption_note": assumption_note,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure real OS process RSS/PSS vs modeled client RAM.")
    parser.add_argument("--worker-counts", default="1,2,4", help="Comma-separated worker counts (default: 1,2,4)")
    parser.add_argument("--stream-counts", default="32,100", help="Comma-separated stream counts (default: 32,100)")
    args = parser.parse_args()
    w_counts = tuple(int(x.strip()) for x in args.worker_counts.split(",") if x.strip())
    s_counts = tuple(int(x.strip()) for x in args.stream_counts.split(",") if x.strip())
    report = run_ram_benchmark(worker_counts=w_counts, stream_counts=s_counts)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
