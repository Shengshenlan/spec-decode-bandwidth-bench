"""1 Hz NVIDIA GPU hardware telemetry daemon for anti-drift auditing (#22).

Polls ``nvidia-smi`` in a background thread every ``interval_s`` seconds and
appends compact JSONL records containing wall/monotonic timestamps, SM/memory
clocks, temperature, power draw, P-state, active clock-throttle bitmask, and
memory usage.

All parsing and summary helpers are pure Python so they can be unit-tested
offline without a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

NVIDIA_SMI_FIELDS: tuple[str, ...] = (
    "clocks.current.sm",
    "clocks.current.memory",
    "temperature.gpu",
    "power.draw",
    "pstate",
    "clocks_event_reasons.active",
    "memory.used",
)

NVIDIA_SMI_FALLBACK_FIELDS: tuple[str, ...] = (
    "clocks.current.sm",
    "clocks.current.memory",
    "temperature.gpu",
    "power.draw",
    "pstate",
    "clocks_throttle_reasons.active",
    "memory.used",
)

# Standard NVML clock throttle reason bits (excluding idle / app-clocks-setting).
SIGNIFICANT_THROTTLE_MASK = (
    0x0000000000000004  # SwPowerCap
    | 0x0000000000000008  # HwSlowdown
    | 0x0000000000000020  # SwThermalSlowdown
    | 0x0000000000000040  # HwThermalSlowdown
    | 0x0000000000000080  # HwPowerBrakeSlowdown
)


def _parse_float(raw: str) -> Optional[float]:
    s = (raw or "").strip()
    if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]", "NONE"):
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _parse_int(raw: str) -> Optional[int]:
    v = _parse_float(raw)
    return int(round(v)) if v is not None else None


def parse_throttle_mask(raw: str) -> Optional[int]:
    s = (raw or "").strip()
    if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]", "NONE"):
        return None
    try:
        return int(s, 16) if s.lower().startswith("0x") else int(s)
    except ValueError:
        return None


def is_significantly_throttled(mask: Optional[int]) -> bool:
    if mask is None:
        return False
    return bool(mask & SIGNIFICANT_THROTTLE_MASK)


def parse_nvidia_smi_line(
    line: str,
    *,
    ts_utc: Optional[float] = None,
    mono_s: Optional[float] = None,
    phase: str = "",
) -> Optional[Dict[str, Any]]:
    """Parse one CSV line returned by ``nvidia-smi --format=csv,noheader,nounits``."""
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) < 7:
        return None
    mask = parse_throttle_mask(parts[5])
    return {
        "ts_utc": time.time() if ts_utc is None else float(ts_utc),
        "mono_s": time.perf_counter() if mono_s is None else float(mono_s),
        "phase": phase,
        "sm_clock_mhz": _parse_int(parts[0]),
        "mem_clock_mhz": _parse_int(parts[1]),
        "temp_c": _parse_int(parts[2]),
        "power_w": _parse_float(parts[3]),
        "pstate": parts[4] if parts[4] else None,
        "throttle_raw": parts[5],
        "throttle_mask": mask,
        "throttled": is_significantly_throttled(mask),
        "mem_used_mb": _parse_int(parts[6]),
    }


def summarize_telemetry(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute clock stability, temperature, power, and throttling summary."""
    if not records:
        return {
            "samples": 0,
            "sm_clock_mhz": None,
            "mem_clock_mhz": None,
            "temp_c": None,
            "power_w": None,
            "throttled_samples": 0,
            "throttled_fraction": 0.0,
            "sm_clock_drop_pct": None,
            "drift_flag": False,
        }

    def _stats(key: str) -> Optional[Dict[str, float]]:
        vals = [float(r[key]) for r in records if r.get(key) is not None]
        if not vals:
            return None
        return {
            "min": round(min(vals), 2),
            "median": round(statistics.median(vals), 2),
            "mean": round(statistics.fmean(vals), 2),
            "max": round(max(vals), 2),
        }

    sm = _stats("sm_clock_mhz")
    mem = _stats("mem_clock_mhz")
    temp = _stats("temp_c")
    pwr = _stats("power_w")
    throttled = sum(1 for r in records if r.get("throttled"))
    drop_pct: Optional[float] = None
    if sm and sm["max"] > 0:
        drop_pct = round(100.0 * (sm["max"] - sm["min"]) / sm["max"], 2)
    drift_flag = bool((drop_pct is not None and drop_pct >= 15.0) or (throttled / len(records) >= 0.05))
    return {
        "samples": len(records),
        "sm_clock_mhz": sm,
        "mem_clock_mhz": mem,
        "temp_c": temp,
        "power_w": pwr,
        "throttled_samples": throttled,
        "throttled_fraction": round(throttled / len(records), 4),
        "sm_clock_drop_pct": drop_pct,
        "drift_flag": drift_flag,
    }


def slice_telemetry_window(
    records: Sequence[Dict[str, Any]],
    start_mono: float,
    end_mono: float,
) -> Dict[str, Any]:
    """Summarize telemetry samples overlapping ``[start_mono, end_mono]``."""
    sub = [r for r in records if start_mono <= float(r.get("mono_s", -1.0)) <= end_mono]
    if not sub and records:
        # Pick nearest single sample so very short requests still get a clock reading.
        mid = 0.5 * (start_mono + end_mono)
        nearest = min(records, key=lambda r: abs(float(r.get("mono_s", 0.0)) - mid))
        sub = [nearest]
    return summarize_telemetry(sub)


class GpuTelemetrySampler:
    """Background 1 Hz ``nvidia-smi`` sampler with atomic JSONL persistence."""

    def __init__(
        self,
        output_path: Optional[Path] = None,
        *,
        interval_s: float = 1.0,
        gpu_index: int = 0,
    ) -> None:
        self.output_path = Path(output_path) if output_path else None
        self.interval_s = max(0.2, float(interval_s))
        self.gpu_index = int(gpu_index)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._records: List[Dict[str, Any]] = []
        self._phase = "init"
        self._query_fields = NVIDIA_SMI_FIELDS
        self._file = None

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = str(phase)

    def _poll_once(self) -> Optional[Dict[str, Any]]:
        for fields in (self._query_fields, NVIDIA_SMI_FALLBACK_FIELDS):
            cmd = [
                "nvidia-smi",
                f"--id={self.gpu_index}",
                f"--query-gpu={','.join(fields)}",
                "--format=csv,noheader,nounits",
            ]
            try:
                out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=3.0)
            except Exception:
                continue
            line = out.strip().splitlines()[0] if out.strip() else ""
            with self._lock:
                phase = self._phase
            rec = parse_nvidia_smi_line(line, phase=phase)
            if rec is not None:
                self._query_fields = fields
                return rec
        return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.perf_counter()
            rec = self._poll_once()
            if rec is not None:
                with self._lock:
                    self._records.append(rec)
                    if self._file is not None:
                        self._file.write(json.dumps(rec, separators=(",", ":")) + "\n")
                        self._file.flush()
            dt = time.perf_counter() - t0
            self._stop.wait(max(0.05, self.interval_s - dt))

    def start(self) -> "GpuTelemetrySampler":
        if self.output_path is not None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.output_path.open("a", encoding="utf-8")
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="gpu-telemetry", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        with self._lock:
            if self._file is not None:
                self._file.flush()
                os.fsync(self._file.fileno())
                self._file.close()
                self._file = None
            snap = list(self._records)
        return summarize_telemetry(snap)

    def records_snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._records)

    def window_summary(self, start_mono: float, end_mono: float) -> Dict[str, Any]:
        return slice_telemetry_window(self.records_snapshot(), start_mono, end_mono)

    def __enter__(self) -> "GpuTelemetrySampler":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
