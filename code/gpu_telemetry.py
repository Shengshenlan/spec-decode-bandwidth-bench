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
SW_POWER_CAP_BIT = 0x0000000000000004
THERMAL_HW_THROTTLE_MASK = (
    0x0000000000000008  # HwSlowdown
    | 0x0000000000000020  # SwThermalSlowdown
    | 0x0000000000000040  # HwThermalSlowdown
    | 0x0000000000000080  # HwPowerBrakeSlowdown
)
SIGNIFICANT_THROTTLE_MASK = SW_POWER_CAP_BIT | THERMAL_HW_THROTTLE_MASK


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


def is_thermal_or_hw_throttled(mask: Optional[int]) -> bool:
    if mask is None:
        return False
    return bool(mask & THERMAL_HW_THROTTLE_MASK)


def is_power_capped(mask: Optional[int]) -> bool:
    if mask is None:
        return False
    return bool(mask & SW_POWER_CAP_BIT)


def _is_active_sample(rec: Dict[str, Any]) -> bool:
    """True when GPU is executing inference (excludes init/load and P8 idle floor)."""
    phase = str(rec.get("phase") or "").lower()
    if phase.startswith("init") or phase.startswith("load"):
        return False
    sm = rec.get("sm_clock_mhz")
    if sm is not None and float(sm) <= 350.0:
        return False
    return True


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
            "active_samples": 0,
            "sm_clock_mhz": None,
            "active_sm_clock_mhz": None,
            "mem_clock_mhz": None,
            "temp_c": None,
            "power_w": None,
            "throttled_samples": 0,
            "throttled_fraction": 0.0,
            "thermal_hw_throttled_fraction": 0.0,
            "power_cap_fraction": 0.0,
            "sm_clock_drop_pct": None,
            "active_drop_below_median_pct": None,
            "drift_flag": False,
        }

    def _stats(rows: Sequence[Dict[str, Any]], key: str) -> Optional[Dict[str, float]]:
        vals = sorted(float(r[key]) for r in rows if r.get(key) is not None)
        if not vals:
            return None
        p10 = vals[max(0, int(math.floor(0.10 * (len(vals) - 1))))]
        return {
            "min": round(vals[0], 2),
            "p10": round(p10, 2),
            "median": round(statistics.median(vals), 2),
            "mean": round(statistics.fmean(vals), 2),
            "max": round(vals[-1], 2),
        }

    sm = _stats(records, "sm_clock_mhz")
    mem = _stats(records, "mem_clock_mhz")
    temp = _stats(records, "temp_c")
    pwr = _stats(records, "power_w")

    active_recs = [r for r in records if _is_active_sample(r)]
    if not active_recs:
        active_recs = list(records)
    active_sm = _stats(active_recs, "sm_clock_mhz")

    throttled = sum(1 for r in records if r.get("throttled"))
    thermal_hw = sum(1 for r in active_recs if is_thermal_or_hw_throttled(r.get("throttle_mask")))
    power_cap = sum(1 for r in active_recs if is_power_capped(r.get("throttle_mask")))

    drop_pct: Optional[float] = None
    if sm and sm["max"] > 0:
        drop_pct = round(100.0 * (sm["max"] - sm["min"]) / sm["max"], 2)

    active_drop_below_median_pct: Optional[float] = None
    if active_sm and active_sm["median"] > 0:
        # Protocol v2 rule: active SM clock drop > 10% below active median.
        active_drop_below_median_pct = round(
            100.0 * (active_sm["median"] - active_sm["p10"]) / active_sm["median"], 2
        )

    thermal_hw_frac = round(thermal_hw / max(1, len(active_recs)), 4)
    power_cap_frac = round(power_cap / max(1, len(active_recs)), 4)
    drift_flag = bool(
        (active_drop_below_median_pct is not None and active_drop_below_median_pct > 10.0)
        or (thermal_hw_frac >= 0.05)
    )
    return {
        "samples": len(records),
        "active_samples": len(active_recs),
        "sm_clock_mhz": sm,
        "active_sm_clock_mhz": active_sm,
        "mem_clock_mhz": mem,
        "temp_c": temp,
        "power_w": pwr,
        "throttled_samples": throttled,
        "throttled_fraction": round(throttled / len(records), 4),
        "thermal_hw_throttled_fraction": thermal_hw_frac,
        "power_cap_fraction": power_cap_frac,
        "sm_clock_drop_pct": drop_pct,
        "active_drop_below_median_pct": active_drop_below_median_pct,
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
