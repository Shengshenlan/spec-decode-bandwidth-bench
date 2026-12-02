"""Publication-grade vector figures for the speculative-decoding paper (0 CCU).

Reads the committed artefacts under ``results/v2_paper/`` and writes the five
figures of ``docs/research-plan.md`` section 6 as self-contained SVG:

======  ==================================  ======================================
Figure  File                                Claim it carries
======  ==================================  ======================================
Fig 1   ``fig1_pitfalls_and_engine_axis``   old ``accepted/drafted`` ratio formula loses
                                            -16.7 % (GSM8K) / -26.1 % (NQ-Open) yield and
                                            inflates NQ goodput by +11.6 %; the same 16 L4
                                            prompts move HF 0.81x -> vLLM eager 1.02x ->
                                            vLLM CUDA-graph 1.58x (NQ: 0.50/0.41/0.64)
Fig 2   ``fig2_hardware_skinny_gemm``       streaming bandwidth calibration (T4/L4/A100)
                                            and the measured ``F_eff(M)`` curves for
                                            Qwen2.5-1.5B/3B/7B including the ``lm_head``
                                            weight share that a naive roofline forgets
Fig 3   ``fig3_batch_knee_and_gamma_shift`` measured CUDA-graph batch knee
                                            (``B_crit`` ~34.8 identical vs ~22.8
                                            heterogeneous prompts) and the rightward
                                            shift of ``gamma*`` with the parameter ratio
                                            (M1 1:3, gamma*=3, 1.58x vs M2 1:6,
                                            gamma*=5, 2.21x; NQ crosses 1.0x)
Fig 4   ``fig4_parity_plot``                held-out predicted-vs-measured parity, only
                                            once ``stage1_l4_calibration.json`` exists
Fig 5   ``fig5_serving_pareto``             Stage-4 serving Pareto front, only once a
                                            ``serving_replay`` result exists
======  ==================================  ======================================

The renderer is pure standard library (``xml``-safe string building, no
matplotlib) so the whole paper can be replotted on a laptop with no GPU, no
Colab and no CCU.  If ``cairosvg``/``rsvg-convert``/``inkscape`` happens to be
installed, PDF and PNG copies are exported next to the SVG and recorded in the
manifest; otherwise the export is skipped and reported as
``skipped_no_renderer``.

Usage::

    python3 code/plot_paper_figs.py                       # -> results/v2_paper/figs
    python3 code/plot_paper_figs.py --out-dir /tmp/figs   # custom target
    python3 code/plot_paper_figs.py --json                # manifest on stdout

Every run writes ``figures_manifest.json`` next to the figures.  Each figure
entry carries ``status``:

``rendered``
    the figure was written and its inputs were found.
``skipped_missing_input``
    the optional Stage-2/Stage-4 input file does not exist yet (Fig 4/Fig 5);
    this is expected until those stages land and is *not* an error.
``skipped_no_usable_rows``
    an optional input exists but contains no numeric rows the reader recognises.

Optional input schemas (aliases accepted, see ``_PICK_*`` below)
---------------------------------------------------------------
Fig 4 (parity) accepts either a list of rows or a dict with a
``predictions``/``rows``/``points``/``records`` list::

    {"predictions": [
        {"id": "gsm8k-132", "predictor": "analytic",
         "predicted_speedup": 1.62, "measured_speedup": 1.58},
        ...]}

Fig 5 (serving) accepts a list or a dict with ``policies``/``results``/``arms``
entries::

    {"policies": [
        {"policy": "Delayed Speculation Gate (Ours)",
         "goodput_tok_s": 812.4, "e2e_p95_ms": 1910.0, "ttft_p95_ms": 120.0},
        ...]}

Both are read defensively: a file that exists but yields no numeric pair is
reported as ``skipped_no_usable_rows`` instead of crashing the run.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = Path("results") / "v2_paper"
DEFAULT_OUT_DIR = PAPER_DIR / "figs"
MANIFEST_NAME = "figures_manifest.json"
SCHEMA = "paper-figures/v1"

FIGURE_FILES = {
    "fig1": "fig1_pitfalls_and_engine_axis.svg",
    "fig2": "fig2_hardware_skinny_gemm.svg",
    "fig3": "fig3_batch_knee_and_gamma_shift.svg",
    "fig4": "fig4_parity_plot.svg",
    "fig5": "fig5_serving_pareto.svg",
}

FIGURE_TITLES = {
    "fig1": "Fig. 1 - Evaluation pitfalls and the engine-overhead axis",
    "fig2": "Fig. 2 - Hardware bandwidth axis and narrow-matrix efficiency",
    "fig3": "Fig. 3 - Batch knee and the gamma* shift",
    "fig4": "Fig. 4 - Held-out parity and cross-device transfer",
    "fig5": "Fig. 5 - Online serving Pareto front",
}

# Paper palette: white canvas, dark ink, saturated but print-safe series colours.
INK = "#0b1220"
INK_SOFT = "#39424f"
MUTED = "#5b6673"
GRID = "#e3e7ee"
AXIS = "#2b3441"
PANEL = "#ffffff"
C_BLUE = "#1d4ed8"
C_RED = "#b91c1c"
C_GREEN = "#0f766e"
C_AMBER = "#b45309"
C_PURPLE = "#6d28d9"
C_SLATE = "#475569"
C_TEAL = "#0e7490"
C_PINK = "#be185d"
SERIES = [C_BLUE, C_RED, C_GREEN, C_AMBER, C_PURPLE, C_TEAL, C_PINK, C_SLATE]

FONT = "'Helvetica Neue', Helvetica, Arial, 'DejaVu Sans', sans-serif"
DPI_NOTE = "vector SVG"

TASK_LABELS = {
    "gsm8k": "GSM8K",
    "nq_open": "NQ-Open",
    "spec_bench": "Spec-Bench",
}

ENGINE_LABELS = {
    "hf_sdpa": "HF\nSDPA",
    "vllm_eager": "vLLM\nEager",
    "vllm_cudagraph": "vLLM\nCUDA-Graph",
}

DEVICE_COLORS = {"t4": C_AMBER, "l4": C_BLUE, "a100": C_GREEN}

MODEL_STYLE = [
    # (substring, short label, dash pattern)
    ("0.5b", "0.5B", None),
    ("1.5b", "1.5B", None),
    ("3b", "3B", "6 3"),
    ("7b", "7B", "1.5 2.5"),
    ("14b", "14B", "8 3 1.5 3"),
]


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------


def _num(value: Any) -> Optional[float]:
    """Coerce ``value`` to a finite float, else ``None``."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        out = float(value)
        return out if math.isfinite(out) else None
    if isinstance(value, str):
        try:
            out = float(value)
        except ValueError:
            return None
        return out if math.isfinite(out) else None
    return None


def _mean(values: Iterable[float]) -> float:
    items = [v for v in values if v is not None]
    if not items:
        raise ValueError("mean of empty sequence")
    return sum(items) / len(items)


def _trim(text: str) -> str:
    """Drop trailing zeros of a decimal number without touching integers."""
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


def _fmt(value: Optional[float], digits: int = 2, unit: str = "") -> str:
    if value is None:
        return "n/a"
    return _trim(f"{value:.{digits}f}") + unit


def _tick_text(value: float, digits: int = 2) -> str:
    """Axis tick label: integers stay integers, fractions keep their digits."""
    if abs(value) >= 1000 or float(value).is_integer():
        return f"{value:.0f}"
    return _trim(f"{value:.{digits}f}")


def _pct(value: Optional[float], digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:+.{digits}f}%"


def _nice_ticks(low: float, high: float, target: int = 5) -> List[float]:
    """Human-friendly linear ticks strictly inside ``[low, high]``."""
    if high <= low:
        return [low]
    span = high - low
    raw = span / max(target, 2)
    magnitude = 10 ** math.floor(math.log10(raw))
    step = magnitude
    for multiplier in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = multiplier * magnitude
        if raw <= step:
            break
    start = math.ceil(low / step - 1e-9) * step
    ticks: List[float] = []
    value = start
    while value <= high + step * 1e-9:
        ticks.append(round(value, 10))
        value += step
    return ticks


def _decade_ticks(low: float, high: float, target: int = 5) -> List[float]:
    """Log ticks for a positive range, one per decade plus 2/5 markers."""
    if low <= 0 or high <= low:
        return [max(low, 1e-9)]
    exponent = math.floor(math.log10(low))
    ticks: List[float] = []
    while True:
        base = 10.0 ** exponent
        if base > high * (1 + 1e-9):
            break
        for multiplier in (1.0, 2.0, 5.0):
            value = multiplier * base
            if low * (1 - 1e-9) <= value <= high * (1 + 1e-9):
                ticks.append(value)
        exponent += 1
    if len(ticks) < target:
        return ticks or [low]
    return ticks


def crossing_batch(points: Sequence[Tuple[float, float]], target: float = 1.0) -> Optional[float]:
    """Batch size where a measured speedup curve crosses ``target``.

    ``points`` are ``(batch, speedup)`` sorted by batch.  Ratios are interpolated
    geometrically in log-batch / log-ratio space (both axis quantities are
    multiplicative, and the sampled grid is a power-of-two sweep, so a linear
    interpolation over batch would bias the knee towards the larger batch).
    Returns ``None`` when the curve never brackets ``target``.
    """
    ordered = sorted(points)
    if len(ordered) < 2 or target <= 0:
        return None
    for (b0, r0), (b1, r1) in zip(ordered, ordered[1:]):
        if b0 <= 0 or b1 <= 0 or r0 <= 0 or r1 <= 0:
            continue
        if r0 == r1:
            continue
        if (r0 - target) * (r1 - target) <= 0:
            fraction = math.log(r0 / target) / math.log(r0 / r1)
            if fraction <= 1e-9:
                return float(b0)
            if fraction >= 1.0 - 1e-9:
                return float(b1)
            return math.exp(math.log(b0) + fraction * (math.log(b1) - math.log(b0)))
    return None


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


@dataclass
class Box:
    x: float
    y: float
    w: float
    h: float

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h

    def intersection_area(self, other: "Box") -> float:
        left = max(self.x, other.x)
        right = min(self.right, other.right)
        top = max(self.y, other.y)
        bottom = min(self.bottom, other.bottom)
        if right <= left or bottom <= top:
            return 0.0
        return (right - left) * (bottom - top)

    def clamp(self, bounds: "Box") -> "Box":
        x = min(max(self.x, bounds.x), bounds.right - self.w)
        y = min(max(self.y, bounds.y), bounds.bottom - self.h)
        return Box(x, y, self.w, self.h)

    def expanded(self, dx: float, dy: float) -> "Box":
        return Box(self.x - dx, self.y - dy, self.w + 2 * dx, self.h + 2 * dy)


def text_width(text: str, size: float) -> float:
    """Conservative glyph-width estimate for the bundled sans family."""
    widest = 0.0
    factor = {" ": 0.30, ".": 0.30, ",": 0.30, ":": 0.32, "(": 0.36, ")": 0.36,
              "-": 0.36, "|": 0.28, "/": 0.36, "%": 0.86, "x": 0.58, "0": 0.60,
              "1": 0.60, "2": 0.60, "3": 0.60, "4": 0.60, "5": 0.60, "6": 0.60,
              "7": 0.60, "8": 0.60, "9": 0.60}
    for char in text:
        widest += factor.get(char, 0.62)
    return widest * size


class TextPlacer:
    """Keeps annotation boxes from colliding (the "no overlapping text" rule).

    Every drawn annotation reserves its box here; the placer nudges a candidate
    label up or down until it is free and inside the panel, so figures stay
    readable without hand-tuning offsets.  ``collisions`` counts labels that
    could not be placed cleanly and is surfaced in the manifest for tests.
    """

    def __init__(self, clip: Box, default_size: float = 11.0) -> None:
        self.clip = clip
        self.default_size = default_size
        self.boxes: List[Box] = []
        self.collisions = 0

    def reserve(self, box: Box) -> Box:
        self.boxes.append(box)
        return box

    def _box(self, x: float, y: float, text: str, size: float, anchor: str) -> Box:
        width = text_width(text, size)
        if anchor == "middle":
            left = x - width / 2.0
        elif anchor == "end":
            left = x - width
        else:
            left = x
        height = size * 1.25
        return Box(left, y - height / 2.0, width, height)

    def place(self, x: float, y: float, text: str, size: Optional[float] = None,
              anchor: str = "middle", prefer: str = "auto",
              gap: float = 5.0) -> Tuple[float, float]:
        size = self.default_size if size is None else size
        base = self._box(x, y, text, size, anchor)
        step = base.h + 2.0
        if prefer == "above":
            sequence = [-i for i in range(0, 6)] + [i for i in range(1, 4)]
        elif prefer == "below":
            sequence = [i for i in range(0, 6)] + [-i for i in range(1, 4)]
        else:
            sequence = [0, -1, 1, -2, 2, -3, 3, -4, 4]
        best: Optional[Tuple[float, Box]] = None
        for offset in sequence:
            candidate = Box(base.x, base.y + offset * step, base.w, base.h).clamp(self.clip)
            penalty = sum(c.intersection_area(candidate.expanded(1.0, 1.0))
                          for c in self.boxes)
            if penalty <= 0.0:
                self.boxes.append(candidate)
                return (candidate.x + candidate.w / 2.0 if anchor == "middle"
                        else (candidate.right if anchor == "end" else candidate.x),
                        candidate.y + candidate.h / 2.0)
            if best is None or penalty < best[0]:
                best = (penalty, candidate)
        self.collisions += 1
        chosen = best[1] if best else base
        self.boxes.append(chosen)
        return (chosen.x + chosen.w / 2.0 if anchor == "middle"
                else (chosen.right if anchor == "end" else chosen.x),
                chosen.y + chosen.h / 2.0)

# ---------------------------------------------------------------------------
# SVG builder
# ---------------------------------------------------------------------------


def _attr(value: Any) -> str:
    return escape(str(value), {'"': "&quot;"})


class Svg:
    """Minimal SVG writer: explicit elements, no external dependency."""

    def __init__(self, width: float, height: float, title: str = "") -> None:
        self.width = width
        self.height = height
        self.title = title
        self.parts: List[str] = []
        self.rect(0, 0, width, height, fill=PANEL)

    # -- primitives ------------------------------------------------------
    def add(self, fragment: str) -> None:
        self.parts.append(fragment)

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str = AXIS,
             width: float = 1.0, dash: Optional[str] = None,
             opacity: Optional[float] = None, cap: str = "butt") -> None:
        extra = ""
        if dash:
            extra += f' stroke-dasharray="{_attr(dash)}"'
        if opacity is not None:
            extra += f' stroke-opacity="{opacity:.3f}"'
        if cap != "butt":
            extra += f' stroke-linecap="{_attr(cap)}"'
        self.add(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                 f'stroke="{_attr(stroke)}" stroke-width="{width:.2f}"{extra}/>')

    def rect(self, x: float, y: float, w: float, h: float, fill: str = "none",
             stroke: Optional[str] = None, width: float = 1.0,
             dash: Optional[str] = None, rx: float = 0.0,
             opacity: Optional[float] = None) -> None:
        extra = ""
        if stroke:
            extra += f' stroke="{_attr(stroke)}" stroke-width="{width:.2f}"'
        if dash:
            extra += f' stroke-dasharray="{_attr(dash)}"'
        if rx:
            extra += f' rx="{rx:.2f}" ry="{rx:.2f}"'
        if opacity is not None:
            extra += f' fill-opacity="{opacity:.3f}"'
        self.add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
                 f'fill="{_attr(fill)}"{extra}/>')

    def circle(self, cx: float, cy: float, r: float, fill: str = INK,
               stroke: Optional[str] = None, width: float = 1.0) -> None:
        extra = ""
        if stroke:
            extra += f' stroke="{_attr(stroke)}" stroke-width="{width:.2f}"'
        self.add(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" '
                 f'fill="{_attr(fill)}"{extra}/>')

    def square(self, cx: float, cy: float, size: float, fill: str = INK,
               stroke: Optional[str] = None) -> None:
        self.rect(cx - size / 2.0, cy - size / 2.0, size, size, fill=fill,
                  stroke=stroke or fill)

    def diamond(self, cx: float, cy: float, size: float, fill: str = INK) -> None:
        half = size / 2.0
        self.add(f'<polygon points="{cx:.2f},{cy - half:.2f} {cx + half:.2f},{cy:.2f} '
                 f'{cx:.2f},{cy + half:.2f} {cx - half:.2f},{cy:.2f}" '
                 f'fill="{_attr(fill)}"/>')

    def triangle(self, cx: float, cy: float, size: float, fill: str = INK,
                 up: bool = True) -> None:
        half = size / 2.0
        if up:
            pts = f"{cx:.2f},{cy - half:.2f} {cx + half:.2f},{cy + half:.2f} {cx - half:.2f},{cy + half:.2f}"
        else:
            pts = f"{cx:.2f},{cy + half:.2f} {cx + half:.2f},{cy - half:.2f} {cx - half:.2f},{cy - half:.2f}"
        self.add(f'<polygon points="{pts}" fill="{_attr(fill)}"/>')

    def star(self, cx: float, cy: float, r: float, fill: str = C_RED) -> None:
        points = []
        for index in range(10):
            radius = r if index % 2 == 0 else r * 0.45
            angle = math.pi / 2.0 + index * math.pi / 5.0
            points.append(f"{cx + radius * math.cos(angle):.2f},{cy - radius * math.sin(angle):.2f}")
        self.add(f'<polygon points="{" ".join(points)}" fill="{_attr(fill)}" '
                 f'stroke="{PANEL}" stroke-width="0.6"/>')

    def polyline(self, points: Sequence[Tuple[float, float]], stroke: str,
                 width: float = 2.0, dash: Optional[str] = None,
                 opacity: Optional[float] = None) -> None:
        if len(points) < 2:
            return
        path = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        extra = ""
        if dash:
            extra += f' stroke-dasharray="{_attr(dash)}"'
        if opacity is not None:
            extra += f' stroke-opacity="{opacity:.3f}"'
        self.add(f'<polyline points="{path}" fill="none" stroke="{_attr(stroke)}" '
                 f'stroke-width="{width:.2f}" stroke-linejoin="round" '
                 f'stroke-linecap="round"{extra}/>')

    def marker(self, shape: str, cx: float, cy: float, size: float, fill: str) -> None:
        if shape == "circle":
            self.circle(cx, cy, size / 2.0, fill=fill)
        elif shape == "square":
            self.square(cx, cy, size, fill=fill)
        elif shape == "diamond":
            self.diamond(cx, cy, size, fill=fill)
        elif shape == "triangle":
            self.triangle(cx, cy, size, fill=fill)
        elif shape == "triangle_down":
            self.triangle(cx, cy, size, fill=fill, up=False)
        elif shape == "star":
            self.star(cx, cy, size * 0.72, fill=fill)
        elif shape == "none":
            return
        else:  # pragma: no cover - defensive
            self.circle(cx, cy, size / 2.0, fill=fill)

    def text(self, x: float, y: float, content: str, size: float = 11.0,
             anchor: str = "start", weight: str = "normal", fill: str = INK,
             rotate: Optional[float] = None, opacity: Optional[float] = None,
             baseline: str = "middle") -> None:
        transform = ""
        if rotate:
            transform = f' transform="rotate({rotate:.2f} {x:.2f} {y:.2f})"'
        extra = ""
        if opacity is not None:
            extra += f' fill-opacity="{opacity:.3f}"'
        self.add(f'<text x="{x:.2f}" y="{y:.2f}" font-family="{_attr(FONT)}" '
                 f'font-size="{size:.2f}" font-weight="{_attr(weight)}" '
                 f'fill="{_attr(fill)}" text-anchor="{_attr(anchor)}" '
                 f'dominant-baseline="{_attr(baseline)}"{transform}{extra}>'
                 f'{escape(content)}</text>')

    # -- document --------------------------------------------------------
    def to_svg(self) -> str:
        head = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" version="1.1" '
            f'width="{self.width:.0f}" height="{self.height:.0f}" '
            f'viewBox="0 0 {self.width:.0f} {self.height:.0f}">\n'
        )
        body = [f'  <title>{escape(self.title)}</title>',
                "  <g>"]
        body.extend("    " + part for part in self.parts)
        body.append("  </g>")
        return head + "\n".join(body) + "\n</svg>\n"


class Axes:
    """Cartesian plotting area with frame, grid, ticks and anchored labels."""

    def __init__(self, svg: Svg, placer: TextPlacer, box: Box,
                 xlim: Tuple[float, float], ylim: Tuple[float, float],
                 xscale: str = "linear", yscale: str = "linear",
                 xticks: Optional[Sequence[float]] = None,
                 yticks: Optional[Sequence[float]] = None,
                 xtick_labels: Optional[Sequence[str]] = None,
                 ytick_labels: Optional[Sequence[str]] = None,
                 xlabel: str = "", ylabel: str = "", title: str = "",
                 grid: bool = True, tick_size: float = 10.5,
                 xlabel_size: float = 12.0, ylabel_size: float = 12.0,
                 title_size: float = 12.5, y_tick_digits: int = 2) -> None:
        self.svg = svg
        self.placer = placer
        self.box = box
        self.xlim = (float(xlim[0]), float(xlim[1]))
        self.ylim = (float(ylim[0]), float(ylim[1]))
        self.xscale = xscale
        self.yscale = yscale
        self.xticks = list(xticks) if xticks is not None else (
            _decade_ticks(*self.xlim) if xscale == "log" else _nice_ticks(*self.xlim))
        self.yticks = list(yticks) if yticks is not None else (
            _decade_ticks(*self.ylim) if yscale == "log" else _nice_ticks(*self.ylim))
        self.xtick_labels = list(xtick_labels) if xtick_labels else None
        self.ytick_labels = list(ytick_labels) if ytick_labels else None
        self.tick_size = tick_size
        self.content_bottom = box.bottom
        self._draw(grid, xlabel, ylabel, title, xlabel_size, ylabel_size,
                   title_size, y_tick_digits)

    # -- coordinates -----------------------------------------------------
    def px(self, value: float) -> float:
        low, high = self.xlim
        if self.xscale == "log":
            frac = (math.log(value) - math.log(low)) / (math.log(high) - math.log(low))
        else:
            frac = (value - low) / (high - low)
        return self.box.x + frac * self.box.w

    def py(self, value: float) -> float:
        low, high = self.ylim
        if self.yscale == "log":
            frac = (math.log(value) - math.log(low)) / (math.log(high) - math.log(low))
        else:
            frac = (value - low) / (high - low)
        return self.box.bottom - frac * self.box.h

    # -- chrome ----------------------------------------------------------
    def _draw(self, grid: bool, xlabel: str, ylabel: str, title: str,
              xlabel_size: float, ylabel_size: float, title_size: float,
              y_tick_digits: int) -> None:
        svg, box = self.svg, self.box
        if grid:
            for tick in self.yticks:
                y = self.py(tick)
                svg.line(box.x, y, box.right, y, stroke=GRID, width=0.8)
        if title:
            svg.text(box.x, box.y - 16.0, title, size=title_size, weight="bold",
                     fill=INK, anchor="start")
        for index, tick in enumerate(self.yticks):
            y = self.py(tick)
            svg.line(box.x - 4.0, y, box.x, y, stroke=AXIS, width=1.0)
            if self.ytick_labels:
                label = self.ytick_labels[index] if index < len(self.ytick_labels) else ""
            else:
                label = _tick_text(tick, y_tick_digits)
            svg.text(box.x - 7.0, y, label, size=self.tick_size, anchor="end",
                     fill=INK_SOFT)
            self.placer.reserve(Box(box.x - 7.0 - text_width(label, self.tick_size),
                                    y - self.tick_size * 0.7,
                                    text_width(label, self.tick_size),
                                    self.tick_size * 1.4))
        for index, tick in enumerate(self.xticks):
            x = self.px(tick)
            svg.line(x, box.bottom, x, box.bottom + 4.0, stroke=AXIS, width=1.0)
            if self.xtick_labels:
                label = self.xtick_labels[index] if index < len(self.xtick_labels) else ""
                size = self.tick_size
                baseline = "hanging"
                if "\n" in label:
                    for row, chunk in enumerate(label.split("\n")):
                        svg.text(x, box.bottom + 8.0 + row * (size + 2.0), chunk,
                                 size=size, anchor="middle", fill=INK_SOFT,
                                 baseline="hanging")
                else:
                    svg.text(x, box.bottom + 8.0, label, size=size, anchor="middle",
                             fill=INK_SOFT, baseline=baseline)
                width = max(text_width(part, size) for part in label.split("\n"))
                height = size * 1.4 * (1 + label.count("\n")) + 8.0
                self.placer.reserve(Box(x - width / 2.0, box.bottom + 4.0, width, height))
            else:
                label = f"{tick:g}"
                svg.text(x, box.bottom + 8.0, label, size=self.tick_size,
                         anchor="middle", fill=INK_SOFT, baseline="hanging")
        svg.rect(box.x, box.y, box.w, box.h, fill="none", stroke=AXIS, width=1.1)
        rows = 1
        if self.xtick_labels:
            rows = max(label.count("\n") + 1 for label in self.xtick_labels)
        tick_block = box.bottom + 8.0 + rows * (self.tick_size + 2.0)
        if xlabel:
            svg.text(box.x + box.w / 2.0, tick_block + 13.0, xlabel,
                     size=xlabel_size, anchor="middle", fill=INK)
            self.content_bottom = tick_block + 24.0
        else:
            self.content_bottom = tick_block
        if ylabel:
            svg.text(box.x - 52.0, box.y + box.h / 2.0, ylabel, size=ylabel_size,
                     anchor="middle", fill=INK, rotate=-90.0)

    # -- drawing ---------------------------------------------------------
    def plot(self, values: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
        return [(self.px(x), self.py(y)) for x, y in values]

    def line(self, values: Sequence[Tuple[float, float]], color: str, width: float = 2.0,
             dash: Optional[str] = None, markers: Optional[str] = None,
             marker_size: float = 6.0, marker_every: int = 1,
             opacity: Optional[float] = None) -> None:
        points = self.plot(values)
        self.svg.polyline(points, color, width=width, dash=dash, opacity=opacity)
        if markers:
            for index, (cx, cy) in enumerate(points):
                if index % max(marker_every, 1):
                    continue
                self.svg.marker(markers, cx, cy, marker_size, PANEL)
                self.svg.marker(markers, cx, cy, marker_size - 2.2, color)

    def horizontal(self, value: float, color: str = MUTED, width: float = 1.2,
                   dash: str = "5 4", label: Optional[str] = None,
                   label_x: Optional[float] = None,
                   label_anchor: str = "start") -> None:
        y = self.py(value)
        self.svg.line(self.box.x, y, self.box.right, y, stroke=color, width=width, dash=dash)
        if label:
            x = self.box.x + 6.0 if label_x is None else label_x
            self.svg.text(x, y - 7.0, label, size=10.0, fill=color,
                          anchor=label_anchor)

    def vertical(self, value: float, color: str = MUTED, width: float = 1.2,
                 dash: str = "5 4") -> float:
        x = self.px(value)
        self.svg.line(x, self.box.y, x, self.box.bottom, stroke=color, width=width, dash=dash)
        return x

    def bar(self, center: float, value: float, width: float, color: str,
            opacity: float = 0.92, baseline: Optional[float] = None) -> Tuple[float, float]:
        base_value = self.ylim[0] if baseline is None else baseline
        base_y = self.py(base_value)
        top_y = self.py(value)
        x = self.px(center) - width / 2.0
        height = abs(base_y - top_y)
        y = min(base_y, top_y)
        self.svg.rect(x, y, width, height, fill=color, opacity=opacity)
        return (self.px(center), top_y)

    def annotate(self, x: float, y: float, content: str, size: float = 10.5,
                 anchor: str = "middle", prefer: str = "auto", weight: str = "normal",
                 fill: str = INK) -> None:
        tx, ty = self.placer.place(x, y, content, size=size, anchor=anchor, prefer=prefer)
        self.svg.text(tx, ty, content, size=size, anchor=anchor, weight=weight, fill=fill)

    def data_label(self, x: float, y: float, content: str, size: float = 10.0,
                   prefer: str = "above", fill: str = INK, weight: str = "normal",
                   dy: Optional[float] = None) -> None:
        if dy is None:
            dy = -15.0 if prefer == "above" else 15.0
        self.annotate(self.px(x), self.py(y) + dy, content, size=size, prefer=prefer,
                      fill=fill, weight=weight)


def draw_legend_row(svg: Svg, placer: TextPlacer, x: float, y: float,
                    items: Sequence[Dict[str, Any]], size: float = 10.5,
                    sample: float = 22.0, gap: float = 22.0) -> Box:
    """Single-line legend used below an axes frame."""
    height = size + 8.0
    cursor = x
    for item in items:
        color = item.get("color", INK)
        svg.rect(cursor, y - height / 2.0 + 2.0, 14.0, height - 5.0, fill=color, rx=2.0)
        label = item["label"]
        svg.text(cursor + 20.0, y, label, size=size, anchor="start", fill=INK_SOFT)
        cursor += 20.0 + text_width(label, size) + gap
    box = Box(x, y - height / 2.0, cursor - x, height)
    placer.reserve(box.expanded(1.5, 1.5))
    return box


def legend_size(items: Sequence[Dict[str, Any]], size: float = 10.5,
                sample: float = 26.0) -> Tuple[float, float]:
    row_height = size + 5.0
    width = max(text_width(item["label"], size) for item in items) + sample + 16.0
    return width, row_height * len(items) + 8.0


def draw_legend(svg: Svg, placer: TextPlacer, x: float, y: float,
                items: Sequence[Dict[str, Any]], size: float = 10.5,
                sample: float = 26.0, row_gap: float = 4.0) -> Box:
    """Bordered legend box placed at ``(x, y)`` in absolute pixels."""
    row_height = size + 5.0
    width, height = legend_size(items, size, sample)
    box = Box(x, y, width, height)
    svg.rect(box.x, box.y, box.w, box.h, fill=PANEL, stroke="#c8cedb", width=0.9, rx=3.0)
    for index, item in enumerate(items):
        cy = box.y + 4.0 + row_height * (index + 0.5)
        color = item.get("color", INK)
        style = item.get("style", "line")
        dash = item.get("dash")
        marker = item.get("marker")
        if style == "bar":
            svg.rect(box.x + 8.0, cy - size * 0.35, sample - 8.0, size * 0.7,
                     fill=color, rx=1.0)
        else:
            svg.line(box.x + 8.0, cy, box.x + 8.0 + sample - 8.0, cy, stroke=color,
                     width=2.0 if style == "line" else 1.4, dash=dash)
            if marker:
                svg.marker(marker, box.x + 8.0 + (sample - 8.0) / 2.0, cy, 6.0, PANEL)
                svg.marker(marker, box.x + 8.0 + (sample - 8.0) / 2.0, cy, 4.0, color)
        svg.text(box.x + sample + 8.0, cy, item["label"], size=size, anchor="start",
                 fill=INK_SOFT)
    placer.reserve(box.expanded(1.5, 1.5))
    return box


def figure_frame(title: str, subtitle: str = "", width: float = 1240.0,
                 height: float = 560.0) -> Tuple[Svg, TextPlacer]:
    svg = Svg(width, height, title)
    svg.text(28.0, 26.0, title, size=15.0, weight="bold", fill=INK, anchor="start")
    if subtitle:
        svg.text(28.0, 44.0, subtitle, size=10.5, fill=MUTED, anchor="start")
    placer = TextPlacer(Box(10.0, 8.0, width - 20.0, height - 16.0), default_size=10.5)
    placer.reserve(Box(24.0, 12.0, text_width(title, 15.0), 20.0))
    if subtitle:
        placer.reserve(Box(24.0, 36.0, text_width(subtitle, 10.5), 14.0))
    return svg, placer


def figure_caption(svg: Svg, text: str, width: float, height: float) -> None:
    svg.text(28.0, height - 12.0, text, size=10.0, fill=MUTED, anchor="start")


def panel_label(svg: Svg, placer: TextPlacer, x: float, y: float, text: str) -> None:
    svg.text(x, y, text, size=12.0, weight="bold", fill=INK, anchor="start")
    placer.reserve(Box(x, y - 9.0, text_width(text, 12.0), 18.0))


# ---------------------------------------------------------------------------
# Input discovery
# ---------------------------------------------------------------------------


def load_json(path: Path) -> Any:
    """Parse a JSON artifact; ``None`` when missing or malformed."""
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, (dict, list)) else None


def _display(path: Optional[Path], root: Path) -> Optional[str]:
    if path is None:
        return None
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def discover_hardware(root: Path) -> Dict[str, Dict[str, Any]]:
    """Every ``hardware_profile_<device>.json`` next to the paper artifacts."""
    devices: Dict[str, Dict[str, Any]] = {}
    directory = root / PAPER_DIR
    for path in sorted(directory.glob("hardware_profile_*.json")):
        stem = path.stem.replace("hardware_profile_", "")
        payload = load_json(path)
        if not payload:
            continue
        if not payload.get("measured", True):
            continue
        devices[stem.lower()] = {"path": _display(path, root), "payload": payload}
    return devices


_CALIBRATION_PATTERNS = [
    "stage1_l4_calibration.json",
    "stage1_calibration.json",
    "stage2_l4_calibration.json",
    "calibration_predictions.json",
    "held_out_parity.json",
    "parity_predictions.json",
]
_SERVING_PATTERNS = [
    "serving_replay.json",
    "serving_replay_l4.json",
    "serving_replay_a100.json",
    "serving_l4.json",
    "serving_pareto.json",
    "serving_results.json",
]


def discover_optional_inputs(root: Path) -> Dict[str, List[Path]]:
    directory = root / PAPER_DIR
    calibration: List[Path] = []
    for name in _CALIBRATION_PATTERNS:
        candidate = directory / name
        if candidate.exists():
            calibration.append(candidate)
    if directory.exists():
        for pattern in ("*calibration*.json", "*parity*.json"):
            for path in sorted(directory.glob(pattern)):
                if path.name in {"splits.json", "stage1_l4_results.json"}:
                    continue
                if path not in calibration:
                    calibration.append(path)
    serving: List[Path] = []
    for name in _SERVING_PATTERNS:
        candidate = directory / name
        if candidate.exists():
            serving.append(candidate)
    if directory.exists():
        for pattern in ("*serving*.json", "*pareto*.json"):
            for path in sorted(directory.glob(pattern)):
                if path not in serving:
                    serving.append(path)
    return {"calibration": calibration, "serving": serving}


# ---------------------------------------------------------------------------
# Analysis: archive audit (Fig 1 left)
# ---------------------------------------------------------------------------

ARCHIVE_TASKS = {
    "gsm8k": "GSM8K",
    "nq_open": "NQ-Open-stop-control",
}


def analyze_archive(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not payload:
        return None
    tasks_payload = (payload.get("prefix_survival") or {}).get("tasks") or {}
    checks = {entry.get("check"): entry.get("observed")
              for entry in payload.get("checks") or [] if isinstance(entry, dict)}
    tasks: Dict[str, Dict[str, Any]] = {}
    for key, name in ARCHIVE_TASKS.items():
        data = tasks_payload.get(name)
        if not data:
            continue
        config = (data.get("spec_configs") or {}).get("0-1")
        if not config:
            continue
        per_rate = (data.get("goodput") or {}).get("per_rate") or {}
        goodput = per_rate.get("40-1/40-0") or per_rate.get("0-1/0-0")
        if goodput is None and per_rate:
            goodput = next(iter(per_rate.values()))
        tasks[key] = {
            "label": "NQ-Open" if key == "nq_open" else TASK_LABELS[key],
            "archive_task": name,
            "gamma": int(config.get("gamma") or 3),
            "measured_yield": _num(config.get("measured_round_yield")),
            "naive_yield": _num(config.get("naive_geometric_yield")),
            "eta": _num(config.get("eta_accepted_over_drafted")),
            "survival_alpha": _num(config.get("survival_alpha")),
            "survival_curve": [v for v in (config.get("survival_curve") or [])
                               if _num(v) is not None],
            "relative_error": _num(config.get("naive_relative_error")),
            "drafted_per_round": _num(config.get("drafted_per_round")),
            "raw_tokens_s_ratio": _num((goodput or {}).get("raw_tokens_s_ratio")),
            "questions_s_ratio": _num((goodput or {}).get("questions_s_ratio")),
            "goodput_inflation": _num((goodput or {}).get("raw_inflation_vs_questions")),
            "spec_mean_tokens": _num((goodput or {}).get("spec_mean_tokens")),
            "ar_mean_tokens": _num((goodput or {}).get("ar_mean_tokens")),
        }
    if not tasks:
        return None
    return {
        "path": payload.get("_path"),
        "schema": payload.get("schema"),
        "gamma": (payload.get("prefix_survival") or {}).get("gamma"),
        "tasks": tasks,
        "checks": {
            "gsm8k_naive_relative_error": _num(checks.get("gsm8k_naive_relative_error")),
            "nq_open_stop_control_naive_relative_error": _num(
                checks.get("nq_open_stop_control_naive_relative_error")),
            "nq_goodput_raw_inflation": _num(checks.get("nq_goodput_raw_inflation")),
            "target_untracked_share_lm_head": _num(checks.get("target_untracked_share_lm_head")),
            "draft_untracked_share_lm_head": _num(checks.get("draft_untracked_share_lm_head")),
        },
        "all_checks_passed": payload.get("all_checks_passed"),
    }


# ---------------------------------------------------------------------------
# Analysis: Stage 1 L4 engine axis, batch knee, gamma sweep
# ---------------------------------------------------------------------------

ENGINE_ORDER = ["hf_sdpa", "vllm_eager", "vllm_cudagraph"]


def _flatten_engine_runs(runs: Sequence[Dict[str, Any]], engine: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for run in runs:
        if run.get("engine") != engine:
            continue
        for request in run.get("requests") or []:
            row = dict(request)
            row["gamma"] = run.get("gamma")
            rows.append(row)
    return rows


def _aggregate_goodput(rows: Sequence[Dict[str, Any]], task: Optional[str] = None,
                       gamma: Optional[int] = None) -> Tuple[Optional[float], int]:
    selected = [
        row for row in rows
        if (task is None or row.get("task") == task)
        and (gamma is None or int(row.get("gamma") or 0) == int(gamma))
        and _num(row.get("seconds")) and _num(row.get("goodput_tokens")) is not None
    ]
    if not selected:
        return None, 0
    tokens = sum(float(row["goodput_tokens"]) for row in selected)
    seconds = sum(float(row["seconds"]) for row in selected)
    if seconds <= 0:
        return None, len(selected)
    return tokens / seconds, len(selected)


def analyze_engine_axis(stage1: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not stage1:
        return None
    vllm = stage1.get("vllm") or {}
    runs = vllm.get("engine_axis_m1") or []
    hf_rows = [dict(row) for row in stage1.get("hf_matched_m1") or []
               if isinstance(row, dict)]
    series: Dict[str, Dict[str, Dict[str, Any]]] = {}
    engines = {
        "hf_sdpa": hf_rows,
        "vllm_eager": _flatten_engine_runs(runs, "vllm_cg_none"),
        "vllm_cudagraph": _flatten_engine_runs(runs, "vllm_cg_default"),
    }
    for engine, rows in engines.items():
        if not rows:
            continue
        entry: Dict[str, Dict[str, Any]] = {}
        for task in ("gsm8k", "nq_open"):
            ar, n_ar = _aggregate_goodput(rows, task=task, gamma=0)
            spec, n_spec = _aggregate_goodput(rows, task=task, gamma=3)
            speedup = (spec / ar) if (ar and spec) else None
            entry[task] = {
                "ar_goodput_tok_s": ar,
                "spec_goodput_tok_s": spec,
                "speedup": speedup,
                "n_ar": n_ar,
                "n_spec": n_spec,
            }
        series[engine] = entry
    if not series:
        return None
    prompt_sets = {}
    for engine, rows in engines.items():
        prompt_sets[engine] = sorted({row.get("prompt_id") for row in rows
                                      if row.get("prompt_id")})
    matched = len({tuple(value) for value in prompt_sets.values()}) <= 1
    return {
        "gpu": stage1.get("gpu_name"),
        "dtype": stage1.get("dtype"),
        "num_prompts": stage1.get("num_prompts"),
        "vllm_version": (stage1.get("vocab_compat") or {}).get("vllm_version"),
        "gamma": 3,
        "series": series,
        "prompt_sets_matched": matched,
        "prompt_sets": {key: value for key, value in prompt_sets.items()},
    }


def analyze_batch_knee(stage1: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not stage1:
        return None
    runs = ((stage1.get("vllm") or {}).get("batch_knee_m1")) or []
    measured: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for run in runs:
        kind = run.get("batch_kind")
        gamma = int(run.get("gamma") or 0)
        batch = int(run.get("batch_size") or 0)
        reps = run.get("reps") or []
        if not kind or not batch or not reps:
            continue
        goodput = [_num(rep.get("batch_goodput_tok_s")) for rep in reps]
        raw = [_num(rep.get("batch_raw_tok_s")) for rep in reps]
        goodput = [value for value in goodput if value is not None]
        raw = [value for value in raw if value is not None]
        if not goodput:
            continue
        measured.setdefault(kind, {}).setdefault(str(gamma), {})[str(batch)] = {
            "batch": batch,
            "goodput_tok_s": _mean(goodput),
            "goodput_tok_s_reps": goodput,
            "raw_tok_s": _mean(raw) if raw else None,
            "n_reps": len(reps),
            "per_request_tok_s": _mean(goodput) / batch if batch else None,
            "min_commit_per_round": _num((reps[0] or {}).get("min_commit_per_round")),
            "straggler_commit_gap": _num((reps[0] or {}).get("straggler_commit_gap")),
        }
    if not measured:
        return None

    def curve(kind: str, gamma: int) -> List[Tuple[float, float]]:
        entry = measured.get(kind, {}).get(str(gamma)) or {}
        return sorted((value["batch"], value["goodput_tok_s"]) for value in entry.values())

    speedup_curves: Dict[str, List[Tuple[float, float]]] = {}
    knees: Dict[str, Optional[float]] = {}
    for kind in measured:
        spec = curve(kind, 3)
        ar = dict(curve(kind, 0))
        ratios = [(batch, value / ar[batch]) for batch, value in spec if batch in ar and ar[batch]]
        if ratios:
            speedup_curves[kind] = ratios
            knees[kind] = crossing_batch(ratios, 1.0)
    return {
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "draft_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "fixed_max_tokens": (runs[0].get("fixed_max_tokens") if runs else None),
        "cudagraph_mode": (runs[0].get("cudagraph_mode") if runs else None),
        "measured": measured,
        "spec_vs_ar_speedup": speedup_curves,
        "b_crit": knees,
        "b_crit_method": (
            "batch where the measured spec/AR aggregate-goodput speedup crosses 1.0x, "
            "interpolated geometrically in log-batch and log-ratio between the two "
            "bracketing sampled batch sizes"
        ),
        "expected_from_issue": {"identical": 34.0, "diverse": 22.0},
    }


def analyze_gamma_sweep(stage1: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not stage1:
        return None
    vllm = stage1.get("vllm") or {}
    runs = vllm.get("engine_axis_m1") or []

    def sweep_points(section: str, tasks: Sequence[str]) -> Dict[str, List[Dict[str, Any]]]:
        out: Dict[str, List[Dict[str, Any]]] = {task: [] for task in tasks}
        for run in vllm.get(section) or []:
            gamma = int(run.get("gamma") or 0)
            for task in tasks:
                value, n = _aggregate_goodput(run.get("requests") or [], task=task)
                if value is None:
                    continue
                out[task].append({"gamma": gamma, "goodput_tok_s": value, "n": n})
        for task in tasks:
            out[task].sort(key=lambda row: row["gamma"])
        return out

    models: Dict[str, Dict[str, Any]] = {}

    # M1: the gamma sweep has no gamma=0 point, so the AR baseline (and the
    # gamma=3 point) come from the CUDA-graph run of the engine axis, which uses
    # the same model pair, dtype, engine and prompt set.
    cg_runs = [run for run in runs if run.get("engine") == "vllm_cg_default"]
    base_tasks = ("gsm8k", "nq_open")
    cg_points = {"gsm8k": [], "nq_open": []}
    for run in cg_runs:
        gamma = int(run.get("gamma") or 0)
        for task in base_tasks:
            value, n = _aggregate_goodput(run.get("requests") or [], task=task)
            if value is None:
                continue
            cg_points[task].append({"gamma": gamma, "goodput_tok_s": value, "n": n})
    m1 = sweep_points("gamma_sweep_m1", base_tasks)
    for task in base_tasks:
        merged = {row["gamma"]: row for row in cg_points[task]}
        for row in m1[task]:
            merged.setdefault(row["gamma"], row)
        m1[task] = sorted(merged.values(), key=lambda row: row["gamma"])
        baseline = next((row["goodput_tok_s"] for row in m1[task] if row["gamma"] == 0), None)
        for row in m1[task]:
            row["speedup"] = (row["goodput_tok_s"] / baseline) if baseline else None
        if baseline:
            models.setdefault("m1", {"label": "M1  1.5B + 0.5B (W_D/W_T 1:3)",
                                     "params": "1:3", "tasks": {}})
            models["m1"]["tasks"][task] = m1[task]

    m2 = sweep_points("gamma_sweep_m2", base_tasks)
    for task in base_tasks:
        baseline = next((row["goodput_tok_s"] for row in m2[task] if row["gamma"] == 0), None)
        for row in m2[task]:
            row["speedup"] = (row["goodput_tok_s"] / baseline) if baseline else None
    if any(m2.values()):
        models["m2"] = {"label": "M2  3B + 0.5B (W_D/W_T 1:6)", "params": "1:6",
                        "tasks": {task: rows for task, rows in m2.items() if rows}}

    summary: Dict[str, Dict[str, Any]] = {}
    for key, entry in models.items():
        for task, rows in entry["tasks"].items():
            best = max((row for row in rows if row.get("speedup") is not None),
                       key=lambda row: row["speedup"], default=None)
            summary.setdefault(key, {"label": entry["label"], "params": entry["params"],
                                     "best": {}})
            summary[key]["best"][task] = {
                "gamma_star": best["gamma"] if best else None,
                "speedup": best["speedup"] if best else None,
                "goodput_tok_s": best["goodput_tok_s"] if best else None,
            }
    if not models:
        return None
    return {
        "models": models,
        "best": summary,
        "baseline_note": (
            "M1 gamma=0/3 rows come from the stage1_l4_results engine-axis CUDA-graph run "
            "(same model pair, dtype and prompt set as gamma_sweep_m1)"
        ),
    }


# ---------------------------------------------------------------------------
# Analysis: hardware profiles (Fig 2)
# ---------------------------------------------------------------------------


def _model_label(name: str) -> str:
    text = name.replace("qwen2.5-", "Qwen2.5-").replace("llama-3.2-", "Llama-3.2-")
    text = text.replace("-instruct", "")
    for token, label, _dash in MODEL_STYLE:
        if text.lower().endswith(token):
            text = text[: -len(token)] + label
            break
    return text


def _model_dash(name: str) -> Optional[str]:
    for token, _label, dash in MODEL_STYLE:
        if token in name.lower():
            return dash
    return None


def _model_short(name: str) -> str:
    for token, label, _dash in MODEL_STYLE:
        if token in name.lower():
            return label
    return name


def head_share(plan_model: Dict[str, Any]) -> Optional[float]:
    """``lm_head`` share of the decoder linear weights (not the embeddings)."""
    shapes = plan_model.get("linear_shapes") or {}
    head = shapes.get("lm_head")
    if not head:
        return None
    head_params = _num(head.get("K")) or 0.0
    head_params *= _num(head.get("N")) or 0.0
    layers = ((plan_model.get("shape") or {}).get("num_hidden_layers")) or 1
    body = 0.0
    for name, shape in shapes.items():
        if name == "lm_head":
            continue
        body += (_num(shape.get("K")) or 0.0) * (_num(shape.get("N")) or 0.0)
    body *= layers
    total = body + head_params
    return head_params / total if total > 0 else None


def analyze_hardware(devices: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not devices:
        return None
    out_devices: Dict[str, Dict[str, Any]] = {}
    for key, entry in devices.items():
        payload = entry["payload"]
        bandwidth = payload.get("streaming_bandwidth") or {}
        env = payload.get("environment") or {}
        gpu = (env.get("gpu") or {})
        precision_blocks = (payload.get("gemm") or {}).get("precisions") or []
        chosen = None
        for block in precision_blocks:
            if block.get("precision") == "bfloat16" and _num(block.get("peak_tflops")):
                chosen = block
        if chosen is None:
            chosen = next((block for block in precision_blocks if block.get("precision")),
                          precision_blocks[0] if precision_blocks else None)
        models: Dict[str, Dict[str, Any]] = {}
        plan_models = ((payload.get("plan") or {}).get("models")) or {}
        if chosen:
            for name, model in (chosen.get("models") or {}).items():
                curves = model.get("F_eff_tflops") or {}
                points = sorted((float(key_m), _num(value)) for key_m, value in curves.items()
                                if _num(value) is not None)
                if not points:
                    continue
                plan_model = plan_models.get(name) or {}
                models[name] = {
                    "label": _model_label(name),
                    "short": _model_short(name),
                    "dash": _model_dash(name),
                    "M": [point[0] for point in points],
                    "F_eff_tflops": [point[1] for point in points],
                    "efficiency": model.get("efficiency"),
                    "lm_head_share": head_share(plan_model),
                }
        if not models:
            continue
        out_devices[key] = {
            "path": entry["path"],
            "label": (key.upper() if key.upper() in {"T4", "L4", "A100"} else key),
            "gpu_name": gpu.get("name"),
            "precision": (chosen or {}).get("precision"),
            "peak_tflops": _num((chosen or {}).get("peak_tflops")),
            "bandwidth": {
                "effective_rw_GB_s": _num(bandwidth.get("read_write_GB_s")),
                "read_only_GB_s": _num(bandwidth.get("read_only_GB_s")),
                "write_only_GB_s": _num(bandwidth.get("write_only_GB_s")),
                "samples": [
                    {"buffer_mib": _num(sample.get("buffer_mib")),
                     "copy_rw_GB_s": _num(sample.get("copy_rw_GB_s"))}
                    for sample in bandwidth.get("samples") or []
                ],
            },
            "tau_launch_us": _num((payload.get("launch_overhead") or {}).get("tau_launch_us")),
            "tau_launch_plus_sync_us": _num(
                (payload.get("launch_overhead") or {}).get("launch_plus_sync_us")),
            "models": models,
        }
    if not out_devices:
        return None
    order = [key for key in ("t4", "l4", "a100") if key in out_devices]
    order += [key for key in sorted(out_devices) if key not in order]
    return {"devices": out_devices, "order": order,
            "bandwidth_span_GB_s": [
                min(value["bandwidth"]["effective_rw_GB_s"] for value in out_devices.values()),
                max(value["bandwidth"]["effective_rw_GB_s"] for value in out_devices.values()),
            ]}


# ---------------------------------------------------------------------------
# Analysis: optional Stage-2 / Stage-4 inputs (Fig 4, Fig 5)
# ---------------------------------------------------------------------------

_PICK_PREDICTED = ("predicted_speedup", "predicted_speedup_e2e", "predicted", "prediction",
                   "speedup_pred", "pred", "model_speedup", "y_pred")
_PICK_ACTUAL = ("measured_speedup", "measured_speedup_e2e", "actual_speedup", "actual",
                "measured", "observed", "truth", "y_true", "speedup_measured")
_PICK_PREDICTOR = ("predictor", "method", "model_name", "strategy", "arm")
_PICK_OVERHEAD = ("overhead_ms", "misfire_ms", "extra_ms", "penalty_ms")
_PICK_POLICY = ("policy", "name", "label", "strategy", "arm", "controller")
_PICK_GOODPUT = ("goodput_tok_s", "goodput", "throughput_tok_s", "tokens_per_second",
                 "goodput_tokens_per_s")
_PICK_E2E = ("e2e_p95_ms", "request_e2e_p95_ms", "latency_p95_ms", "e2e_p95")
_PICK_TTFT = ("ttft_p95_ms", "ttft_p95", "time_to_first_token_p95_ms")


def _first_number(row: Dict[str, Any], keys: Sequence[str]) -> Optional[float]:
    for key in keys:
        value = _num(row.get(key))
        if value is not None:
            return value
    return None


def _first_text(row: Dict[str, Any], keys: Sequence[str]) -> Optional[str]:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _rows_of(payload: Any, keys: Sequence[str]) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if not isinstance(payload, dict):
        return []
    for key in keys:
        value = payload.get(key)
        if isinstance(value, list):
            rows = [row for row in value if isinstance(row, dict)]
            if rows:
                return rows
        if isinstance(value, dict):
            rows: List[Dict[str, Any]] = []
            for name, inner in value.items():
                if isinstance(inner, list):
                    for row in inner:
                        if isinstance(row, dict):
                            merged = dict(row)
                            merged.setdefault("predictor", name)
                            rows.append(merged)
            if rows:
                return rows
    return []


def _direction(value: float) -> int:
    if value > 1.0:
        return 1
    if value < 1.0:
        return -1
    return 0


def analyze_parity(payload: Optional[Dict[str, Any]],
                   path: Optional[Path] = None,
                   root: Path = REPO_ROOT) -> Optional[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if isinstance(payload, dict) and isinstance(payload.get("holdout"), dict):
        # Native stage1-l4-calibration/v1 schema (Issue #7)
        holdout = payload["holdout"]
        for split in ("gamma_m1", "batch_m1", "m2_zero_shot"):
            section = holdout.get(split)
            if not isinstance(section, dict):
                continue
            s_rows = section.get("rows") or []
            lookup_preds = section.get("lookup_predictions") or []
            for idx, r in enumerate(s_rows):
                if not isinstance(r, dict):
                    continue
                row_a = dict(r)
                row_a.setdefault("predictor", "analytic")
                row_a.setdefault("split", split)
                row_a.setdefault("id", f"{split}-{r.get('model')}-b{r.get('batch')}-g{r.get('gamma')}")
                rows.append(row_a)
                if idx < len(lookup_preds) and _num(lookup_preds[idx]) is not None:
                    row_l = dict(r)
                    row_l["predictor"] = "same_budget_lookup"
                    row_l["predicted_speedup"] = float(lookup_preds[idx])
                    row_l["split"] = split
                    row_l["id"] = f"{split}-{r.get('model')}-b{r.get('batch')}-g{r.get('gamma')}"
                    rows.append(row_l)
        if not rows and isinstance(holdout.get("pooled"), dict):
            for r in holdout["pooled"].get("rows") or []:
                if isinstance(r, dict):
                    row_a = dict(r)
                    row_a.setdefault("predictor", "analytic")
                    rows.append(row_a)
    if not rows:
        rows = _rows_of(payload, ("predictions", "rows", "points", "records", "parity"))
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        predicted = _first_number(row, _PICK_PREDICTED)
        actual = _first_number(row, _PICK_ACTUAL)
        if predicted is None or actual is None or predicted <= 0 or actual <= 0:
            continue
        name = _first_text(row, _PICK_PREDICTOR) or "analytic"
        point = {
            "id": row.get("id") or row.get("prompt_id") or row.get("shape"),
            "predicted": predicted,
            "actual": actual,
            "overhead_ms": _first_number(row, _PICK_OVERHEAD),
            "split": row.get("split") or row.get("holdout") or row.get("device"),
        }
        grouped.setdefault(name, []).append(point)
    if not grouped:
        return None
    series: Dict[str, Dict[str, Any]] = {}
    for name, points in grouped.items():
        errors = [point["predicted"] / point["actual"] - 1.0 for point in points]
        absolute = [abs(value) for value in errors]
        misfires = [point for point in points
                    if _direction(point["predicted"]) != _direction(point["actual"])]
        overheads = [point["overhead_ms"] for point in points
                     if point["overhead_ms"] is not None]
        series[name] = {
            "points": points,
            "n": len(points),
            "mape": sum(absolute) / len(absolute),
            "rmse": math.sqrt(sum(value * value for value in errors) / len(errors)),
            "bias": sum(errors) / len(errors),
            "direction_error_rate": len(misfires) / len(points),
            "misfires": len(misfires),
            "mean_misfire_overhead_ms": _mean(overheads) if overheads else None,
        }
    return {
        "path": _display(path, root) if path else None,
        "series": series,
        "n_total": sum(entry["n"] for entry in series.values()),
    }


def analyze_serving(payload: Optional[Dict[str, Any]],
                    path: Optional[Path] = None,
                    root: Path = REPO_ROOT) -> Optional[Dict[str, Any]]:
    rows = _rows_of(payload, ("policies", "results", "arms", "baselines", "points",
                              "serve", "serving"))
    if not rows and isinstance(payload, dict) and isinstance(payload.get("trajectories"), dict):
        # Native serving_replay.py schema (Issue #9)
        trajs = payload["trajectories"]
        chosen = None
        for pref in ("bursty-load0.95", "poisson-load0.95", "bursty-load0.5", "poisson-load0.5"):
            if isinstance(trajs.get(pref), dict) and isinstance(trajs[pref].get("policies"), dict):
                chosen = trajs[pref]["policies"]
                break
        if chosen is None:
            for val in trajs.values():
                if isinstance(val, dict) and isinstance(val.get("policies"), dict):
                    chosen = val["policies"]
                    break
        if chosen:
            has_best_static = "best_static_k" in chosen
            for key, entry in chosen.items():
                if not isinstance(entry, dict):
                    continue
                if has_best_static and key.startswith("static_k_"):
                    continue
                row = dict(entry)
                row.setdefault("policy", key)
                rows.append(row)
    points: List[Dict[str, Any]] = []
    for row in rows:
        goodput = _first_number(row, _PICK_GOODPUT)
        e2e = _first_number(row, _PICK_E2E)
        if goodput is None or e2e is None:
            continue
        name = _first_text(row, _PICK_POLICY) or f"policy-{len(points)}"
        ours = bool(row.get("ours")) or "ours" in name.lower() or "gate" in name.lower()
        points.append({
            "policy": name,
            "goodput_tok_s": goodput,
            "e2e_p95_ms": e2e,
            "ttft_p95_ms": _first_number(row, _PICK_TTFT),
            "slo_attainment": _first_number(row, ("slo_attainment", "slo", "slo_rate")),
            "ours": ours,
        })
    if not points:
        return None
    # Pareto front: maximise goodput, minimise E2E P95.
    ordered = sorted(points, key=lambda point: (point["e2e_p95_ms"], -point["goodput_tok_s"]))
    frontier: List[Dict[str, Any]] = []
    best = -math.inf
    for point in ordered:
        if point["goodput_tok_s"] > best:
            best = point["goodput_tok_s"]
            frontier.append(point)
    return {
        "path": _display(path, root) if path else None,
        "points": points,
        "frontier": frontier,
        "n": len(points),
    }


# ---------------------------------------------------------------------------
# Renderer: Fig 1
# ---------------------------------------------------------------------------


def render_fig1(data: Dict[str, Any], placer_out: Optional[Dict[str, Any]] = None) -> str:
    archive = data.get("archive")
    engine = data.get("engine_axis")
    if not archive or not engine:
        raise ValueError("fig1 requires archive_audit.json and stage1_l4_results.json")
    width, height = 1240.0, 660.0
    svg, placer = figure_frame(FIGURE_TITLES["fig1"],
                               "Old ratio formula bias and the engine-overhead axis "
                               "(L4, identical tokenised prompts)",
                               width, height)
    gsm = archive["tasks"].get("gsm8k") or {}
    nq = archive["tasks"].get("nq_open") or {}

    # -- (a) round yield: measured vs old formula -------------------------
    box_a = Box(78.0, 100.0, 520.0, 250.0)
    panel_label(svg, placer, box_a.x, box_a.y - 24.0, "(a)  Round yield, gamma = 3")
    axes_a = Axes(svg, placer, box_a, xlim=(0.0, 2.0), ylim=(0.0, 3.9),
                  xticks=[0.5, 1.5], xtick_labels=["GSM8K", "NQ-Open"],
                  ylabel="tokens / round", y_tick_digits=1)
    bars = [
        (0.5, gsm.get("measured_yield"), C_BLUE, -1),
        (0.5, gsm.get("naive_yield"), C_RED, 1),
        (1.5, nq.get("measured_yield"), C_BLUE, -1),
        (1.5, nq.get("naive_yield"), C_RED, 1),
    ]
    bar_width = 70.0
    for center, value, color, direction in bars:
        if value is None:
            continue
        x, top = axes_a.bar(center + direction * 0.155, value, bar_width, color)
        axes_a.annotate(x, top - 11.0, _fmt(value, 2), size=10.5, prefer="above",
                        weight="bold", fill=color)
    for center, entry in ((0.5, gsm), (1.5, nq)):
        error = entry.get("relative_error")
        naive = entry.get("naive_yield")
        if error is None or naive is None:
            continue
        # Inside the (red) naive bar: white text never collides with the value
        # labels that sit above the bar tops.
        svg.text(axes_a.px(center + 0.155), axes_a.py(naive * 0.86), _pct(error),
                 size=11.5, anchor="middle", weight="bold", fill="#ffffff")
    draw_legend_row(svg, placer, box_a.x, axes_a.content_bottom + 10.0,
                    [{"label": "measured  mu(gamma) = 1 + sum_j S_j", "color": C_BLUE},
                     {"label": "old  (1 - a^(gamma+1)) / (1 - a),  a = acc/draft",
                      "color": C_RED}], size=10.0)
    svg.text(box_a.x, axes_a.content_bottom + 34.0,
             "the old formula under-counts round yield by "
             f"{_pct(gsm.get('relative_error'))} (GSM8K) and "
             f"{_pct(nq.get('relative_error'))} (NQ-Open)",
             size=10.5, fill=INK_SOFT, anchor="start")

    # -- (b) NQ goodput inflation inset -----------------------------------
    box_b = Box(78.0, 486.0, 520.0, 96.0)
    panel_label(svg, placer, box_b.x, box_b.y - 22.0,
                "(b)  NQ-Open goodput inflation (stop-control run)")
    axes_b = Axes(svg, placer, box_b, xlim=(0.0, 2.0), ylim=(0.0, 1.48),
                  xticks=[0.5, 1.5], xtick_labels=["raw tokens/s", "questions/s"],
                  ylabel="spec / AR", y_tick_digits=1)
    raw_ratio = nq.get("raw_tokens_s_ratio")
    questions_ratio = nq.get("questions_s_ratio")
    inflation = nq.get("goodput_inflation")
    for center, value, color in ((0.5, raw_ratio, C_RED), (1.5, questions_ratio, C_GREEN)):
        if value is None:
            continue
        x, top = axes_b.bar(center, value, 78.0, color)
        axes_b.annotate(x, top - 10.0, _fmt(value, 3), size=10.5, prefer="above",
                        weight="bold", fill=color)
    axes_b.horizontal(1.0, color=MUTED, dash="4 3",
                      label="1.0x (no speculation)" if raw_ratio else None,
                      label_x=box_b.right - 6.0, label_anchor="end")
    if inflation:
        axes_b.annotate(axes_b.px(1.0), axes_b.py(1.4),
                        f"{'+' if inflation >= 1 else ''}"
                        f"{(inflation - 1.0) * 100:.1f}% inflated by stop-word spill",
                        size=10.5, prefer="above", weight="bold", fill=C_RED)

    # -- (c) engine overhead axis ----------------------------------------
    box_c = Box(712.0, 100.0, 486.0, 330.0)
    panel_label(svg, placer, box_c.x, box_c.y - 24.0,
                "(c)  Same 16 prompts, L4 engine axis")
    series = engine["series"]
    engines = [name for name in ENGINE_ORDER if name in series]
    axes_c = Axes(svg, placer, box_c, xlim=(-0.35, len(engines) - 0.65),
                  ylim=(0.3, 1.9), xticks=list(range(len(engines))),
                  xtick_labels=[ENGINE_LABELS[name] for name in engines],
                  ylabel="spec / AR goodput", xlabel="engine  (gamma = 3 vs gamma = 0)",
                  y_tick_digits=2)
    axes_c.horizontal(1.0, color=MUTED, dash="5 4", label="1.0x (spec = AR)",
                      label_x=box_c.right - 6.0, label_anchor="end")
    task_styles = {
        "gsm8k": {"color": C_BLUE, "marker": "circle", "dash": None, "label": "GSM8K"},
        "nq_open": {"color": C_RED, "marker": "square", "dash": "6 3", "label": "NQ-Open"},
    }
    for task, style in task_styles.items():
        points = []
        for index, name in enumerate(engines):
            entry = series[name].get(task) or {}
            value = entry.get("speedup")
            if value is None:
                continue
            points.append((float(index), value))
        if not points:
            continue
        axes_c.line(points, style["color"], width=2.0, dash=style["dash"],
                    markers=style["marker"], marker_size=8.0)
        for x, value in points:
            axes_c.data_label(x, value, f"{value:.2f}x", size=10.5,
                              prefer="above" if value >= 1.0 else "below",
                              fill=style["color"], weight="bold")
    draw_legend(svg, placer, box_c.x + 12.0, box_c.y + 10.0,
                [{"label": "GSM8K", "color": C_BLUE, "style": "line", "marker": "circle"},
                 {"label": "NQ-Open", "color": C_RED, "style": "line", "marker": "square",
                  "dash": "6 3"}], size=10.5)
    svg.text(box_c.x, axes_c.content_bottom + 16.0,
             "HF SDPA -> vLLM eager -> vLLM CUDA-graph on the same 16 prompts "
             "(8 GSM8K + 8 NQ-Open)",
             size=10.0, fill=MUTED, anchor="start")

    figure_caption(svg, "Sources: results/v2_paper/archive_audit.json, "
                        "results/v2_paper/stage1_l4_results.json  |  " + DPI_NOTE,
                   width, height)
    if placer_out is not None:
        placer_out["text_collisions"] = placer.collisions
    return svg.to_svg()


# ---------------------------------------------------------------------------
# Renderer: Fig 2
# ---------------------------------------------------------------------------


def render_fig2(data: Dict[str, Any], placer_out: Optional[Dict[str, Any]] = None) -> str:
    hardware = data.get("hardware")
    if not hardware:
        raise ValueError("fig2 requires at least one hardware_profile_*.json")
    devices = hardware["devices"]
    order = hardware["order"]
    width, height = 1240.0, 660.0
    svg, placer = figure_frame(
        FIGURE_TITLES["fig2"],
        "Streaming bandwidth calibration and measured narrow-matrix efficiency "
        "F_eff(M) for M = 1..128",
        width, height)

    # -- (a) streaming bandwidth -----------------------------------------
    box_a = Box(84.0, 104.0, 398.0, 292.0)
    panel_label(svg, placer, box_a.x, box_a.y - 24.0, "(a)  Streaming bandwidth")
    metrics = [("effective_rw_GB_s", "copy rw (BW_eff)", C_BLUE),
               ("read_only_GB_s", "read-only", C_AMBER),
               ("write_only_GB_s", "write-only", C_GREEN)]
    peak = max((devices[key]["bandwidth"][metric] or 0.0)
               for key in order for metric, _label, _color in metrics)
    axes_a = Axes(svg, placer, box_a, xlim=(0.0, float(len(order))),
                  ylim=(0.0, peak * 1.3),
                  xticks=[index + 0.5 for index in range(len(order))],
                  xtick_labels=[devices[key]["label"] for key in order],
                  ylabel="GB/s", y_tick_digits=0)
    bar_width = 30.0
    for device_index, key in enumerate(order):
        device = devices[key]
        for metric_index, (metric, _label, color) in enumerate(metrics):
            value = device["bandwidth"][metric]
            if value is None:
                continue
            center = device_index + 0.5 + (metric_index - 1) * 0.20
            x, top = axes_a.bar(center, value, bar_width, color)
            axes_a.annotate(x, top - 10.0, _fmt(value, 0), size=9.5, prefer="above",
                            fill=color, weight="bold")
    draw_legend_row(svg, placer, box_a.x, axes_a.content_bottom + 10.0,
                    [{"label": label, "color": color}
                     for _metric, label, color in metrics], size=9.5)
    low, high = hardware["bandwidth_span_GB_s"]
    svg.text(box_a.x, axes_a.content_bottom + 34.0,
             f"measured BW_eff span {low:.0f}-{high:.0f} GB/s",
             size=10.0, fill=INK_SOFT, anchor="start")

    # -- (b) F_eff(M) curves ---------------------------------------------
    box_b = Box(596.0, 104.0, 600.0, 292.0)
    panel_label(svg, placer, box_b.x, box_b.y - 24.0,
                "(b)  Narrow-matrix efficiency F_eff(M)")
    values = [value for key in order
              for model in devices[key]["models"].values()
              for value in model["F_eff_tflops"]]
    axes_b = Axes(svg, placer, box_b, xlim=(1.0, 128.0),
                  ylim=(0.15, max(values) * 1.9), xscale="log", yscale="log",
                  xticks=[1, 2, 4, 8, 16, 32, 64, 128],
                  xtick_labels=["1", "2", "4", "8", "16", "32", "64", "128"],
                  ylabel="F_eff (TFLOP/s)",
                  xlabel="M = B * k  (tokens per GEMM batch)")
    legend_items: List[Dict[str, Any]] = []
    for index, key in enumerate(order):
        device = devices[key]
        color = DEVICE_COLORS.get(key, SERIES[(index + 4) % len(SERIES)])
        for model in device["models"].values():
            points = list(zip(model["M"], model["F_eff_tflops"]))
            axes_b.line(points, color, width=1.9, dash=model.get("dash"),
                        markers="circle", marker_size=5.2, marker_every=2)
        precision = (device["precision"] or "").replace("float", "f").replace("bfloat", "bf")
        legend_items.append({"label": f"{device['label']} {precision}", "color": color,
                             "style": "line"})
    model_legend = [{"label": label, "color": C_SLATE, "style": "line", "dash": dash}
                    for _token, label, dash in MODEL_STYLE
                    if any(label == model["short"] for key in order
                           for model in devices[key]["models"].values())]
    draw_legend(svg, placer, box_b.x + 10.0, box_b.y + 8.0, legend_items, size=9.5)
    if model_legend:
        legend_w, legend_h = legend_size(model_legend, 9.5)
        draw_legend(svg, placer, box_b.right - legend_w - 12.0,
                    box_b.bottom - legend_h - 12.0, model_legend, size=9.5)
    svg.text(box_b.x, axes_b.content_bottom + 34.0,
             "1.5B / 3B / 7B curves coincide within a few percent: decode-step "
             "linears are bandwidth-bound, so only the device scale separates them",
             size=10.0, fill=INK_SOFT, anchor="start")

    # -- (c) lm_head share ------------------------------------------------
    box_c = Box(596.0, 528.0, 600.0, 62.0)
    panel_label(svg, placer, box_c.x, box_c.y - 20.0,
                "(c)  lm_head share of decoder linear weights")
    axis_device = devices.get("l4") or devices[order[0]]
    shares = [(model["label"], model["lm_head_share"])
              for model in axis_device["models"].values()
              if model["lm_head_share"] is not None]
    shares.sort(key=lambda item: item[1])
    axes_c = Axes(svg, placer, box_c, xlim=(0.0, 0.35),
                  ylim=(-0.5, len(shares) - 0.5),
                  yticks=list(range(len(shares))),
                  ytick_labels=[label for label, _share in shares],
                  xticks=[0.0, 0.1, 0.2, 0.3],
                  xlabel="lm_head / (decoder linear weights)", grid=False,
                  y_tick_digits=2, tick_size=10.0, xlabel_size=10.5)
    for index, (label, share) in enumerate(shares):
        y = axes_c.py(index) - 7.0
        svg.rect(axes_c.px(0.0), y, axes_c.px(share) - axes_c.px(0.0), 14.0,
                 fill=C_PURPLE, opacity=0.85, rx=2.0)
        svg.text(axes_c.px(share) + 6.0, y + 7.0, f"{share * 100:.1f}%", size=10.0,
                 fill=C_PURPLE, weight="bold", anchor="start")
    figure_caption(svg, "Sources: " + ", ".join(devices[key]["path"] for key in order)
                   + "  |  " + DPI_NOTE, width, height)
    if placer_out is not None:
        placer_out["text_collisions"] = placer.collisions
    return svg.to_svg()


# ---------------------------------------------------------------------------
# Renderer: Fig 3
# ---------------------------------------------------------------------------


def render_fig3(data: Dict[str, Any], placer_out: Optional[Dict[str, Any]] = None) -> str:
    knee = data.get("batch_knee")
    sweep = data.get("gamma_sweep")
    if not knee or not sweep:
        raise ValueError("fig3 requires stage1_l4_results.json")
    width, height = 1260.0, 572.0
    svg, placer = figure_frame(
        FIGURE_TITLES["fig3"],
        "Measured CUDA-graph batch knee and the rightward shift of the optimal "
        "draft length with the parameter ratio",
        width, height)

    # -- (a) batch knee ---------------------------------------------------
    box_a = Box(84.0, 104.0, 540.0, 330.0)
    panel_label(svg, placer, box_a.x, box_a.y - 24.0,
                "(a)  Aggregate goodput vs batch size (L4, CUDA graph)")
    batches = sorted({row["batch"] for kind in knee["measured"].values()
                      for gamma in kind.values() for row in gamma.values()})
    peak = max(row["goodput_tok_s"] for kind in knee["measured"].values()
               for gamma in kind.values() for row in gamma.values())
    axes_a = Axes(svg, placer, box_a, xlim=(1.0, 64.0), ylim=(0.0, peak * 1.2),
                  xscale="log", xticks=batches,
                  xtick_labels=[f"{int(batch)}" for batch in batches],
                  ylabel="aggregate goodput (tok/s)", xlabel="batch size B",
                  y_tick_digits=0)
    styles = {
        ("identical", 0): {"color": C_SLATE, "dash": "5 3", "marker": "none",
                           "label": "AR, identical prompts"},
        ("diverse", 0): {"color": C_SLATE, "dash": "2 3", "marker": "none",
                         "label": "AR, heterogeneous prompts"},
        ("identical", 3): {"color": C_BLUE, "dash": None, "marker": "circle",
                           "label": "Spec (gamma=3), identical"},
        ("diverse", 3): {"color": C_RED, "dash": "6 3", "marker": "square",
                         "label": "Spec (gamma=3), heterogeneous"},
    }
    legend_items: List[Dict[str, Any]] = []
    for (kind, gamma), style in styles.items():
        entry = (knee["measured"].get(kind) or {}).get(str(gamma))
        if not entry:
            continue
        points = sorted((row["batch"], row["goodput_tok_s"]) for row in entry.values())
        axes_a.line(points, style["color"], width=2.0, dash=style["dash"],
                    markers=style["marker"], marker_size=6.4)
        legend_items.append({"label": style["label"], "color": style["color"],
                             "style": "line", "dash": style["dash"],
                             "marker": style["marker"]})
    knee_labels = {"identical": "identical", "diverse": "heterogeneous"}
    for index, (kind, value) in enumerate(sorted(knee["b_crit"].items())):
        if value is None:
            continue
        x = axes_a.vertical(value, color=C_PURPLE, dash="4 3", width=1.3)
        label = f"B_crit({knee_labels.get(kind, kind)}) = {value:.1f}"
        anchor = "start" if x + text_width(label, 9.5) + 10.0 < box_a.right else "end"
        axes_a.annotate(x + (6.0 if anchor == "start" else -6.0),
                        box_a.y + 14.0 + index * 16.0, label, size=9.5,
                        anchor=anchor, fill=C_PURPLE, weight="bold")
    draw_legend(svg, placer, box_a.x + 10.0, box_a.y + 46.0, legend_items, size=9.5)
    svg.text(box_a.x, axes_a.content_bottom + 16.0,
             "B_crit = batch where the measured spec/AR goodput ratio crosses 1.0x",
             size=10.0, fill=MUTED, anchor="start")

    # -- (b) gamma* shift -------------------------------------------------
    box_b = Box(716.0, 104.0, 500.0, 330.0)
    panel_label(svg, placer, box_b.x, box_b.y - 24.0,
                "(b)  Goodput speedup vs draft length gamma")
    models = sweep["models"]
    gammas = sorted({row["gamma"] for entry in models.values()
                     for rows in entry["tasks"].values() for row in rows})
    peak_speedup = max(row["speedup"] for entry in models.values()
                       for rows in entry["tasks"].values() for row in rows
                       if row.get("speedup") is not None)
    axes_b = Axes(svg, placer, box_b, xlim=(min(gammas) - 0.4, max(gammas) + 0.4),
                  ylim=(0.0, peak_speedup * 1.12), xticks=gammas,
                  xtick_labels=[f"{gamma}" for gamma in gammas],
                  ylabel="speedup vs gamma = 0",
                  xlabel="draft tokens per round (gamma)", y_tick_digits=1)
    axes_b.horizontal(1.0, color=MUTED, dash="5 4", label="1.0x (spec = AR)",
                      label_x=box_b.right - 6.0, label_anchor="end")
    task_colors = {"gsm8k": C_BLUE, "nq_open": C_RED}
    task_markers = {"gsm8k": "circle", "nq_open": "square"}
    legend_items = []
    for model_key, entry in models.items():
        for task, rows in entry["tasks"].items():
            points = [(row["gamma"], row["speedup"]) for row in rows
                      if row.get("speedup") is not None]
            if len(points) < 2:
                continue
            color = task_colors.get(task, C_SLATE)
            marker = task_markers.get(task, "circle")
            dash = None if model_key == "m1" else "6 3"
            axes_b.line(points, color, width=2.0, dash=dash, markers=marker,
                        marker_size=6.4)
            legend_items.append({
                "label": f"{entry['params']} {TASK_LABELS.get(task, task)}",
                "color": color, "style": "line", "dash": dash, "marker": marker})
    for model_key, entry in models.items():
        best = (sweep["best"].get(model_key) or {}).get("best") or {}
        stat = best.get("gsm8k") or {}
        if stat.get("gamma_star") is None:
            continue
        x, y = axes_b.px(stat["gamma_star"]), axes_b.py(stat["speedup"])
        svg.star(x, y, 9.5, fill=C_AMBER)
        label = (f"{entry['params']}  gamma*={stat['gamma_star']}  "
                 f"{stat['speedup']:.2f}x")
        axes_b.annotate(x, y - 19.0, label, size=10.0, prefer="above",
                        fill=C_AMBER, weight="bold")
    nq_cross = [row for entry in models.values()
                for task, rows in entry["tasks"].items() if task == "nq_open"
                for row in rows if row.get("speedup") and row["speedup"] > 1.0]
    if nq_cross:
        axes_b.annotate(box_b.x + 10.0, box_b.y + 14.0,
                        "NQ-Open crosses 1.0x for 1:6", size=10.0, anchor="start",
                        fill=C_RED, weight="bold")
    draw_legend(svg, placer, box_b.x + 10.0, box_b.y + 40.0, legend_items, size=9.5)
    svg.text(box_b.x, axes_b.content_bottom + 16.0,
             "each point is the aggregate goodput of the same 16 prompts "
             "(8 GSM8K + 8 NQ-Open)",
             size=10.0, fill=MUTED, anchor="start")
    figure_caption(svg, "Source: results/v2_paper/stage1_l4_results.json  |  "
                        "2 repetitions per batch point  |  " + DPI_NOTE,
                   width, height)
    if placer_out is not None:
        placer_out["text_collisions"] = placer.collisions
    return svg.to_svg()


# ---------------------------------------------------------------------------
# Renderer: Fig 4 (optional)
# ---------------------------------------------------------------------------


def render_fig4(data: Dict[str, Any], placer_out: Optional[Dict[str, Any]] = None) -> str:
    parity = data.get("parity")
    if not parity:
        raise ValueError("fig4 requires a calibration/parity input")
    width, height = 760.0, 660.0
    svg, placer = figure_frame(FIGURE_TITLES["fig4"],
                               "Predicted vs measured decode speedup on held-out shapes",
                               width, height)
    box = Box(112.0, 104.0, 480.0, 440.0)
    values = [point["actual"] for entry in parity["series"].values() for point in entry["points"]]
    values += [point["predicted"] for entry in parity["series"].values()
               for point in entry["points"]]
    low = min(min(values) * 0.9, 0.9)
    high = max(values) * 1.08
    axes = Axes(svg, placer, box, xlim=(low, high), ylim=(low, high),
                xlabel="measured speedup", ylabel="predicted speedup",
                title="", y_tick_digits=1)
    axes.line([(low, low), (high, high)], MUTED, width=1.3, dash="5 4")
    for factor in (1.1, 0.9):
        axes.line([(low, low * factor), (high, high * factor)], "#b6bfcd", width=0.9,
                  dash="2 3")
    for index, (name, entry) in enumerate(sorted(parity["series"].items())):
        color = SERIES[index % len(SERIES)]
        for point in entry["points"]:
            px, py = axes.px(point["actual"]), axes.py(point["predicted"])
            svg.marker("circle", px, py, 7.0, PANEL)
            svg.marker("circle", px, py, 5.0, color)
        summary = (f"{name}: n={entry['n']}, MAPE {entry['mape'] * 100:.1f}%, "
                   f"dir-err {entry['direction_error_rate'] * 100:.0f}%")
        axes.annotate(box.x + 12.0, box.y + 18.0 + index * 20.0, summary, size=10.0,
                      anchor="start", fill=color, prefer="auto")
        if entry.get("mean_misfire_overhead_ms"):
            axes.annotate(box.x + 12.0, box.y + 18.0 + (index + 0.7) * 20.0,
                          f"misfire cost {entry['mean_misfire_overhead_ms']:.1f} ms",
                          size=9.5, anchor="start", fill=MUTED)
    svg.text(box.x + box.w - 8.0, box.bottom - 12.0, "+/-10% band", size=9.5,
             fill=MUTED, anchor="end")
    figure_caption(svg, f"Source: {parity.get('path') or 'calibration input'}  |  "
                        f"{parity['n_total']} held-out points  |  " + DPI_NOTE,
                   width, height)
    if placer_out is not None:
        placer_out["text_collisions"] = placer.collisions
    return svg.to_svg()


# ---------------------------------------------------------------------------
# Renderer: Fig 5 (optional)
# ---------------------------------------------------------------------------


def render_fig5(data: Dict[str, Any], placer_out: Optional[Dict[str, Any]] = None) -> str:
    serving = data.get("serving")
    if not serving:
        raise ValueError("fig5 requires a serving_replay result")
    points = serving["points"]
    has_ttft = any(point.get("ttft_p95_ms") is not None for point in points)
    width = 1040.0 if has_ttft else 720.0
    height = 620.0
    svg, placer = figure_frame(
        FIGURE_TITLES["fig5"],
        "Goodput against tail latency for the replayed mixed arrival stream",
        width, height)
    panels = [(Box(96.0, 104.0, 400.0, 430.0), "e2e_p95_ms", "E2E P95 (ms)")]
    if has_ttft:
        panels.append((Box(600.0, 104.0, 400.0, 430.0), "ttft_p95_ms", "TTFT P95 (ms)"))
    goodputs = [point["goodput_tok_s"] for point in points]
    for box, key, xlabel in panels:
        available = [point[key] for point in points if point.get(key) is not None]
        if not available:
            continue
        axes = Axes(svg, placer, box, xlim=(min(available) * 0.85, max(available) * 1.15),
                    ylim=(min(goodputs) * 0.85, max(goodputs) * 1.15),
                    xlabel=xlabel, ylabel="goodput (tok/s)", y_tick_digits=0)
        frontier = sorted(serving["frontier"], key=lambda point: point[key]
                          if point.get(key) is not None else math.inf)
        frontier_points = [(point[key], point["goodput_tok_s"]) for point in frontier
                           if point.get(key) is not None]
        if len(frontier_points) >= 2:
            axes.line(frontier_points, C_SLATE, width=1.4, dash="5 4")
        for point in points:
            value = point.get(key)
            if value is None:
                continue
            color = C_GREEN if point["ours"] else C_BLUE
            shape = "star" if point["ours"] else "circle"
            px, py = axes.px(value), axes.py(point["goodput_tok_s"])
            svg.marker(shape, px, py, 12.0 if point["ours"] else 8.5, color)
            axes.annotate(px, py - (19.0 if point["ours"] else 14.0), point["policy"],
                          size=9.5, prefer="above",
                          fill=color, weight="bold" if point["ours"] else "normal")
        legend_items = [
            {"label": "Delayed Speculation Gate (ours)", "color": C_GREEN,
             "style": "line", "marker": "star"},
            {"label": "baseline policy", "color": C_BLUE, "style": "line",
             "marker": "circle"},
        ]
        if len(frontier_points) >= 2:
            legend_items.append({"label": "Pareto front", "color": C_SLATE,
                                 "style": "line", "dash": "5 4"})
        draw_legend(svg, placer, box.x + 10.0, box.y + 8.0, legend_items, size=9.5)
    figure_caption(svg, f"Source: {serving.get('path') or 'serving replay input'}  |  "
                        f"{serving['n']} policies  |  " + DPI_NOTE, width, height)
    if placer_out is not None:
        placer_out["text_collisions"] = placer.collisions
    return svg.to_svg()


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def _renderer_available() -> Optional[str]:
    if shutil.which("rsvg-convert"):
        return "rsvg-convert"
    if shutil.which("inkscape"):
        return "inkscape"
    try:  # pragma: no cover - environment dependent
        import cairosvg  # noqa: F401
        return "cairosvg"
    except Exception:
        return None


def export_copies(svg_path: Path, renderer: Optional[str]) -> Dict[str, str]:
    """Best-effort PDF/PNG export; never fails the run."""
    status: Dict[str, str] = {}
    for suffix, extra in ((".png", ["--export-type=png"]), (".pdf", [])):
        target = svg_path.with_suffix(suffix)
        if not renderer:
            status[suffix] = "skipped_no_renderer"
            continue
        try:
            if renderer == "rsvg-convert":
                command = (["rsvg-convert", "-f", suffix.lstrip("."), "-o", str(target),
                            str(svg_path)])
            elif renderer == "inkscape":
                command = (["inkscape", str(svg_path), f"--export-filename={target}"]
                           + (["--export-type=png"] if suffix == ".png" else []))
            else:  # pragma: no cover - cairosvg not installed here
                import cairosvg  # type: ignore

                if suffix == ".png":
                    cairosvg.svg2png(url=str(svg_path), write_to=str(target))
                else:
                    cairosvg.svg2pdf(url=str(svg_path), write_to=str(target))
                status[suffix] = "written"
                continue
            completed = subprocess.run(command, capture_output=True, timeout=120)
            status[suffix] = "written" if completed.returncode == 0 and target.exists() \
                else "failed"
        except Exception:
            status[suffix] = "failed"
    return status


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def collect_inputs(root: Path) -> Dict[str, Any]:
    paper = root / PAPER_DIR
    archive_path = paper / "archive_audit.json"
    stage1_path = paper / "stage1_l4_results.json"
    archive_payload = load_json(archive_path)
    stage1_payload = load_json(stage1_path)
    optional = discover_optional_inputs(root)
    if isinstance(archive_payload, dict):
        archive_payload = dict(archive_payload)
        archive_payload["_path"] = _display(archive_path, root)
    else:
        archive_payload = None
    if not isinstance(stage1_payload, dict):
        stage1_payload = None
    return {
        "archive": {"path": archive_path, "payload": archive_payload},
        "stage1": {"path": stage1_path, "payload": stage1_payload},
        "hardware": discover_hardware(root),
        "optional": optional,
    }


def analyze(inputs: Dict[str, Any], root: Path = REPO_ROOT) -> Dict[str, Any]:
    archive = analyze_archive(inputs["archive"]["payload"])
    engine = analyze_engine_axis(inputs["stage1"]["payload"])
    hardware = analyze_hardware(inputs["hardware"])
    knee = analyze_batch_knee(inputs["stage1"]["payload"])
    sweep = analyze_gamma_sweep(inputs["stage1"]["payload"])
    parity = None
    parity_path: Optional[Path] = None
    for candidate in inputs["optional"]["calibration"]:
        parity = analyze_parity(load_json(candidate), candidate, root)
        if parity is not None:
            parity_path = candidate
            break
    serving = None
    serving_path: Optional[Path] = None
    for candidate in inputs["optional"]["serving"]:
        serving = analyze_serving(load_json(candidate), candidate, root)
        if serving is not None:
            serving_path = candidate
            break
    return {
        "archive": archive,
        "engine_axis": engine,
        "hardware": hardware,
        "batch_knee": knee,
        "gamma_sweep": sweep,
        "parity": parity,
        "parity_path": parity_path,
        "serving": serving,
        "serving_path": serving_path,
        "paths": {
            "archive_audit": _display(inputs["archive"]["path"], root),
            "stage1_l4_results": _display(inputs["stage1"]["path"], root),
            "hardware": {key: entry["path"] for key, entry in inputs["hardware"].items()},
            "optional_calibration": [_display(path, root)
                                     for path in inputs["optional"]["calibration"]],
            "optional_serving": [_display(path, root)
                                 for path in inputs["optional"]["serving"]],
        },
    }


_TASKS = (
    ("fig1", render_fig1, ("archive", "engine_axis")),
    ("fig2", render_fig2, ("hardware",)),
    ("fig3", render_fig3, ("batch_knee", "gamma_sweep")),
    ("fig4", render_fig4, ("parity",)),
    ("fig5", render_fig5, ("serving",)),
)


def _key_values(figure: str, data: Dict[str, Any]) -> Dict[str, Any]:
    if figure == "fig1":
        archive = data.get("archive") or {}
        engine = data.get("engine_axis") or {}
        tasks = archive.get("tasks") or {}
        return {
            "naive_relative_error": {key: entry.get("relative_error")
                                     for key, entry in tasks.items()},
            "naive_yield": {key: entry.get("naive_yield") for key, entry in tasks.items()},
            "measured_yield": {key: entry.get("measured_yield")
                               for key, entry in tasks.items()},
            "nq_goodput_inflation": (tasks.get("nq_open") or {}).get("goodput_inflation"),
            "engine_speedup": {
                engine_name: {task: entry.get("speedup") for task, entry in per_task.items()}
                for engine_name, per_task in (engine.get("series") or {}).items()},
        }
    if figure == "fig2":
        hardware = data.get("hardware") or {}
        return {
            "bandwidth_GB_s": {
                key: entry["bandwidth"]["effective_rw_GB_s"]
                for key, entry in (hardware.get("devices") or {}).items()},
            "lm_head_share": {
                key: {name: model.get("lm_head_share")
                      for name, model in entry["models"].items()}
                for key, entry in (hardware.get("devices") or {}).items()},
            "F_eff_max_tflops": {
                key: {name: max(model["F_eff_tflops"])
                      for name, model in entry["models"].items()}
                for key, entry in (hardware.get("devices") or {}).items()},
        }
    if figure == "fig3":
        knee = data.get("batch_knee") or {}
        sweep = data.get("gamma_sweep") or {}
        return {
            "b_crit": knee.get("b_crit"),
            "b_crit_method": knee.get("b_crit_method"),
            "curves": {
                model_key: {task: [[row["gamma"], row.get("speedup")]
                                   for row in rows]
                            for task, rows in entry["tasks"].items()}
                for model_key, entry in (sweep.get("models") or {}).items()},
            "spec_vs_ar_speedup": {kind: [[batch, ratio] for batch, ratio in points]
                                   for kind, points in (knee.get("spec_vs_ar_speedup") or {}).items()},
            "best": {key: entry.get("best") for key, entry in (sweep.get("best") or {}).items()},
        }
    if figure == "fig4":
        parity = data.get("parity") or {}
        return {
            "n_total": parity.get("n_total"),
            "mape": {name: entry.get("mape") for name, entry in (parity.get("series") or {}).items()},
            "direction_error_rate": {name: entry.get("direction_error_rate")
                                     for name, entry in (parity.get("series") or {}).items()},
        }
    serving = data.get("serving") or {}
    return {
        "n": serving.get("n"),
        "policies": [point.get("policy") for point in serving.get("points") or []],
        "frontier": [point.get("policy") for point in serving.get("frontier") or []],
    }


def build(root: Path = REPO_ROOT, out_dir: Optional[Path] = None,
          export: bool = True) -> Dict[str, Any]:
    """Render every figure that has its inputs; never raises for missing optional data."""
    root = Path(root).resolve()
    out_path = Path(out_dir) if out_dir is not None else root / DEFAULT_OUT_DIR
    if not out_path.is_absolute():
        out_path = root / out_path
    out_path.mkdir(parents=True, exist_ok=True)
    inputs = collect_inputs(root)
    data = analyze(inputs)
    renderer = _renderer_available() if export else None
    entries: List[Dict[str, Any]] = []
    for figure, renderer_fn, requirements in _TASKS:
        missing = [requirement for requirement in requirements if not data.get(requirement)]
        if figure in {"fig4", "fig5"}:
            optional_key = "calibration" if figure == "fig4" else "serving"
            candidates = inputs["optional"][optional_key]
            entry: Dict[str, Any] = {
                "figure": figure,
                "title": FIGURE_TITLES[figure],
                "file": None,
                "status": None,
                "missing_inputs": [],
                "searched": [_display(path, root) for path in candidates],
                "layout": {},
            }
            if missing:
                entry["status"] = ("skipped_missing_input" if not candidates
                                  else "skipped_no_usable_rows")
                entry["missing_inputs"] = [f"{optional_key}: no numeric rows found"]
                if not candidates:
                    entry["missing_inputs"] = [
                        f"{PAPER_DIR}/{name}" for name in
                        (_CALIBRATION_PATTERNS if figure == "fig4" else _SERVING_PATTERNS)[:3]]
                entries.append(entry)
                continue
        else:
            entry = {"figure": figure, "title": FIGURE_TITLES[figure], "file": None,
                     "status": None, "missing_inputs": [],
                     "layout": {},
                     "key_values": _key_values(figure, data)}
            if missing:
                entry["status"] = "skipped_missing_input"
                entry["missing_inputs"] = [str(item) for item in missing]
                entries.append(entry)
                continue
        layout: Dict[str, Any] = {}
        try:
            svg = renderer_fn(data, layout)
        except ValueError as error:  # pragma: no cover - defensive
            entry["status"] = "skipped_missing_input"
            entry["missing_inputs"] = [str(error)]
            entries.append(entry)
            continue
        name = FIGURE_FILES[figure]
        target = out_path / name
        target.write_text(svg)
        entry["file"] = str(target.relative_to(root)) if target.is_relative_to(root) \
            else str(target)
        entry["bytes"] = target.stat().st_size
        entry["status"] = "rendered"
        entry["layout"] = {
            "text_collisions": layout.get("text_collisions", 0),
            "width": float(svg.split('width="', 1)[1].split('"', 1)[0]),
        }
        entry["exports"] = export_copies(target, renderer) if export else {}
        entry["key_values"] = _key_values(figure, data)
        entries.append(entry)
    manifest = {
        "schema": SCHEMA,
        "generated_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "root": str(root),
        "out_dir": str(out_path),
        "renderer": renderer or "none (pure-stdlib SVG)",
        "inputs": data["paths"],
        "figures": entries,
        "counts": {
            "rendered": sum(1 for entry in entries if entry["status"] == "rendered"),
            "skipped_missing_input": sum(
                1 for entry in entries if entry["status"] == "skipped_missing_input"),
            "skipped_no_usable_rows": sum(
                1 for entry in entries if entry["status"] == "skipped_no_usable_rows"),
        },
    }
    (out_path / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=False)
                                          + "\n")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render the paper figures (Fig 1-Fig 5) from results/v2_paper/*.json")
    parser.add_argument("--root", default=str(REPO_ROOT), help="repository root")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR),
                        help="output directory for the SVG files")
    parser.add_argument("--json", action="store_true", help="print the manifest")
    parser.add_argument("--no-export", action="store_true",
                        help="skip the optional PDF/PNG export even if a renderer exists")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir)
    manifest = build(root, out_dir, export=not args.no_export)
    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        for entry in manifest["figures"]:
            if entry["status"] == "rendered":
                print(f"[fig] {entry['figure']}: {entry['file']} "
                      f"({entry.get('bytes', 0)} bytes, "
                      f"text collisions={entry['layout'].get('text_collisions')})")
            else:
                detail = ", ".join(entry.get("missing_inputs") or []) or "-"
                print(f"[fig] {entry['figure']}: {entry['status']} ({detail})")
        print(f"[fig] manifest: {manifest['out_dir']}/{MANIFEST_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
