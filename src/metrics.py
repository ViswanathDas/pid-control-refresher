"""
Step Response Metrics
======================
Standard measures for evaluating closed-loop step response quality.
These are the numbers interviewers ask about and that appear on spec sheets.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class StepMetrics:
    """Standard step response performance indicators."""
    rise_time_ms: float          # 10%→90% of final value [ms]
    settling_time_ms: float      # time to enter and stay within ±2% band [ms]
    overshoot_pct: float         # peak overshoot as % of step size
    steady_state_error: float    # final position error [same units as y]
    peak_control_effort: float   # max |u| during transient


def compute_step_metrics(
    t: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    r_final: float,
    step_start_idx: int,
    settle_band_pct: float = 2.0,
) -> StepMetrics:
    """
    Compute step response metrics from simulation arrays.

    Parameters
    ----------
    t              : time array [s]
    y              : output (position) array
    u              : control input array
    r_final        : final reference value
    step_start_idx : index where step is applied
    settle_band_pct: settling band as % of step size (default 2%)
    """
    dt = t[1] - t[0]
    y_step = y[step_start_idx:]
    u_step = u[step_start_idx:]
    t_step = t[step_start_idx:]

    band = settle_band_pct / 100.0 * abs(r_final)

    # ── Rise time: 10% → 90% ─────────────────────────────────────────────────
    # Use abs() so the thresholds work correctly for both positive and
    # negative steps (e.g. r_final = -0.05 would otherwise flip comparisons).
    rise_time = float('inf')
    t10 = t90 = None
    sign = 1.0 if r_final >= 0 else -1.0
    for i, val in enumerate(y_step):
        if t10 is None and sign * val >= 0.10 * abs(r_final):
            t10 = t_step[i]
        if t90 is None and sign * val >= 0.90 * abs(r_final):
            t90 = t_step[i]
            break
    if t10 is not None and t90 is not None:
        rise_time = (t90 - t10) * 1000.0

    # ── Settling time: last time y exits ±band ────────────────────────────────
    settling_time = float('inf')
    settled_idx = None
    for i in range(len(y_step) - 1, -1, -1):
        if abs(y_step[i] - r_final) > band:
            settled_idx = i + 1
            break
    if settled_idx is not None and settled_idx < len(t_step):
        settling_time = (t_step[settled_idx] - t_step[0]) * 1000.0
    elif settled_idx is None:
        settling_time = 0.0  # settled immediately (P controller on an integrating plant, etc.)

    # ── Overshoot ─────────────────────────────────────────────────────────────
    peak = np.max(y_step)
    overshoot = 100.0 * (peak - r_final) / abs(r_final) if r_final != 0 else 0.0
    overshoot = max(overshoot, 0.0)

    # ── Steady-state error (last 10% of simulation) ───────────────────────────
    ss_window = y_step[int(0.9 * len(y_step)):]
    sse = float(abs(r_final - np.mean(ss_window)))

    # ── Peak control effort ───────────────────────────────────────────────────
    peak_u = float(np.max(np.abs(u_step)))

    return StepMetrics(
        rise_time_ms=rise_time,
        settling_time_ms=settling_time,
        overshoot_pct=overshoot,
        steady_state_error=sse,
        peak_control_effort=peak_u,
    )


def print_metrics_table(results: dict):
    """Pretty-print a comparison table of StepMetrics for multiple controllers."""
    print(f"\n  {'Controller':<14} | {'Rise [ms]':>9} | {'Settle [ms]':>11} | {'OS [%]':>7} | {'SS error':>10} | {'Peak u':>8}")
    print(f"  {'-'*14}-+-{'-'*9}-+-{'-'*11}-+-{'-'*7}-+-{'-'*10}-+-{'-'*8}")
    for name, m in results.items():
        rt  = f"{m.rise_time_ms:.2f}" if m.rise_time_ms < 1e8 else "∞"
        st  = f"{m.settling_time_ms:.2f}" if m.settling_time_ms < 1e8 else "∞"
        oss = f"{m.overshoot_pct:.1f}"
        sse = f"{m.steady_state_error:.2e}"
        pu  = f"{m.peak_control_effort:.2f}"
        print(f"  {name:<14} | {rt:>9} | {st:>11} | {oss:>7} | {sse:>10} | {pu:>8}")
    print()
