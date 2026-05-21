"""
PID Controller — Discrete Implementation
=========================================
A clean, interview-ready PID implementation with:
  - Proportional (P), Integral (I), Derivative (D) terms
  - Anti-windup: integrator clamping
  - Derivative on measurement (avoids derivative kick on setpoint changes)
  - First-order low-pass filter on derivative term
  - Configurable: run as P-only, PI, PD, or full PID by zeroing gains

Why discrete?
  Real controllers run on microcontrollers or PLCs at fixed sample rates.
  The continuous-time design is a starting point; the discrete implementation
  is what actually runs. Forward Euler is the simplest; Tustin (bilinear)
  is more accurate for high-frequency controllers.

References:
  Åström & Hägglund, "PID Controllers: Theory, Design and Tuning" (2nd ed.)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PIDGains:
    """
    PID gain set with derivative filter coefficient.

    Kp, Ki, Kd are the standard proportional, integral, derivative gains.
    N is the derivative filter coefficient (N=0 → no filter, N=100 → moderate).
    u_min, u_max: output saturation limits (set large to disable).
    """
    Kp: float = 1.0
    Ki: float = 0.0
    Kd: float = 0.0
    N: float = 100.0       # derivative filter: f_filter = N * f_sample / (2π)
    u_min: float = -1e9
    u_max: float =  1e9


class DiscretePID:
    """
    Discrete-time PID controller.

    Usage:
        gains = PIDGains(Kp=10.0, Ki=50.0, Kd=0.1)
        pid = DiscretePID(gains, dt=0.001)
        u = pid.compute(setpoint, measurement)
    """

    def __init__(self, gains: PIDGains, dt: float):
        self.g  = gains
        self.dt = dt
        self._int_err = 0.0      # integrator state
        self._d_state = 0.0      # derivative filter state
        self._y_prev  = None     # previous measurement (for derivative on measurement)

    def compute(self, r: float, y: float) -> float:
        """
        Compute control output u = Kp*e + Ki*∫e dt + Kd*(d/dt)(-y)

        Parameters
        ----------
        r : setpoint (reference)
        y : process variable (measurement)

        Returns
        -------
        u : control output (clipped to [u_min, u_max])
        """
        e = r - y
        dt = self.dt

        # ── Proportional ──────────────────────────────────────────────────────
        P = self.g.Kp * e

        # ── Integral (with anti-windup clamping) ──────────────────────────────
        self._int_err += e * dt
        I = self.g.Ki * self._int_err

        # ── Derivative on measurement (avoids kick on setpoint step) ─────────
        if self._y_prev is None:
            self._y_prev = y

        dy = (y - self._y_prev) / dt
        self._y_prev = y

        # First-order filter:  D_filtered = N*(Kd*(-dy)) / (1 + N*dt)
        # The filter coefficient alpha blends the raw derivative and the
        # previous filtered value to reduce high-frequency noise amplification.
        if self.g.N > 0:
            alpha = self.g.N * dt / (1.0 + self.g.N * dt)
            self._d_state = (1.0 - alpha) * self._d_state + alpha * (-self.g.Kd * dy)
        else:
            self._d_state = -self.g.Kd * dy
        D = self._d_state

        # ── Sum and saturate ──────────────────────────────────────────────────
        u_raw = P + I + D
        u = float(np.clip(u_raw, self.g.u_min, self.g.u_max))

        # Anti-windup: clamp integrator if output is saturated.
        # Use tolerance comparison instead of exact equality — np.clip can
        # return a value that is numerically identical to u_raw due to
        # floating-point rounding, which would silently skip the undo step.
        if abs(u - u_raw) > 1e-12:
            self._int_err -= e * dt   # undo last integration step

        return u

    def reset(self):
        """Reset controller state (use between simulation runs)."""
        self._int_err = 0.0
        self._d_state = 0.0
        self._y_prev  = None


# ── Tuning helpers ─────────────────────────────────────────────────────────────

def tune_p(omega_n: float, m: float) -> PIDGains:
    """Pure P controller — gain set to achieve ~omega_n bandwidth."""
    return PIDGains(Kp=m * omega_n**2, Ki=0.0, Kd=0.0)


def tune_pi(omega_n: float, m: float, c: float, k: float) -> PIDGains:
    """
    PI controller designed using pole-zero cancellation of the plant pole.
    Places the closed-loop bandwidth at omega_n.
    """
    Kp = m * omega_n**2 - k
    Ki = c * omega_n**2 / 2
    return PIDGains(Kp=max(Kp, 0.1), Ki=max(Ki, 0.0), Kd=0.0)


def tune_pid_bandwidth(omega_c: float, m: float, c: float, k: float,
                        phase_margin_deg: float = 60.0) -> PIDGains:
    """
    PID designed for target crossover frequency omega_c [rad/s].
    Uses a simple frequency-domain approach:
      Kp from plant inertia,  Kd for phase lead,  Ki for steady-state.

    Parameters
    ----------
    omega_c : target crossover frequency [rad/s]
    m, c, k : plant parameters (mass, damping, stiffness)
    phase_margin_deg : desired phase margin (45-70° is typical)
    """
    Kp = m * omega_c**2 - k
    # Note: omega_c cancels in the Kd expression (m * omega_c * tan(...) / omega_c
    # simplifies to m * tan(...)), giving a gain that depends only on mass and
    # desired phase margin — not on crossover frequency. This is intentional:
    # the derivative term sets damping, not bandwidth.
    Kd = m * np.tan(np.deg2rad(phase_margin_deg - 45.0))
    Kd = max(Kd, 0.5 * c)
    Ki = omega_c * Kp / 10.0   # integral crossover ≈ ωc / 10
    return PIDGains(Kp=max(Kp, 1.0), Ki=max(Ki, 0.0), Kd=max(Kd, 0.0), N=50.0)


def tune_ziegler_nichols(Ku: float, Tu: float, controller: str = 'PID') -> PIDGains:
    """
    Ziegler-Nichols tuning from ultimate gain Ku and ultimate period Tu.

    This is a classical empirical method — gives a reasonable starting point
    but often produces too much overshoot. Iterative manual tuning follows.

    controller : 'P', 'PI', or 'PID'
    """
    if controller == 'P':
        return PIDGains(Kp=0.5 * Ku, Ki=0.0, Kd=0.0)
    elif controller == 'PI':
        return PIDGains(Kp=0.45 * Ku, Ki=0.54 * Ku / Tu, Kd=0.0)
    else:  # PID
        return PIDGains(
            Kp=0.60 * Ku,
            Ki=1.20 * Ku / Tu,
            Kd=0.075 * Ku * Tu,
        )
