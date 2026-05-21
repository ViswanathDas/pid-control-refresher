"""
Physical System Models
======================
Mass-spring-damper and DC motor models used throughout the PID refresher.

Both are second-order systems — the workhorse of classical control theory.
Understanding their behaviour (natural frequency, damping ratio, step response)
is foundational for any control engineering role.
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple
from scipy.linalg import expm


# ── Mass-Spring-Damper ─────────────────────────────────────────────────────────

@dataclass
class MSDParams:
    """
    1-DOF mass-spring-damper:   m*x'' + c*x' + k*x = F(t)

    Chosen values represent a small mechanical positioning stage or
    vibration isolation platform — common in precision equipment.
    """
    m: float = 1.0      # mass [kg]
    c: float = 2.0      # viscous damping [N·s/m]
    k: float = 100.0    # spring stiffness [N/m]
    x0: float = 0.0     # initial position [m]
    v0: float = 0.0     # initial velocity [m/s]


def msd_natural_frequency(p: MSDParams) -> float:
    """Undamped natural frequency ωn [rad/s]."""
    return np.sqrt(p.k / p.m)


def msd_damping_ratio(p: MSDParams) -> float:
    """Damping ratio ζ = c / (2√(mk))."""
    return p.c / (2.0 * np.sqrt(p.m * p.k))


def msd_state_space(p: MSDParams) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Continuous-time state-space: x_state = [position, velocity]
        x' = A*x + B*u
        y  = C*x + D*u
    """
    A = np.array([[0.0,       1.0    ],
                  [-p.k/p.m, -p.c/p.m]])
    B = np.array([[0.0],
                  [1.0/p.m]])
    C = np.array([[1.0, 0.0]])   # output = position
    D = np.array([[0.0]])
    return A, B, C, D


def msd_discretise(p: MSDParams, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Zero-order hold (ZOH) discretisation of the MSD state-space.
    Returns (Phi, Gamma) such that:  x[k+1] = Phi*x[k] + Gamma*u[k]
    """
    A, B, C, D = msd_state_space(p)
    n = A.shape[0]
    M = np.block([[A * dt, B * dt],
                  [np.zeros((1, n)), np.zeros((1, 1))]])
    eM = expm(M)
    Phi   = eM[:n, :n]
    Gamma = eM[:n, n:]
    return Phi, Gamma


def msd_simulate_open_loop(p: MSDParams, t: np.ndarray, u: np.ndarray) -> np.ndarray:
    """
    Open-loop simulation: apply input force u(t), record position.
    u can be a constant, step, or any array matching t.

    Returns position array [m].
    """
    dt = t[1] - t[0]
    Phi, Gamma = msd_discretise(p, dt)
    C = np.array([1.0, 0.0])

    x = np.array([p.x0, p.v0])
    pos = np.zeros(len(t))
    u_arr = np.atleast_1d(u) * np.ones(len(t))  # broadcast scalar

    for k in range(len(t)):
        pos[k] = float(C @ x)
        x = Phi @ x + Gamma.flatten() * u_arr[k]

    return pos


# ── DC Motor ───────────────────────────────────────────────────────────────────

@dataclass
class DCMotorParams:
    """
    DC motor (velocity control):  J*ω' + b*ω = K_t * i,  V = R*i + K_e*ω
    Reduced to a first-order model in angular velocity:
        τ*ω' + ω = K_m * V
    where τ = J*R / (b*R + K_t*K_e),  K_m = K_t / (b*R + K_t*K_e)
    """
    J: float = 0.01     # rotor inertia [kg·m²]
    b: float = 0.1      # viscous friction [N·m·s/rad]
    Kt: float = 0.01    # torque constant [N·m/A]
    Ke: float = 0.01    # back-EMF constant [V·s/rad]
    R: float = 1.0      # armature resistance [Ω]
    omega0: float = 0.0 # initial angular velocity [rad/s]

    @property
    def tau(self):
        denom = self.b * self.R + self.Kt * self.Ke
        if abs(denom) < 1e-15:
            raise ValueError(
                "DC motor time constant is undefined (b*R + Kt*Ke ≈ 0). "
                "Check motor parameters."
            )
        return self.J * self.R / denom

    @property
    def Km(self):
        denom = self.b * self.R + self.Kt * self.Ke
        if abs(denom) < 1e-15:
            raise ValueError(
                "DC motor gain Km is undefined (b*R + Kt*Ke ≈ 0). "
                "Check motor parameters."
            )
        return self.Kt / denom


def motor_simulate_open_loop(p: DCMotorParams, t: np.ndarray, V: np.ndarray) -> np.ndarray:
    """First-order Euler simulation of DC motor angular velocity."""
    dt = t[1] - t[0]
    omega = np.zeros(len(t))
    w = p.omega0
    for k in range(len(t)):
        omega[k] = w
        dw = (-w + p.Km * V[k]) / p.tau
        w += dw * dt
    return omega
