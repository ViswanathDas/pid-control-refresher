"""
DC Motor Position Control -- Plant Model
=========================================
Armature-controlled DC motor with a coupled load.

Physics (3 coupled ODEs):
  Electrical:   L * di/dt  = V - R*i - Ke*omega
  Mechanical:   J * dw/dt  = Kt*i - b*omega - T_load
  Kinematic:    dtheta/dt  = omega

State vector:   x = [i, omega, theta]    (current, angular velocity, position)
Input:          u = V                    (armature voltage [V])
Disturbance:    d = T_load               (load torque on shaft [N*m])
Output:         y = theta                (angular position [rad])

Physical motivation
-------------------
The back-EMF term (Ke*omega) in the electrical equation creates an algebraic
coupling between the electrical and mechanical subsystems.  At steady state
with constant omega, the voltage needed to maintain that speed is R*i + Ke*omega.
This coupling is what makes the full system 3rd-order even though each subsystem
alone would be 1st or 2nd order.

Chosen parameters represent a small servo motor (e.g. Maxon RE-25, Faulhaber 2232):
  R  = 2.0  Ohm       armature resistance
  L  = 5e-3 H         armature inductance
  Kt = 0.05 N*m/A     torque constant  (= Ke in SI)
  Ke = 0.05 V*s/rad   back-EMF constant
  J  = 8e-5 kg*m^2    rotor + load inertia
  b  = 5e-4 N*m*s/rad viscous friction

At 12 V, no-load speed ~ (V/Ke - R*b/(Kt*Ke)) / 1 ~ 220 rad/s (~ 2100 rpm).
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple
from scipy.linalg import expm


# ── Parameters ─────────────────────────────────────────────────────────────────

@dataclass
class DCMotorParams:
    """
    Physical parameters for an armature-controlled DC servo motor.

    All values representative of a small servo motor driving a light load
    (robot joint, valve actuator, conveyor drive, camera gimbal).
    """
    # Electrical
    R: float  = 2.0       # armature resistance [Ohm]
    L: float  = 5e-3      # armature inductance [H]

    # Electro-mechanical coupling
    Kt: float = 0.05      # torque constant [N*m/A]   (motor torque = Kt * i)
    Ke: float = 0.05      # back-EMF constant [V*s/rad] (V_back = Ke * omega)

    # Mechanical
    J: float  = 8e-5      # total inertia [kg*m^2]  (rotor + reflected load)
    b: float  = 5e-4      # viscous damping [N*m*s/rad]

    # Actuator limits
    V_max: float = 12.0   # supply voltage [V]
    V_min: float = -12.0

    # Encoder / sensor
    encoder_ppr: int   = 1000      # pulses per revolution (position quantisation)
    sensor_noise_std: float = 5e-4 # position noise std [rad]  (~0.03 deg)

    # Initial conditions
    i0:     float = 0.0   # initial armature current [A]
    omega0: float = 0.0   # initial angular velocity [rad/s]
    theta0: float = 0.0   # initial position [rad]


# ── Derived quantities ─────────────────────────────────────────────────────────

def motor_time_constants(p: DCMotorParams) -> Tuple[float, float]:
    """
    Return the two dominant time constants:
      tau_e  = L/R           electrical time constant [s]
      tau_m  = J*R / (b*R + Kt*Ke)  mechanical time constant [s]

    For a well-designed servo motor: tau_e << tau_m (electrical is fast).
    """
    tau_e = p.L / p.R
    tau_m = p.J * p.R / (p.b * p.R + p.Kt * p.Ke)
    return tau_e, tau_m


def motor_no_load_speed(p: DCMotorParams) -> float:
    """No-load steady-state speed at V = V_max [rad/s]."""
    return p.V_max / p.Ke - p.R * p.b / (p.Kt * p.Ke)


def motor_stall_torque(p: DCMotorParams) -> float:
    """Stall torque at V = V_max [N*m]."""
    return p.Kt * p.V_max / p.R


# ── State-space ────────────────────────────────────────────────────────────────

def motor_state_space(p: DCMotorParams) -> Tuple[np.ndarray, np.ndarray,
                                                  np.ndarray, np.ndarray,
                                                  np.ndarray]:
    """
    Continuous-time state-space matrices.

    State:   x = [i, omega, theta]   (current [A], velocity [rad/s], position [rad])
    Input:   u = V                   (armature voltage [V])
    Disturbance: d = T_load          (load torque [N*m])
    Output:  y = theta               (position [rad])

    x_dot = A*x + B*u + E*d
    y     = C*x + D*u

    From the ODEs:
      di/dt    = (-R/L)*i + (-Ke/L)*omega + (1/L)*V
      domega/dt= (Kt/J)*i + (-b/J)*omega  + (-1/J)*T_load
      dtheta/dt= omega
    """
    A = np.array([
        [-p.R/p.L,   -p.Ke/p.L,  0.0   ],
        [ p.Kt/p.J,  -p.b/p.J,   0.0   ],
        [ 0.0,        1.0,        0.0   ],
    ])

    B = np.array([
        [1.0/p.L ],
        [0.0     ],
        [0.0     ],
    ])

    # Disturbance input matrix (load torque enters mechanical equation)
    E = np.array([
        [ 0.0      ],
        [-1.0/p.J  ],
        [ 0.0      ],
    ])

    C = np.array([[0.0, 0.0, 1.0]])   # output = theta
    D = np.zeros((1, 1))

    return A, B, C, D, E


def motor_discretise(p: DCMotorParams, dt: float) -> Tuple[np.ndarray, np.ndarray,
                                                             np.ndarray]:
    """
    Zero-order hold (ZOH) discretisation.

    Returns (Phi, Gamma_u, Gamma_d) such that:
      x[k+1] = Phi * x[k] + Gamma_u * u[k] + Gamma_d * d[k]
    """
    A, B, C, D, E = motor_state_space(p)
    n  = A.shape[0]
    nu = B.shape[1]   # 1 (voltage)
    nd = E.shape[1]   # 1 (load torque)

    # Stack [A | B | E] into augmented matrix for simultaneous ZOH
    BD  = np.hstack([B, E])
    M   = np.zeros((n + nu + nd, n + nu + nd))
    M[:n, :n]  = A
    M[:n, n:n+nu] = B
    M[:n, n+nu:]  = E

    eM       = expm(M * dt)
    Phi      = eM[:n, :n]
    Gamma_u  = eM[:n, n:n+nu]
    Gamma_d  = eM[:n, n+nu:]

    return Phi, Gamma_u, Gamma_d


# ── Cascade velocity controller ────────────────────────────────────────────────

def velocity_loop_gains(p: DCMotorParams, bandwidth_hz: float = 50.0) -> Tuple[float, float]:
    """
    Design inner velocity PI gains using loop-shaping on the velocity plant.

    The velocity plant (theta dot = omega) with armature dynamics reduced
    (assuming tau_e << tau_m, i.e. L/R << J*R/(b*R+Kt*Ke)) is approximately:

        G_v(s) = Km / (tau_m * s + 1)

    where Km = Kt / (b*R + Kt*Ke),  tau_m = J*R / (b*R + Kt*Ke).

    PI tuning via Internal Model Control (IMC):
        Kp_v = tau_m / (Km * tau_c),    tau_c = 1 / (2*pi*bandwidth_hz)
        Ki_v = Kp_v / tau_m             (integral time = mechanical TC)
    """
    Km   = p.Kt / (p.b * p.R + p.Kt * p.Ke)
    tau_m = p.J * p.R  / (p.b * p.R + p.Kt * p.Ke)
    tau_c = 1.0 / (2.0 * np.pi * bandwidth_hz)

    Kp_v = tau_m / (Km * tau_c)
    Ki_v = Kp_v  / tau_m
    return Kp_v, Ki_v


def position_loop_gain(inner_bandwidth_hz: float, outer_bandwidth_hz: float) -> float:
    """
    Outer position P gain given the inner velocity loop bandwidth.

    With a fast inner velocity loop, the outer position plant is approximately
    an integrator: theta_dot = omega ~ v_cmd.
    A pure P controller on position then gives:
        Kp_pos = omega_outer / 1  where omega_outer = 2*pi*f_outer

    Standard rule: outer BW < inner BW / 5  (separation of timescales).
    """
    return 2.0 * np.pi * outer_bandwidth_hz


# ── Transfer function (for s-domain analysis) ──────────────────────────────────

def motor_tf_position(p: DCMotorParams) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (num, den) of the position transfer function theta(s) / V(s).

    From the state-space:
      theta(s)/V(s) = Kt / [ s * (L*s + R) * (J*s + b) + s*Kt*Ke ]
                    = Kt / [ L*J*s^3 + (L*b + R*J)*s^2 + (R*b + Kt*Ke)*s ]

    Note: one open-loop pole at s=0 (the kinematic integrator theta_dot = omega).

    Returns num, den as coefficient arrays for scipy.signal.
    """
    num = np.array([p.Kt])
    den = np.array([
        p.L * p.J,
        p.L * p.b + p.R * p.J,
        p.R * p.b + p.Kt * p.Ke,
        0.0,          # s^0 coefficient: the integrator pole at s=0
    ])
    return num, den


def motor_tf_velocity(p: DCMotorParams) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (num, den) of the velocity transfer function omega(s) / V(s).

    omega(s)/V(s) = Kt / [ L*J*s^2 + (L*b + R*J)*s + (R*b + Kt*Ke) ]

    This is a 2nd-order system -- used to design the inner velocity loop.
    """
    num = np.array([p.Kt])
    den = np.array([
        p.L * p.J,
        p.L * p.b + p.R * p.J,
        p.R * p.b + p.Kt * p.Ke,
    ])
    return num, den


# ── Open-loop simulation ───────────────────────────────────────────────────────

def motor_simulate_open_loop(
    p: DCMotorParams,
    t: np.ndarray,
    V: np.ndarray,
    T_load: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Open-loop simulation of the full 3-state motor model.

    Parameters
    ----------
    p      : DCMotorParams
    t      : time array [s]
    V      : armature voltage array [V]  (len = len(t))
    T_load : load torque array [N*m]     (len = len(t), default: zeros)

    Returns
    -------
    i     : armature current [A]
    omega : angular velocity [rad/s]
    theta : angular position [rad]
    """
    dt = t[1] - t[0]
    Phi, Gamma_u, Gamma_d = motor_discretise(p, dt)

    if T_load is None:
        T_load = np.zeros(len(t))

    x = np.array([p.i0, p.omega0, p.theta0])
    i_arr     = np.zeros(len(t))
    omega_arr = np.zeros(len(t))
    theta_arr = np.zeros(len(t))

    for k in range(len(t)):
        i_arr[k]     = x[0]
        omega_arr[k] = x[1]
        theta_arr[k] = x[2]
        u = np.clip(V[k], p.V_min, p.V_max)
        x = Phi @ x + Gamma_u.flatten() * u + Gamma_d.flatten() * T_load[k]

    return i_arr, omega_arr, theta_arr
