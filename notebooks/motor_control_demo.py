"""
DC Motor Position Control -- Full Demo
=======================================
Armature-controlled DC servo motor: 3rd-order plant (current, velocity, position).
Demonstrates PID tuning rationale, cascade control, disturbance rejection,
and gain scheduling -- topics that come up in every control engineering interview.

  Part 1 -- Motor parameters + open-loop characterisation (3rd-order dynamics)
  Part 2 -- P vs PI vs PID position control (single-loop, step response)
  Part 3 -- Cascade control: inner velocity PI + outer position P vs single-loop PID
  Part 4 -- Disturbance rejection: load torque step on the shaft
  Part 5 -- Gain scheduling: PID re-tuned at high vs low speed (friction compensation)

Usage:
    pip install -r requirements.txt
    python notebooks/motor_control_demo.py

Plots saved to: plots/
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless; swap to TkAgg for live viewing
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import bode

from src.motor import (
    DCMotorParams,
    motor_state_space, motor_discretise, motor_simulate_open_loop,
    motor_time_constants, motor_no_load_speed, motor_stall_torque,
    motor_tf_position, motor_tf_velocity,
    velocity_loop_gains, position_loop_gain,
)
from src.pid import DiscretePID, PIDGains
from src.metrics import compute_step_metrics, print_metrics_table

PLOT_DIR = os.path.join(os.path.dirname(__file__), '..', 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)


def save(fig, name):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print(f"  -> saved: plots/{name}")
    plt.close(fig)


# ── Shared simulation helper ───────────────────────────────────────────────────

def simulate_position_pid(
    p: DCMotorParams,
    gains: PIDGains,
    r: np.ndarray,
    dt: float,
    T_load: np.ndarray = None,
    noise_std: float = 0.0,
    rng_seed: int = 0,
):
    """
    Single-loop PID: reference is position [rad], output is voltage V.

    Returns (theta, omega, current, V_arr) -- all length len(r).
    """
    Phi, Gamma_u, Gamma_d = motor_discretise(p, dt)
    rng = np.random.default_rng(rng_seed)

    if T_load is None:
        T_load = np.zeros(len(r))

    x         = np.array([p.i0, p.omega0, p.theta0])
    theta_arr = np.zeros(len(r))
    omega_arr = np.zeros(len(r))
    i_arr     = np.zeros(len(r))
    V_arr     = np.zeros(len(r))

    pid = DiscretePID(gains, dt=dt)
    pid.reset()

    for k in range(len(r)):
        theta_true = x[2]
        y_meas     = theta_true + rng.normal(0, noise_std)
        V          = pid.compute(r=r[k], y=y_meas)

        theta_arr[k] = theta_true
        omega_arr[k] = x[1]
        i_arr[k]     = x[0]
        V_arr[k]     = V

        x = Phi @ x + Gamma_u.flatten() * V + Gamma_d.flatten() * T_load[k]

    return theta_arr, omega_arr, i_arr, V_arr


def simulate_cascade(
    p: DCMotorParams,
    Kp_vel: float, Ki_vel: float,
    Kp_pos: float,
    r: np.ndarray,
    dt: float,
    T_load: np.ndarray = None,
    noise_std: float = 0.0,
    rng_seed: int = 42,
):
    """
    Cascade control: outer position P loop commands omega_ref for inner velocity PI loop.

    The inner (velocity) loop runs at the same sample rate for simplicity.
    In real hardware the inner loop typically runs 5-10x faster.

    Returns (theta, omega, current, V_arr).
    """
    Phi, Gamma_u, Gamma_d = motor_discretise(p, dt)
    rng = np.random.default_rng(rng_seed)

    if T_load is None:
        T_load = np.zeros(len(r))

    x = np.array([p.i0, p.omega0, p.theta0])

    theta_arr = np.zeros(len(r))
    omega_arr = np.zeros(len(r))
    i_arr     = np.zeros(len(r))
    V_arr     = np.zeros(len(r))

    # Outer position P (no integral -- the inner velocity PI provides it via omega)
    pos_gains = PIDGains(Kp=Kp_pos, Ki=0.0, Kd=0.0,
                         u_min=-50.0, u_max=50.0)    # omega_ref limits [rad/s]
    pos_ctrl  = DiscretePID(pos_gains, dt=dt)
    pos_ctrl.reset()

    # Inner velocity PI
    vel_gains = PIDGains(Kp=Kp_vel, Ki=Ki_vel, Kd=0.0,
                         u_min=p.V_min, u_max=p.V_max)
    vel_ctrl  = DiscretePID(vel_gains, dt=dt)
    vel_ctrl.reset()

    for k in range(len(r)):
        theta_true = x[2]
        omega_true = x[1]

        theta_meas = theta_true + rng.normal(0, noise_std)

        # Outer loop: position error -> omega_reference
        omega_ref = pos_ctrl.compute(r=r[k], y=theta_meas)

        # Inner loop: velocity error -> voltage
        V = vel_ctrl.compute(r=omega_ref, y=omega_true)

        theta_arr[k] = theta_true
        omega_arr[k] = omega_true
        i_arr[k]     = x[0]
        V_arr[k]     = V

        x = Phi @ x + Gamma_u.flatten() * V + Gamma_d.flatten() * T_load[k]

    return theta_arr, omega_arr, i_arr, V_arr


# ==============================================================================
# PART 1 -- Motor characterisation + open-loop
# ==============================================================================

def part1_open_loop():
    print("=" * 60)
    print("PART 1 -- Motor Characterisation + Open-Loop Response")
    print("=" * 60)

    p = DCMotorParams()
    tau_e, tau_m = motor_time_constants(p)
    omega_nl     = motor_no_load_speed(p)
    T_stall      = motor_stall_torque(p)

    print(f"\n  Motor parameters (small servo, e.g. Maxon RE-25 class):")
    print(f"    Armature resistance  R  = {p.R:.1f} Ohm")
    print(f"    Armature inductance  L  = {p.L*1000:.1f} mH")
    print(f"    Torque constant      Kt = {p.Kt*1000:.0f} mN*m/A")
    print(f"    Back-EMF constant    Ke = {p.Ke*1000:.0f} mV*s/rad")
    print(f"    Rotor inertia        J  = {p.J*1e6:.0f} g*cm^2")
    print(f"    Viscous friction     b  = {p.b*1000:.2f} mN*m*s/rad")
    print(f"    Supply voltage            = +/-{p.V_max:.0f} V")
    print()
    print(f"  Derived quantities:")
    print(f"    Electrical TC   tau_e = {tau_e*1000:.2f} ms")
    print(f"    Mechanical TC   tau_m = {tau_m*1000:.2f} ms")
    print(f"    tau_e / tau_m         = {tau_e/tau_m:.3f}  (electrical is {tau_m/tau_e:.0f}x faster)")
    print(f"    No-load speed  @12V   = {omega_nl:.1f} rad/s  ({omega_nl*60/(2*np.pi):.0f} rpm)")
    print(f"    Stall torque   @12V   = {T_stall*1000:.1f} mN*m")
    print()

    # ── Open-loop voltage step ─────────────────────────────────────────────
    dt    = 5e-5     # 20 kHz -- resolves fast electrical transient
    T_sim = 0.5
    t     = np.arange(0, T_sim, dt)
    n     = len(t)

    V_step          = np.zeros(n)
    step_idx        = n // 10
    V_step[step_idx:] = 6.0    # half supply

    i_arr, omega_arr, theta_arr = motor_simulate_open_loop(p, t, V_step)

    # ── Bode plot of position and velocity transfer functions ──────────────
    num_pos, den_pos = motor_tf_position(p)
    num_vel, den_vel = motor_tf_velocity(p)
    omega_bode = np.logspace(0, 4, 2000)    # 1 to 10 000 rad/s
    w_p, mag_p, phase_p = bode((num_pos, den_pos), w=omega_bode)
    w_v, mag_v, phase_v = bode((num_vel, den_vel), w=omega_bode)

    fig = plt.figure(figsize=(15, 10))
    fig.suptitle(
        "DC Motor -- Open-Loop Characterisation\n"
        "3rd-order plant: electrical (L/R) + mechanical (J/b) + kinematic integrator",
        fontsize=12, fontweight='bold'
    )
    gs = gridspec.GridSpec(3, 2, hspace=0.50, wspace=0.35)

    t_ms = t * 1000

    # Voltage input
    ax_v = fig.add_subplot(gs[0, 0])
    ax_v.plot(t_ms, V_step, color='steelblue', lw=1.2)
    ax_v.set_ylabel('Voltage [V]')
    ax_v.set_xlabel('Time [ms]')
    ax_v.set_title('Applied voltage (6 V step at t=50 ms)')
    ax_v.grid(True, alpha=0.3)
    ax_v.set_xlim([0, 500])

    # Armature current -- fast electrical transient
    ax_i = fig.add_subplot(gs[0, 1])
    ax_i.plot(t_ms, i_arr, color='darkorange', lw=1.2)
    ax_i.set_ylabel('Current [A]')
    ax_i.set_xlabel('Time [ms]')
    ax_i.set_title(f'Armature current (tau_e = {tau_e*1000:.1f} ms)')
    ax_i.grid(True, alpha=0.3)
    ax_i.set_xlim([0, 500])

    # Angular velocity -- slower mechanical response
    ax_w = fig.add_subplot(gs[1, 0])
    ax_w.plot(t_ms, omega_arr, color='seagreen', lw=1.2)
    omega_ss = 6.0 * p.Kt / (p.R * p.b + p.Kt * p.Ke)
    ax_w.axhline(omega_ss, color='gray', ls='--', lw=0.8,
                 label=f'Steady-state = {omega_ss:.1f} rad/s')
    ax_w.set_ylabel('Angular velocity [rad/s]')
    ax_w.set_xlabel('Time [ms]')
    ax_w.set_title(f'Angular velocity (tau_m = {tau_m*1000:.1f} ms)')
    ax_w.legend(fontsize=8)
    ax_w.grid(True, alpha=0.3)
    ax_w.set_xlim([0, 500])

    # Position -- integrating response (ramp in steady state)
    ax_t = fig.add_subplot(gs[1, 1])
    ax_t.plot(t_ms, np.rad2deg(theta_arr), color='crimson', lw=1.2)
    ax_t.set_ylabel('Position [deg]')
    ax_t.set_xlabel('Time [ms]')
    ax_t.set_title('Position (integrates velocity -- open loop ramps away)')
    ax_t.grid(True, alpha=0.3)
    ax_t.set_xlim([0, 500])

    # Bode -- magnitude
    ax_bm = fig.add_subplot(gs[2, 0])
    ax_bm.semilogx(w_p/(2*np.pi), mag_p, color='crimson', lw=1.2, label='theta(s)/V(s)  [position]')
    ax_bm.semilogx(w_v/(2*np.pi), mag_v, color='steelblue', lw=1.2, ls='--', label='omega(s)/V(s) [velocity]')
    ax_bm.set_ylabel('Magnitude [dB]')
    ax_bm.set_xlabel('Frequency [Hz]')
    ax_bm.set_title('Bode magnitude -- position plant has -20dB/dec slope from integrator')
    ax_bm.legend(fontsize=8)
    ax_bm.grid(True, which='both', alpha=0.3)
    ax_bm.set_xlim([1e-1, 1e3])

    # Bode -- phase
    ax_bp = fig.add_subplot(gs[2, 1])
    ax_bp.semilogx(w_p/(2*np.pi), phase_p, color='crimson', lw=1.2, label='theta(s)/V(s)')
    ax_bp.semilogx(w_v/(2*np.pi), phase_v, color='steelblue', lw=1.2, ls='--', label='omega(s)/V(s)')
    ax_bp.axhline(-180, color='gray', ls=':', lw=0.8)
    ax_bp.set_ylabel('Phase [deg]')
    ax_bp.set_xlabel('Frequency [Hz]')
    ax_bp.set_title('Bode phase -- position plant reaches -270 deg at high frequency')
    ax_bp.legend(fontsize=8)
    ax_bp.grid(True, which='both', alpha=0.3)
    ax_bp.set_xlim([1e-1, 1e3])

    save(fig, '06_motor_open_loop.png')
    print()

    return p


# ==============================================================================
# PART 2 -- P vs PI vs PID position control
# ==============================================================================

def part2_p_pi_pid(p: DCMotorParams):
    print("=" * 60)
    print("PART 2 -- P vs PI vs PID Position Control (single loop)")
    print("=" * 60)
    print()

    dt       = 1e-4      # 10 kHz
    T_sim    = 1.0
    n        = int(T_sim / dt)
    t        = np.arange(n) * dt
    step_idx = n // 10
    r_val    = np.deg2rad(90.0)   # 90 degree step

    r = np.zeros(n)
    r[step_idx:] = r_val

    #
    # Tuning rationale:
    #
    # The position plant has a double pole: one from mechanical dynamics (~1/tau_m)
    # and one integrator (kinematic). With P-only, the integrator in the plant
    # means zero steady-state error for a position step *in theory*, but the
    # closed-loop pole locations produce oscillation for any finite Kp.
    #
    # PI adds an explicit integrator for robustness against constant torque
    # disturbances (friction, gravity on a vertical axis).
    #
    # PID derivative damps the oscillatory transient -- critical for fast point-
    # to-point motion where settling time matters more than bandwidth.
    #
    # Gains chosen by loop-shaping on the position Bode plot:
    #   Target crossover ~20 Hz (well below electrical pole ~64 Hz = R/(2piL))
    #   Phase margin target: 45 deg (P), 50 deg (PID)
    #
    omega_c = 2.0 * np.pi * 15.0   # 15 Hz crossover
    tau_e, tau_m = motor_time_constants(p)

    # Approximate DC gain of velocity plant at omega_c: |G_v(jw)| ~ Km / sqrt((tau_m*w)^2+1)
    Km    = p.Kt / (p.b * p.R + p.Kt * p.Ke)

    controllers = {
        "P":   PIDGains(Kp=18.0,  Ki=0.0,   Kd=0.0,   N=0.0,  u_min=p.V_min, u_max=p.V_max),
        "PI":  PIDGains(Kp=18.0,  Ki=30.0,  Kd=0.0,   N=0.0,  u_min=p.V_min, u_max=p.V_max),
        "PID": PIDGains(Kp=25.0,  Ki=40.0,  Kd=0.25,  N=80.0, u_min=p.V_min, u_max=p.V_max),
    }

    results_sim     = {}
    results_metrics = {}
    for name, gains in controllers.items():
        theta, omega, curr, V_arr = simulate_position_pid(
            p, gains, r, dt, noise_std=p.sensor_noise_std
        )
        results_sim[name]     = (theta, V_arr)
        results_metrics[name] = compute_step_metrics(t, theta, V_arr, r_val, step_idx)
        print(f"  {name:<4}: Kp={gains.Kp:.1f}, Ki={gains.Ki:.1f}, Kd={gains.Kd:.3f}")

    print_metrics_table(results_metrics)

    print("  Key insights:")
    print("  -> P: integrating plant gives zero SSE, but oscillatory transient")
    print("  -> PI: extra integrator improves disturbance rejection; more overshoot")
    print("  -> PID: derivative damps oscillation -> faster settling, preferred for servos")
    print()

    colors = {"P": "steelblue", "PI": "darkorange", "PID": "crimson"}
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    fig.suptitle(
        "DC Motor Position Control -- P vs PI vs PID (90 deg step, +/-12 V supply)",
        fontsize=12, fontweight='bold'
    )

    axes[0].plot(t * 1000, np.rad2deg(r), 'k:', lw=1.0, label='Reference 90 deg')
    for name, (theta, _) in results_sim.items():
        m = results_metrics[name]
        label = (f"{name:<4} "
                 f"[settle={m.settling_time_ms:.0f} ms, "
                 f"OS={m.overshoot_pct:.1f}%, "
                 f"SSE={np.rad2deg(m.steady_state_error):.2f} deg]")
        axes[0].plot(t * 1000, np.rad2deg(theta), color=colors[name], lw=1.3, label=label)
    axes[0].set_ylabel('Position [deg]')
    axes[0].set_title('Position tracking -- PID adds damping the P and PI controllers lack')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([0, T_sim * 1000])

    for name, (_, V_arr) in results_sim.items():
        axes[1].plot(t * 1000, V_arr, color=colors[name], lw=0.9, label=name)
    axes[1].axhline( p.V_max, color='gray', ls='--', lw=0.8, label=f'+/-{p.V_max:.0f} V limit')
    axes[1].axhline( p.V_min, color='gray', ls='--', lw=0.8)
    axes[1].set_ylabel('Voltage command [V]')
    axes[1].set_xlabel('Time [ms]')
    axes[1].set_title('Control effort (voltage)')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim([0, T_sim * 1000])

    plt.tight_layout()
    save(fig, '07_motor_p_pi_pid.png')
    print()


# ==============================================================================
# PART 3 -- Cascade control (inner velocity + outer position)
# ==============================================================================

def part3_cascade(p: DCMotorParams):
    print("=" * 60)
    print("PART 3 -- Cascade Control vs Single-Loop PID")
    print("=" * 60)
    print()
    print("  Cascade structure:")
    print("    Outer loop: position P  -> commands omega_ref [rad/s]")
    print("    Inner loop: velocity PI -> commands voltage V  [V]")
    print()
    print("  Why cascade?")
    print("  -> Inner velocity loop is tuned for fast disturbance rejection of")
    print("     torque disturbances (appears in inner loop output, not outer).")
    print("  -> Separation of timescales: inner BW ~ 50 Hz, outer BW ~ 10 Hz.")
    print("  -> Inner loop linearises the plant for the outer loop.")
    print("  -> In practice: inner loop also limits peak current / voltage.")
    print()

    dt       = 1e-4
    T_sim    = 1.5
    n        = int(T_sim / dt)
    t        = np.arange(n) * dt
    step_idx = n // 10
    r_val    = np.deg2rad(90.0)

    r = np.zeros(n)
    r[step_idx:] = r_val

    # Single-loop PID (reuse best gains from Part 2)
    pid_gains = PIDGains(Kp=25.0, Ki=40.0, Kd=0.25, N=80.0,
                         u_min=p.V_min, u_max=p.V_max)
    theta_pid, omega_pid, i_pid, V_pid = simulate_position_pid(
        p, pid_gains, r, dt, noise_std=p.sensor_noise_std
    )
    m_pid = compute_step_metrics(t, theta_pid, V_pid, r_val, step_idx)

    # Cascade: inner velocity PI at 50 Hz BW, outer position P at 10 Hz BW
    Kp_vel, Ki_vel = velocity_loop_gains(p, bandwidth_hz=50.0)
    Kp_pos         = position_loop_gain(inner_bandwidth_hz=50.0, outer_bandwidth_hz=10.0)

    print(f"  Cascade gains (IMC-based):")
    print(f"    Inner velocity PI:  Kp_v = {Kp_vel:.3f} V*s/rad,  Ki_v = {Ki_vel:.3f} V/rad")
    print(f"    Outer position P:   Kp_p = {Kp_pos:.3f} rad/s per rad (= {Kp_pos:.1f} s^-1)")
    print()

    theta_cas, omega_cas, i_cas, V_cas = simulate_cascade(
        p, Kp_vel, Ki_vel, Kp_pos, r, dt, noise_std=p.sensor_noise_std
    )
    m_cas = compute_step_metrics(t, theta_cas, V_cas, r_val, step_idx)

    print(f"  {'Controller':<20} | {'Rise [ms]':>9} | {'Settle [ms]':>11} | {'OS [%]':>7}")
    print(f"  {'-'*20}-+-{'-'*9}-+-{'-'*11}-+-{'-'*7}")
    for label, m in [("Single-loop PID", m_pid), ("Cascade (P+PI)", m_cas)]:
        rt = f"{m.rise_time_ms:.1f}" if m.rise_time_ms < 1e8 else "n/a"
        st = f"{m.settling_time_ms:.1f}" if m.settling_time_ms < 1e8 else "n/a"
        print(f"  {label:<20} | {rt:>9} | {st:>11} | {m.overshoot_pct:>7.1f}")
    print()

    fig = plt.figure(figsize=(14, 11))
    fig.suptitle(
        "Cascade Control (velocity inner + position outer) vs Single-Loop PID\n"
        "90 deg step, +/-12 V supply",
        fontsize=12, fontweight='bold'
    )
    gs = gridspec.GridSpec(3, 2, hspace=0.50, wspace=0.35)

    ax_pos = fig.add_subplot(gs[0, :])
    ax_pos.plot(t * 1000, np.rad2deg(r),           'k:', lw=1.0, label='Reference 90 deg')
    ax_pos.plot(t * 1000, np.rad2deg(theta_pid),   color='steelblue', lw=1.3,
                label=f'Single PID   (settle {m_pid.settling_time_ms:.0f} ms, OS {m_pid.overshoot_pct:.1f}%)')
    ax_pos.plot(t * 1000, np.rad2deg(theta_cas),   color='crimson',   lw=1.3,
                label=f'Cascade P+PI (settle {m_cas.settling_time_ms:.0f} ms, OS {m_cas.overshoot_pct:.1f}%)')
    ax_pos.set_ylabel('Position [deg]')
    ax_pos.set_title('Position -- cascade gives smoother approach, better disturbance rejection')
    ax_pos.legend(fontsize=9)
    ax_pos.grid(True, alpha=0.3)
    ax_pos.set_xlim([0, T_sim * 1000])

    ax_vel = fig.add_subplot(gs[1, 0])
    ax_vel.plot(t * 1000, np.rad2deg(omega_pid), color='steelblue', lw=1.0, label='Single PID')
    ax_vel.plot(t * 1000, np.rad2deg(omega_cas), color='crimson',   lw=1.0, label='Cascade')
    ax_vel.set_ylabel('Velocity [deg/s]')
    ax_vel.set_xlabel('Time [ms]')
    ax_vel.set_title('Angular velocity -- cascade controls velocity directly')
    ax_vel.legend(fontsize=9)
    ax_vel.grid(True, alpha=0.3)
    ax_vel.set_xlim([0, T_sim * 1000])

    ax_V = fig.add_subplot(gs[1, 1])
    ax_V.plot(t * 1000, V_pid, color='steelblue', lw=0.8, label='Single PID')
    ax_V.plot(t * 1000, V_cas, color='crimson',   lw=0.8, label='Cascade')
    ax_V.axhline( p.V_max, color='gray', ls='--', lw=0.8, label=f'+/-{p.V_max:.0f} V')
    ax_V.axhline( p.V_min, color='gray', ls='--', lw=0.8)
    ax_V.set_ylabel('Voltage [V]')
    ax_V.set_xlabel('Time [ms]')
    ax_V.set_title('Voltage command')
    ax_V.legend(fontsize=8)
    ax_V.grid(True, alpha=0.3)
    ax_V.set_xlim([0, T_sim * 1000])

    ax_i = fig.add_subplot(gs[2, :])
    ax_i.plot(t * 1000, i_pid, color='steelblue', lw=0.8, label='Single PID current')
    ax_i.plot(t * 1000, i_cas, color='crimson',   lw=0.8, label='Cascade current')
    ax_i.set_ylabel('Armature current [A]')
    ax_i.set_xlabel('Time [ms]')
    ax_i.set_title('Armature current -- cascade indirectly limits current through velocity saturation')
    ax_i.legend(fontsize=9)
    ax_i.grid(True, alpha=0.3)
    ax_i.set_xlim([0, T_sim * 1000])

    save(fig, '08_motor_cascade.png')
    print()


# ==============================================================================
# PART 4 -- Disturbance rejection (load torque step)
# ==============================================================================

def part4_disturbance_rejection(p: DCMotorParams):
    print("=" * 60)
    print("PART 4 -- Disturbance Rejection (load torque step)")
    print("=" * 60)
    print()
    print("  Scenario: motor holding position at 90 deg (servo hold).")
    print("  At t = 1000 ms, a load torque is applied (e.g. gravity on a robot arm,")
    print("  friction in a valve, a tool engaging a workpiece).")
    print()

    dt       = 1e-4
    T_sim    = 2.0
    n        = int(T_sim / dt)
    t        = np.arange(n) * dt
    step_idx = n // 10
    dist_idx = n // 2
    r_val    = np.deg2rad(90.0)

    r = np.zeros(n)
    r[step_idx:] = r_val

    # Load torque: 30% of stall torque -- realistic (tool engagement, gravity component)
    T_dist_amp = 0.30 * motor_stall_torque(p)
    T_load     = np.zeros(n)
    T_load[dist_idx:] = T_dist_amp

    print(f"  Stall torque @ 12V:    {motor_stall_torque(p)*1000:.1f} mN*m")
    print(f"  Applied disturbance:   {T_dist_amp*1000:.1f} mN*m  (30% of stall)")
    summary = {}
    print()

    # Three controllers: P, PI, PID -- same gains as Part 2
    controllers = {
        "P":        PIDGains(Kp=18.0, Ki=0.0,  Kd=0.0,  N=0.0,  u_min=p.V_min, u_max=p.V_max),
        "PID":      PIDGains(Kp=25.0, Ki=40.0, Kd=0.25, N=80.0, u_min=p.V_min, u_max=p.V_max),
        "Cascade":  None,   # handled separately
    }

    # Cascade (best disturbance rejection with inner velocity loop)
    Kp_vel, Ki_vel = velocity_loop_gains(p, bandwidth_hz=50.0)
    Kp_pos         = position_loop_gain(inner_bandwidth_hz=50.0, outer_bandwidth_hz=10.0)

    results = {}
    for name, gains in controllers.items():
        if name == "Cascade":
            theta, omega, _, V_arr = simulate_cascade(
                p, Kp_vel, Ki_vel, Kp_pos, r, dt,
                T_load=T_load, noise_std=p.sensor_noise_std
            )
        else:
            theta, omega, _, V_arr = simulate_position_pid(
                p, gains, r, dt, T_load=T_load, noise_std=p.sensor_noise_std
            )
        results[name] = (theta, V_arr)

        # Measure peak deviation and recovery time after disturbance
        post = theta[dist_idx:]
        peak_dev = np.max(np.abs(post - r_val))
        band = 0.02 * r_val
        if abs(post[-1] - r_val) > band:
            recovery_txt = "not recovered (steady-state error remains)"
            recovery = float('inf')
        else:
            outside = np.nonzero(np.abs(post - r_val) > band)[0]
            recovery = (outside[-1] + 1) * dt * 1000 if outside.size else 0.0
            recovery_txt = f"{recovery:.0f} ms to re-enter the 2% band"
        summary[name] = {"peak_dev_deg": float(np.rad2deg(peak_dev)), "recovery_ms": recovery}
        print(f"  {name:<10}: peak deviation = {np.rad2deg(peak_dev):.2f} deg, "
              f"recovery: {recovery_txt}")

    print()

    colors = {"P": "steelblue", "PID": "darkorange", "Cascade": "crimson"}
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    fig.suptitle(
        f"Disturbance Rejection -- {T_dist_amp*1000:.0f} mN*m load torque at t=1000 ms\n"
        "Integral action in PI/PID/Cascade eliminates steady-state position error",
        fontsize=12, fontweight='bold'
    )

    axes[0].plot(t * 1000, np.rad2deg(r), 'k:', lw=1.0, label='Reference 90 deg')
    axes[0].axvline(dist_idx * dt * 1000, color='purple', ls=':', lw=1.0,
                    label=f'Torque disturbance ({T_dist_amp*1000:.0f} mN*m)')
    for name, (theta, _) in results.items():
        axes[0].plot(t * 1000, np.rad2deg(theta), color=colors[name], lw=1.3, label=name)

    axes[0].set_ylabel('Position [deg]')
    axes[0].set_title('P controller: permanent position offset. PI/PID/Cascade: integral drives error to zero.')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([0, T_sim * 1000])

    for name, (_, V_arr) in results.items():
        axes[1].plot(t * 1000, V_arr, color=colors[name], lw=0.9, label=name)
    axes[1].axhline( p.V_max, color='gray', ls='--', lw=0.8)
    axes[1].axhline( p.V_min, color='gray', ls='--', lw=0.8)
    axes[1].axvline(dist_idx * dt * 1000, color='purple', ls=':', lw=1.0)
    axes[1].set_ylabel('Voltage [V]')
    axes[1].set_xlabel('Time [ms]')
    axes[1].set_title('Voltage command -- PI/PID integrator winds up to hold position against torque')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim([0, T_sim * 1000])

    plt.tight_layout()
    save(fig, '09_motor_disturbance.png')
    print()
    return summary


# ==============================================================================
# PART 5 -- Gain scheduling (high-speed vs low-speed operating points)
# ==============================================================================

def part5_gain_scheduling(p: DCMotorParams):
    print("=" * 60)
    print("PART 5 -- Gain Scheduling: Fixed vs Scheduled PID")
    print("=" * 60)
    print()
    print("  Problem: a PID tuned at one operating point degrades at another.")
    print("  At low speed: static friction (stiction) introduces a deadband.")
    print("    -> Higher Kp needed to break through friction and avoid limit cycles.")
    print("  At high speed: back-EMF Ke*omega reduces the effective drive margin.")
    print("    -> Lower Kp needed to avoid aggressive voltage clipping + overshoot.")
    print()
    print("  Gain scheduling: switch (or interpolate) gains based on measured speed.")
    print("  Scheduling variable: |omega|  (or alternatively: |error|)")
    print()

    dt    = 1e-4
    T_sim = 2.0
    n     = int(T_sim / dt)
    t     = np.arange(n) * dt

    # Two-step reference: small step (low-speed regime), then large step (high-speed)
    r = np.zeros(n)
    r[n//10:n//2]  = np.deg2rad(5.0)    # small 5 deg step -> slow motion
    r[n//2:]       = np.deg2rad(90.0)   # large 90 deg step -> fast motion

    # ── Simulate stiction: effective friction increases at low speed ──────────
    # We model this by adding a dead-zone nonlinearity on the torque:
    # if |omega| < omega_stiction, add a Coulomb friction torque opposing motion.
    # Implemented as a time-varying T_load that depends on actual omega.

    def simulate_with_stiction_scheduled(gains_low, gains_high, omega_threshold,
                                         stiction_torque):
        """
        Scheduled PID: switch to gains_high when |omega| > omega_threshold.
        Also applies stiction (Coulomb friction) torque at low speed.
        """
        Phi, Gamma_u, Gamma_d = motor_discretise(p, dt)
        rng = np.random.default_rng(7)

        x = np.array([p.i0, p.omega0, p.theta0])

        theta_arr = np.zeros(n)
        omega_arr = np.zeros(n)
        V_arr     = np.zeros(n)
        gain_arr  = np.zeros(n)   # 0 = low gains, 1 = high gains

        # Start with low-speed gains
        pid = DiscretePID(gains_low, dt=dt)
        pid.reset()
        current_gains = 'low'

        for k in range(n):
            omega_now = abs(x[1])

            # Gain switching logic
            new_gains = 'high' if omega_now > omega_threshold else 'low'
            if new_gains != current_gains:
                # Bumpless transfer: carry integral state forward
                new_g = gains_high if new_gains == 'high' else gains_low
                pid.g = new_g
                current_gains = new_gains
                gain_arr[k] = 1.0 if new_gains == 'high' else 0.0
            else:
                gain_arr[k] = 1.0 if current_gains == 'high' else 0.0

            # Stiction torque (opposes motion at low speed)
            if omega_now < omega_threshold and abs(x[1]) > 1e-6:
                T_stick = -stiction_torque * np.sign(x[1])
            else:
                T_stick = 0.0

            y_meas = x[2] + rng.normal(0, p.sensor_noise_std)
            V      = pid.compute(r=r[k], y=y_meas)

            theta_arr[k] = x[2]
            omega_arr[k] = x[1]
            V_arr[k]     = V

            x = Phi @ x + Gamma_u.flatten() * V + Gamma_d.flatten() * T_stick

        return theta_arr, omega_arr, V_arr, gain_arr

    def simulate_fixed_gains(gains):
        """Fixed-gain PID (no scheduling), with stiction."""
        Phi, Gamma_u, Gamma_d = motor_discretise(p, dt)
        rng = np.random.default_rng(7)

        x = np.array([p.i0, p.omega0, p.theta0])
        theta_arr = np.zeros(n)
        omega_arr = np.zeros(n)
        V_arr     = np.zeros(n)

        pid = DiscretePID(gains, dt=dt)
        pid.reset()

        stiction_torque = motor_stall_torque(p) * 0.15
        omega_threshold = 5.0

        for k in range(n):
            omega_now = abs(x[1])
            if omega_now < omega_threshold and abs(x[1]) > 1e-6:
                T_stick = -stiction_torque * np.sign(x[1])
            else:
                T_stick = 0.0

            y_meas = x[2] + rng.normal(0, p.sensor_noise_std)
            V      = pid.compute(r=r[k], y=y_meas)

            theta_arr[k] = x[2]
            omega_arr[k] = x[1]
            V_arr[k]     = V

            x = Phi @ x + Gamma_u.flatten() * V + Gamma_d.flatten() * T_stick

        return theta_arr, omega_arr, V_arr

    # Gains: low-speed (higher Kp to overcome stiction), high-speed (moderate)
    gains_low  = PIDGains(Kp=35.0, Ki=60.0, Kd=0.30, N=80.0, u_min=p.V_min, u_max=p.V_max)
    gains_high = PIDGains(Kp=22.0, Ki=35.0, Kd=0.20, N=80.0, u_min=p.V_min, u_max=p.V_max)
    gains_mid  = PIDGains(Kp=25.0, Ki=40.0, Kd=0.25, N=80.0, u_min=p.V_min, u_max=p.V_max)

    stiction_torque = motor_stall_torque(p) * 0.15   # 15% of stall = realistic stiction
    omega_threshold = 5.0   # [rad/s] -- below this, stiction dominates

    print(f"  Stiction torque:  {stiction_torque*1000:.1f} mN*m  (15% of stall)")
    print(f"  Switch threshold: |omega| > {omega_threshold:.0f} rad/s -> switch to high-speed gains")
    print()

    theta_fixed, omega_fixed, V_fixed = simulate_fixed_gains(gains_mid)
    theta_sched, omega_sched, V_sched, gain_sched = simulate_with_stiction_scheduled(
        gains_low, gains_high, omega_threshold, stiction_torque
    )

    fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    fig.suptitle(
        "Gain Scheduling -- Fixed PID vs Scheduled PID\n"
        "Low speed: higher gains to overcome stiction | High speed: lower gains to limit overshoot",
        fontsize=12, fontweight='bold'
    )

    axes[0].plot(t * 1000, np.rad2deg(r),           'k:', lw=1.0, label='Reference')
    axes[0].plot(t * 1000, np.rad2deg(theta_fixed), color='steelblue', lw=1.3, label='Fixed PID (mid gains)')
    axes[0].plot(t * 1000, np.rad2deg(theta_sched), color='crimson',   lw=1.3, label='Scheduled PID (low/high)')
    axes[0].axvline(n//2 * dt * 1000, color='gray', ls=':', lw=0.8, label='Large step start')
    axes[0].set_ylabel('Position [deg]')
    axes[0].set_title('Position -- scheduling improves small step accuracy and reduces large step overshoot')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([0, T_sim * 1000])

    axes[1].plot(t * 1000, np.rad2deg(omega_fixed), color='steelblue', lw=1.0, label='Fixed PID')
    axes[1].plot(t * 1000, np.rad2deg(omega_sched), color='crimson',   lw=1.0, label='Scheduled')
    ax_twin = axes[1].twinx()
    ax_twin.fill_between(t * 1000, gain_sched, alpha=0.15, color='green',
                         label='High-speed gains active')
    ax_twin.set_ylabel('Gain region (1=high)', color='green', fontsize=8)
    ax_twin.set_ylim([0, 3])
    axes[1].set_ylabel('Angular velocity [deg/s]')
    axes[1].set_xlabel('Time [ms]')
    axes[1].set_title('Velocity + gain-switching indicator')
    axes[1].legend(fontsize=8, loc='upper left')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim([0, T_sim * 1000])

    axes[2].plot(t * 1000, V_fixed, color='steelblue', lw=0.8, label='Fixed PID')
    axes[2].plot(t * 1000, V_sched, color='crimson',   lw=0.8, label='Scheduled')
    axes[2].axhline( p.V_max, color='gray', ls='--', lw=0.8, label=f'+/-{p.V_max:.0f} V')
    axes[2].axhline( p.V_min, color='gray', ls='--', lw=0.8)
    axes[2].set_ylabel('Voltage [V]')
    axes[2].set_xlabel('Time [ms]')
    axes[2].set_title('Control effort -- scheduled avoids excessive voltage in high-speed phase')
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)
    axes[2].set_xlim([0, T_sim * 1000])

    plt.tight_layout()
    save(fig, '10_motor_gain_scheduling.png')
    print()


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    print("\n" + "=" * 60)
    print("  DC Motor Position Control -- Full Demo")
    print("  github.com/ViswanathDas/pid-control-refresher")
    print("=" * 60 + "\n")

    p = part1_open_loop()
    part2_p_pi_pid(p)
    part3_cascade(p)
    part4_disturbance_rejection(p)
    part5_gain_scheduling(p)

    print("=" * 60)
    print("  Done. All plots saved to: plots/")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
