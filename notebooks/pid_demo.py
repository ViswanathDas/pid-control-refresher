"""
PID Control Refresher -- Full Demo
====================================
A clean, runnable walkthrough of PID fundamentals on a
mass-spring-damper (MSD) system:

  Part 1 -- System characterisation (open-loop step, natural frequency)
  Part 2 -- P vs PI vs PID comparison (step response, steady-state error)
  Part 3 -- Gain effect sweep (Kp scan: underdamped -> overdamped)
  Part 4 -- Anti-windup demonstration (with vs without, actuator saturation)
  Part 5 -- Disturbance rejection (step disturbance mid-simulation)

Usage:
    pip install -r requirements.txt
    python notebooks/pid_demo.py

Plots saved to: plots/
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless; swap to TkAgg for live viewing
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from src.system import MSDParams, msd_natural_frequency, msd_damping_ratio, \
                       msd_discretise, msd_simulate_open_loop
from src.pid import DiscretePID, PIDGains, tune_pid_bandwidth, tune_ziegler_nichols
from src.metrics import compute_step_metrics, print_metrics_table

PLOT_DIR = os.path.join(os.path.dirname(__file__), '..', 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)


def save(fig, name):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print(f"  -> saved: plots/{name}")
    plt.close(fig)


# -- Simulation helper ---------------------------------------------------------

def simulate_closed_loop(
    p, pid, r, dt,
    disturbance=None, noise_std=0.0, rng_seed=0,
):
    """
    Closed-loop simulation with optional disturbance and sensor noise.
    Returns (pos, vel, u_arr) -- all length len(r).
    """
    Phi, Gamma = msd_discretise(p, dt)
    C = np.array([1.0, 0.0])
    rng = np.random.default_rng(rng_seed)

    x = np.array([p.x0, p.v0])
    pos   = np.zeros(len(r))
    vel   = np.zeros(len(r))
    u_arr = np.zeros(len(r))

    if disturbance is None:
        disturbance = np.zeros(len(r))

    pid.reset()
    for k in range(len(r)):
        y_true = float(C @ x)
        y_meas = y_true + rng.normal(0, noise_std)
        u = pid.compute(r=r[k], y=y_meas)
        x = Phi @ x + Gamma.flatten() * (u + disturbance[k])
        pos[k] = float(C @ x)
        vel[k] = float(x[1])
        u_arr[k] = u

    return pos, vel, u_arr


# ==============================================================================
# PART 1 -- System characterisation
# ==============================================================================

def part1_system_characterisation():
    print("=" * 60)
    print("PART 1 -- System Characterisation (Open Loop)")
    print("=" * 60)

    p = MSDParams()
    omega_n = msd_natural_frequency(p)
    zeta    = msd_damping_ratio(p)

    print(f"\n  Mass-spring-damper parameters:")
    print(f"    Mass m          = {p.m:.1f} kg")
    print(f"    Stiffness k     = {p.k:.0f} N/m")
    print(f"    Damping c       = {p.c:.1f} N*s/m")
    print(f"    Nat. freq. wn   = {omega_n:.2f} rad/s  ({omega_n/(2*np.pi):.2f} Hz)")
    print(f"    Damping ratio z = {zeta:.3f}")
    if zeta < 1.0:
        print(f"    -> Underdamped (z < 1): system will oscillate")
    elif zeta == 1.0:
        print(f"    -> Critically damped (z = 1): fastest non-oscillatory response")
    else:
        print(f"    -> Overdamped (z > 1): slow, no oscillation")
    print()

    dt = 0.001
    T  = 3.0
    t  = np.arange(0, T, dt)
    n  = len(t)

    # Open-loop step force
    F = np.zeros(n)
    F[n//10:] = 10.0
    pos_ol = msd_simulate_open_loop(p, t, F)

    # Lightly damped free oscillation (initial displacement)
    p_osc = MSDParams(m=1.0, c=0.1, k=100.0, x0=0.05, v0=0.0)
    pos_osc = msd_simulate_open_loop(p_osc, t, np.zeros(n))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Mass-Spring-Damper -- Open-Loop Characterisation", fontsize=12, fontweight='bold')

    ss = 10.0 / p.k
    axes[0].plot(t, pos_ol, color='steelblue', lw=1.5)
    axes[0].axhline(ss, color='gray', ls='--', lw=0.8, label=f'Steady-state = F/k = {ss:.4f} m')
    axes[0].set_xlabel('Time [s]')
    axes[0].set_ylabel('Position [m]')
    axes[0].set_title(f'Open-loop step response (F=10 N)\nwn={omega_n:.1f} rad/s, z={zeta:.3f}')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    omega_d = msd_natural_frequency(p_osc) * np.sqrt(1 - msd_damping_ratio(p_osc)**2)
    axes[1].plot(t, pos_osc, color='crimson', lw=1.5)
    axes[1].set_xlabel('Time [s]')
    axes[1].set_ylabel('Position [m]')
    axes[1].set_title(f'Free oscillation from x0=0.05 m\n'
                      f'wn={msd_natural_frequency(p_osc):.1f}, '
                      f'z={msd_damping_ratio(p_osc):.3f}, '
                      f'wd={omega_d:.1f} rad/s')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save(fig, '01_open_loop_characterisation.png')
    print()
    return p


# ==============================================================================
# PART 2 -- P vs PI vs PID comparison
# ==============================================================================

def part2_p_pi_pid_comparison(p):
    print("=" * 60)
    print("PART 2 -- P vs PI vs PID Comparison")
    print("=" * 60)
    print()

    dt       = 0.001
    T        = 3.0
    n        = int(T / dt)
    t        = np.arange(n) * dt
    step_idx = n // 10
    r_val    = 0.05    # 5 cm step

    r = np.zeros(n)
    r[step_idx:] = r_val

    # Hand-tuned gains chosen to clearly illustrate the three modes.
    # P only:  Kp large enough to drive the system but leaves a clear SSE
    # PI:      same Kp + integral eliminates SSE (some overshoot)
    # PID:     derivative adds damping -> less overshoot, faster settling
    controllers = {
        "P only":  PIDGains(Kp=60.0, Ki=0.0,   Kd=0.0,  N=0.0),
        "PI":      PIDGains(Kp=60.0, Ki=120.0,  Kd=0.0,  N=0.0),
        "PID":     PIDGains(Kp=60.0, Ki=120.0,  Kd=0.8,  N=50.0),
    }

    results_sim     = {}
    results_metrics = {}
    for name, gains in controllers.items():
        pid = DiscretePID(gains, dt=dt)
        pos, vel, u_arr = simulate_closed_loop(p, pid, r, dt, noise_std=1e-4)
        results_sim[name] = (pos, u_arr)
        results_metrics[name] = compute_step_metrics(t, pos, u_arr, r_val, step_idx)
        print(f"  {name}: Kp={gains.Kp:.1f}, Ki={gains.Ki:.1f}, Kd={gains.Kd:.2f}")

    print_metrics_table(results_metrics)

    print("  Key insights:")
    print("  -> P-only: permanent steady-state error (proportional offset)")
    print("  -> PI:     integral eliminates SSE; some overshoot from wind-up")
    print("  -> PID:    derivative adds damping -> faster settling, less OS")
    print()

    colors = {"P only": "steelblue", "PI": "darkorange", "PID": "crimson"}
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle("P vs PI vs PID -- 5 cm Step Response", fontsize=12, fontweight='bold')

    axes[0].plot(t * 1000, r * 100, 'k:', lw=1.0, label='Reference')
    for name, (pos, _) in results_sim.items():
        m = results_metrics[name]
        label = (f"{name}  "
                 f"[settle={m.settling_time_ms:.0f}ms, "
                 f"OS={m.overshoot_pct:.1f}%, "
                 f"SSE={m.steady_state_error*1000:.2f}mm]")
        axes[0].plot(t * 1000, pos * 100, color=colors[name], lw=1.3, label=label)
    axes[0].set_ylabel('Position [cm]')
    axes[0].set_title('Position tracking -- P leaves SSE; PI/PID eliminate it')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    for name, (_, u_arr) in results_sim.items():
        axes[1].plot(t * 1000, u_arr, color=colors[name], lw=1.0, label=name)
    axes[1].set_ylabel('Control force [N]')
    axes[1].set_xlabel('Time [ms]')
    axes[1].set_title('Control effort')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save(fig, '02_p_pi_pid_comparison.png')
    print()


# ==============================================================================
# PART 3 -- Kp gain sweep
# ==============================================================================

def part3_gain_sweep(p):
    print("=" * 60)
    print("PART 3 -- Proportional Gain Sweep (Kp effect)")
    print("=" * 60)
    print("  Increasing Kp: faster response -> more oscillation -> instability")
    print()

    dt       = 0.001
    T        = 3.0
    n        = int(T / dt)
    t        = np.arange(n) * dt
    step_idx = n // 10
    r_val    = 0.05
    r = np.zeros(n)
    r[step_idx:] = r_val

    kp_values = [5.0, 20.0, 60.0, 120.0, 250.0]
    cmap   = plt.colormaps['plasma']
    colors = [cmap(i / (len(kp_values) - 1)) for i in range(len(kp_values))]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle("Proportional Gain Kp Sweep -- Fixed Ki=0, Kd=0", fontsize=12, fontweight='bold')

    axes[0].plot(t * 1000, r * 100, 'k:', lw=1.0, label='Reference')
    for kp, color in zip(kp_values, colors):
        gains = PIDGains(Kp=kp, Ki=0.0, Kd=0.0)
        pid = DiscretePID(gains, dt=dt)
        pos, _, u_arr = simulate_closed_loop(p, pid, r, dt)
        m = compute_step_metrics(t, pos, u_arr, r_val, step_idx)
        label = f"Kp={kp:.0f}  [OS={m.overshoot_pct:.1f}%, SSE={m.steady_state_error*100:.1f}cm]"
        axes[0].plot(t * 1000, pos * 100, color=color, lw=1.2, label=label)
        axes[1].plot(t * 1000, u_arr, color=color, lw=0.9)

    axes[0].set_ylabel('Position [cm]')
    axes[0].set_title('Position -- low Kp: sluggish with large SSE | high Kp: fast but oscillatory')
    axes[0].legend(fontsize=8, loc='upper right')
    axes[0].grid(True, alpha=0.3)

    axes[1].set_ylabel('Control force [N]')
    axes[1].set_xlabel('Time [ms]')
    axes[1].set_title('Control effort -- higher gain -> larger transient force')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save(fig, '03_kp_gain_sweep.png')
    print()


# ==============================================================================
# PART 4 -- Anti-windup demonstration
# ==============================================================================

def part4_antiwindup(p):
    print("=" * 60)
    print("PART 4 -- Anti-Windup Demonstration")
    print("=" * 60)
    print("  Without AW: integrator winds up during saturation -> large overshoot.")
    print("  With AW (clamping): integrator stops when output saturates.")
    print()

    dt       = 0.001
    T        = 3.0
    n        = int(T / dt)
    t        = np.arange(n) * dt
    step_idx = n // 10
    r_val    = 0.20   # large 20 cm step to trigger saturation
    r = np.zeros(n)
    r[step_idx:] = r_val

    u_limit = 15.0   # tight actuator limit [N]

    base_gains = PIDGains(Kp=50.0, Ki=200.0, Kd=0.05, N=50.0,
                          u_min=-u_limit, u_max=u_limit)

    # With anti-windup (default in DiscretePID)
    pid_aw = DiscretePID(base_gains, dt=dt)
    pos_aw, _, u_aw = simulate_closed_loop(p, pid_aw, r, dt)

    # Without anti-windup: manually simulate -- do NOT undo integrator on saturation
    Phi, Gamma = msd_discretise(p, dt)
    C = np.array([1.0, 0.0])
    x = np.array([p.x0, p.v0])
    int_err = 0.0
    d_state = 0.0
    y_prev  = None
    pos_naw = np.zeros(n)
    u_naw   = np.zeros(n)

    for k in range(n):
        y = float(C @ x)
        e = r[k] - y
        int_err += e * dt          # always integrate -- no anti-windup
        P = base_gains.Kp * e
        I = base_gains.Ki * int_err
        if y_prev is None:
            y_prev = y
        dy = (y - y_prev) / dt
        y_prev = y
        alpha = base_gains.N * dt / (1.0 + base_gains.N * dt)
        d_state = (1.0 - alpha) * d_state + alpha * (-base_gains.Kd * dy)
        u_raw = P + I + d_state
        u = float(np.clip(u_raw, -u_limit, u_limit))   # saturate output only
        x = Phi @ x + Gamma.flatten() * u
        pos_naw[k] = float(C @ x)
        u_naw[k] = u

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(
        f"Anti-Windup Demo (u_max = +/-{u_limit} N, large step r = {r_val*100:.0f} cm)",
        fontsize=12, fontweight='bold'
    )

    axes[0].plot(t * 1000, r * 100, 'k:', lw=1.0, label='Reference')
    axes[0].plot(t * 1000, pos_naw * 100, color='crimson',  lw=1.3, label='Without anti-windup')
    axes[0].plot(t * 1000, pos_aw  * 100, color='seagreen', lw=1.3, label='With anti-windup (clamping)')
    axes[0].set_ylabel('Position [cm]')
    axes[0].set_title('Without AW: integrator winds up -> massive overshoot after saturation ends')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t * 1000, u_naw, color='crimson',  lw=0.9, label='Without AW')
    axes[1].plot(t * 1000, u_aw,  color='seagreen', lw=0.9, label='With AW')
    axes[1].axhline( u_limit, color='gray', ls='--', lw=0.8, label=f'+/-{u_limit} N limit')
    axes[1].axhline(-u_limit, color='gray', ls='--', lw=0.8)
    axes[1].set_ylabel('Control force [N]')
    axes[1].set_xlabel('Time [ms]')
    axes[1].set_title('Control effort -- AW prevents runaway integrator')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save(fig, '04_antiwindup.png')
    print()


# ==============================================================================
# PART 5 -- Disturbance rejection
# ==============================================================================

def part5_disturbance_rejection(p):
    print("=" * 60)
    print("PART 5 -- Disturbance Rejection")
    print("=" * 60)
    print("  A step disturbance force is injected mid-simulation.")
    print("  P-only: cannot reject (no integral) -- permanent offset remains.")
    print("  PI/PID: integral term drives error to zero.")
    print()

    dt       = 0.001
    T        = 5.0
    n        = int(T / dt)
    t        = np.arange(n) * dt
    step_idx = n // 10
    r_val    = 0.05
    dist_idx = n // 2
    dist_amp = 5.0   # 5 N disturbance force

    r = np.zeros(n)
    r[step_idx:] = r_val

    disturbance = np.zeros(n)
    disturbance[dist_idx:] = dist_amp

    controllers = {
        "P only":  PIDGains(Kp=60.0, Ki=0.0,   Kd=0.0),
        "PI":      PIDGains(Kp=60.0, Ki=120.0,  Kd=0.0),
        "PID":     PIDGains(Kp=60.0, Ki=120.0,  Kd=0.8, N=50.0),
    }
    colors = {"P only": "steelblue", "PI": "darkorange", "PID": "crimson"}

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(
        f"Disturbance Rejection -- {dist_amp} N step disturbance at t={dist_idx*dt*1000:.0f} ms",
        fontsize=12, fontweight='bold'
    )

    axes[0].plot(t * 1000, r * 100, 'k:', lw=1.0, label='Reference')
    axes[0].axvline(dist_idx * dt * 1000, color='purple', ls=':', lw=0.9,
                    label='Disturbance start')

    for name, gains in controllers.items():
        pid = DiscretePID(gains, dt=dt)
        pos, _, u_arr = simulate_closed_loop(p, pid, r, dt, disturbance=disturbance)
        ss_err = abs(r_val - np.mean(pos[int(0.9 * n):]))
        label = f"{name}  [SS error post-dist = {ss_err*1000:.2f} mm]"
        axes[0].plot(t * 1000, pos * 100, color=colors[name], lw=1.3, label=label)
        axes[1].plot(t * 1000, u_arr, color=colors[name], lw=0.9, label=name)

    axes[0].set_ylabel('Position [cm]')
    axes[0].set_title('P cannot reject disturbance -- PI/PID drive error back to zero')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_ylabel('Control force [N]')
    axes[1].set_xlabel('Time [ms]')
    axes[1].set_title('Control effort -- PI/PID increase force to cancel disturbance')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save(fig, '05_disturbance_rejection.png')
    print()


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    print("\n" + "=" * 60)
    print("  PID Control Refresher -- Mass-Spring-Damper Demo")
    print("  github.com/ViswanathDas/pid-control-refresher")
    print("=" * 60 + "\n")

    p = part1_system_characterisation()
    part2_p_pi_pid_comparison(p)
    part3_gain_sweep(p)
    part4_antiwindup(p)
    part5_disturbance_rejection(p)

    print("=" * 60)
    print("  Done. All plots saved to: plots/")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
