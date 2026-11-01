# PID Control Refresher

[![tests](https://github.com/ViswanathDas/pid-control-refresher/actions/workflows/tests.yml/badge.svg)](https://github.com/ViswanathDas/pid-control-refresher/actions/workflows/tests.yml)

Two standalone demos covering PID fundamentals and a realistic multi-domain system. A refresher on PID design, from fundamentals to cascade control and gain scheduling.

## Demos

### 1. Mass-Spring-Damper (`notebooks/pid_demo.py`)

Five demonstrations on a 2nd-order mechanical plant:

1. **Open-loop characterisation** — natural frequency, damping ratio, free oscillation vs. forced step response
2. **P vs PI vs PID comparison** — side-by-side step response with settling time, overshoot, and steady-state error metrics
3. **Proportional gain sweep** — visualises the trade-off from sluggish (low Kp) to oscillatory (high Kp)
4. **Anti-windup demonstration** — shows integrator windup under actuator saturation and how clamping fixes it
5. **Disturbance rejection** — step disturbance applied mid-simulation; P-only cannot reject, PI/PID drive error to zero

```bash
python notebooks/pid_demo.py
```

---

### 2. DC Motor Position Control (`notebooks/motor_control_demo.py`)

Full position control loop on a 3rd-order armature-controlled DC motor (electrical + mechanical + kinematic). Five demonstrations:

1. **Open-loop characterisation** — armature current transient, velocity ramp-up, position drift, Bode plots of position and velocity transfer functions
2. **P vs PI vs PID position control** — shows why derivative is essential for a plant with an integrating pole
3. **Cascade control** — inner velocity PI loop + outer position P loop vs. single-loop PID; why cascade handles torque disturbances better
4. **Disturbance rejection** — load torque step applied to shaft at steady-state hold; P vs PID vs cascade
5. **Gain scheduling** — stiction model at low speed, gain switching on `|omega|`; scheduled gains outperform a fixed compromise

```bash
python notebooks/motor_control_demo.py
```

---

## Key Result: disturbance rejection (DC motor, servo hold at 90 deg)

A 90 mN·m load torque (30 percent of stall) is applied at t = 1000 ms.

| Controller | Peak deviation | Recovery to the 2% band |
|---|---|---|
| P (single loop) | 22.41 deg | not recovered, steady-state error remains |
| PID (single loop) | 11.37 deg | 944 ms |
| Cascade (velocity PI inside, position P outside) | 2.04 deg | 37 ms |

The cascade structure cuts the peak deviation about 11 times against a single-loop P controller and about 5.6 times against a single-loop PID, because the inner velocity loop reacts to the torque before it shows up as a position error. All results are from simulation.

---

## Quick Start

```bash
pip install -r requirements.txt
python notebooks/pid_demo.py
python notebooks/motor_control_demo.py
```

Plots are saved to `plots/`.

Run the tests (they pin the numbers above):

```bash
pip install pytest
pytest tests/ -q
```

---

## System Models

### Mass-Spring-Damper

```
m·x'' + c·x' + k·x = F(t)

Parameters:  m = 1.0 kg, k = 100 N/m, c = 2.0 N·s/m
ωn = 10 rad/s,  ζ = 0.10  (underdamped)
```

### DC Motor (armature-controlled)

```
Electrical:   L·di/dt  = V − R·i − Ke·ω
Mechanical:   J·dω/dt  = Kt·i − b·ω − T_load
Kinematic:    dθ/dt    = ω

State: x = [i, ω, θ]    Input: V (voltage)    Output: θ (position)

Parameters (small servo, Maxon RE-25 class):
  R = 2.0 Ω,  L = 5 mH,  Kt = Ke = 0.05,  J = 8e-5 kg·m²,  b = 5e-4 N·m·s/rad

Position transfer function:
  θ(s)/V(s) = Kt / [L·J·s³ + (L·b + R·J)·s² + (R·b + Kt·Ke)·s]

Three poles: two from dynamics (electrical + mechanical) + one integrator at s=0.
```

---

## Project Structure

```
pid-control-refresher/
├── notebooks/
│   ├── pid_demo.py            ← mass-spring-damper demo
│   └── motor_control_demo.py  ← DC motor position control demo
├── src/
│   ├── system.py              ← MSD model, ZOH discretisation
│   ├── motor.py               ← DC motor 3-state model, transfer functions, cascade gains
│   ├── pid.py                 ← DiscretePID + tuning helpers
│   └── metrics.py             ← step response metrics + table printer
├── plots/                     ← output plots (auto-created)
└── requirements.txt
```

---

## Key Engineering Points

**Why is the DC motor position plant 3rd order?**
The armature inductance L adds an electrical pole. Even if L is small (tau_e << tau_m), neglecting it gives a 2nd-order approximation that can fail at high bandwidth. The full 3-state model (current, velocity, position) is needed when the electrical time constant is within a decade of the mechanical one.

**Why is there an integrator in the position plant?**
The kinematic equation dθ/dt = ω means position is the integral of velocity. This gives a pole at s = 0 in θ(s)/V(s). With P-only control, this integrator can eliminate steady-state error to a step *in theory* -- but only if the closed-loop is stable, which requires careful gain selection.

**Why cascade for motor control?**
A torque disturbance enters at the mechanical equation (inner loop), not the position equation (outer loop). A single-loop position PID must wait for the position to deviate before responding. An inner velocity loop rejects the disturbance one loop earlier, limiting position excursion. This is why industrial servo drives always cascade: current loop -> velocity loop -> position loop.

**Why gain scheduling for low-speed precision?**
Static friction (stiction) creates a deadband: the motor does not move until torque exceeds the breakaway threshold. A PID tuned for high-speed motion has too low a gain to overcome stiction reliably, leading to limit cycles near the target. Scheduling to higher gains below a velocity threshold -- combined with integral action -- breaks through friction and eliminates the deadband oscillation.

**Why derivative on measurement?**
If the setpoint changes by a step, `de/dt = dr/dt − dy/dt`. Without the on-measurement convention, the derivative term sees an instantaneous spike at the setpoint step ("derivative kick"), producing a large unnecessary voltage pulse. Differentiating only the measurement avoids this.

**Why anti-windup matters?**
When the voltage saturates (±12 V limit reached), if the integrator keeps accumulating, it winds up to a large value. When the motor finally responds, the excess integral causes overshoot. Clamping stops accumulation when the output is saturated.
