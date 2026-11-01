"""Pins the disturbance rejection result quoted in the README."""
import pytest
import motor_control_demo as demo
from src.motor import DCMotorParams


@pytest.fixture(scope="module")
def summary():
    return demo.part4_disturbance_rejection(DCMotorParams())


def test_cascade_beats_single_loop_p_about_11x(summary):
    ratio = summary["P"]["peak_dev_deg"] / summary["Cascade"]["peak_dev_deg"]
    assert ratio == pytest.approx(11.0, rel=0.05)


def test_cascade_beats_single_loop_pid(summary):
    assert summary["Cascade"]["peak_dev_deg"] < summary["PID"]["peak_dev_deg"]


def test_p_only_keeps_steady_state_error(summary):
    assert summary["P"]["recovery_ms"] == float("inf")


def test_integral_controllers_recover(summary):
    assert summary["Cascade"]["recovery_ms"] < 100
    assert summary["PID"]["recovery_ms"] < 1000
