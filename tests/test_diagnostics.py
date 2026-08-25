from reaction_wheel_pendulum.diagnostics import RecoveryDiagnostics


def info(**overrides: float) -> dict[str, float]:
    values = {
        "uprightness": -1.0,
        "wheel_speed": 0.0,
        "wheel_speed_fraction": 0.0,
        "torque_fraction": 0.0,
        "rotational_friction_power": 0.0,
        "motor_power": 1.0,
        "pendulum_energy_error": -40.0,
    }
    values.update(overrides)
    return values


def test_wheel_saturation_is_identified() -> None:
    diagnostics = RecoveryDiagnostics(dt=0.02)
    status = diagnostics.update(
        info(wheel_speed=95.0, wheel_speed_fraction=0.95)
    )
    assert status == "PHYSICS: WHEEL MOMENTUM SATURATED"


def test_long_unsaturated_failure_is_controller_likely() -> None:
    diagnostics = RecoveryDiagnostics(dt=0.02)
    for _ in range(401):
        status = diagnostics.update(info())
    assert status == "CONTROL/RL DEFECT LIKELY"


def test_sustained_upright_state_records_recovery() -> None:
    diagnostics = RecoveryDiagnostics(dt=0.02, hold_seconds=0.06)
    diagnostics.update(info())
    upright = info(uprightness=1.0, pendulum_energy_error=0.0)
    diagnostics.update(upright)
    diagnostics.update(upright)
    assert diagnostics.update(upright) == "RECOVERED"
    assert len(diagnostics.recovery_times) == 1

