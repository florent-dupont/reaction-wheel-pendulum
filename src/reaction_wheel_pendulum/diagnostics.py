"""Recovery telemetry distinguishing controller errors from physical limits."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class RecoveryDiagnostics:
    dt: float
    hold_seconds: float = 1.0
    active: bool = False
    elapsed_steps: int = 0
    upright_steps: int = 0
    wheel_saturated_steps: int = 0
    torque_saturated_steps: int = 0
    friction_energy: float = 0.0
    absolute_motor_work: float = 0.0
    max_wheel_fraction: float = 0.0
    recovery_times: list[float] = field(default_factory=list)
    last_status: str = "UPRIGHT"

    @property
    def hold_steps(self) -> int:
        return max(1, round(self.hold_seconds / self.dt))

    def _start(self) -> None:
        self.active = True
        self.elapsed_steps = 0
        self.upright_steps = 0
        self.wheel_saturated_steps = 0
        self.torque_saturated_steps = 0
        self.friction_energy = 0.0
        self.absolute_motor_work = 0.0
        self.max_wheel_fraction = 0.0

    def update(self, info: dict[str, Any]) -> str:
        uprightness = float(info["uprightness"])
        if not self.active and uprightness < 0.5:
            self._start()
        if not self.active:
            self.last_status = "UPRIGHT"
            return self.last_status

        self.elapsed_steps += 1
        wheel_fraction = abs(float(info["wheel_speed_fraction"]))
        torque_fraction = abs(float(info["torque_fraction"]))
        self.max_wheel_fraction = max(self.max_wheel_fraction, wheel_fraction)
        self.wheel_saturated_steps += int(wheel_fraction >= 0.9)
        self.torque_saturated_steps += int(torque_fraction >= 0.98)
        self.friction_energy += float(info["rotational_friction_power"]) * self.dt
        self.absolute_motor_work += abs(float(info["motor_power"])) * self.dt

        self.upright_steps = self.upright_steps + 1 if uprightness > 0.95 else 0
        if self.upright_steps >= self.hold_steps:
            self.recovery_times.append(self.elapsed_steps * self.dt)
            self.active = False
            self.last_status = "RECOVERED"
            return self.last_status

        elapsed = self.elapsed_steps * self.dt
        wheel_ratio = self.wheel_saturated_steps / self.elapsed_steps
        torque_ratio = self.torque_saturated_steps / self.elapsed_steps
        dissipation_ratio = self.friction_energy / max(self.absolute_motor_work, 1e-9)
        if wheel_fraction >= 0.9 or (elapsed >= 5.0 and wheel_ratio >= 0.1):
            status = "PHYSICS: WHEEL MOMENTUM SATURATED"
        elif elapsed >= 5.0 and dissipation_ratio >= 0.5 and torque_ratio >= 0.4:
            status = "PHYSICS: FRICTION-DOMINATED"
        elif elapsed >= 5.0 and torque_ratio >= 0.7:
            status = "PHYSICS: MOTOR TORQUE/ENERGY LIMITED"
        elif elapsed >= 8.0:
            status = "CONTROL/RL DEFECT LIKELY"
        else:
            status = "RECOVERY IN PROGRESS"
        self.last_status = status
        return status

    @staticmethod
    def wheel_bar(fraction: float, width: int = 25) -> str:
        fraction = float(np.clip(fraction, -1.0, 1.0))
        center = width // 2
        marker = int(round(center + fraction * center))
        cells = ["·"] * width
        cells[center] = "|"
        cells[max(0, min(width - 1, marker))] = "●"
        return "".join(cells)

    def format_live(self, info: dict[str, Any]) -> str:
        wheel_speed = float(info["wheel_speed"])
        wheel_fraction = float(info["wheel_speed_fraction"])
        torque_fraction = float(info["torque_fraction"])
        energy_error = float(info["pendulum_energy_error"])
        return (
            f"wheel {self.wheel_bar(wheel_fraction)} {wheel_speed:+6.1f} rad/s "
            f"({100 * abs(wheel_fraction):3.0f}%) | "
            f"torque {100 * abs(torque_fraction):3.0f}% | "
            f"dE {energy_error:+6.1f} J | {self.last_status}"
        )

    def summary(self) -> str:
        if not self.recovery_times:
            return f"No sustained recovery; last assessment: {self.last_status}."
        return (
            f"{len(self.recovery_times)} sustained recoveries; median "
            f"{np.median(self.recovery_times):.2f} s; last assessment: "
            f"{self.last_status}."
        )

