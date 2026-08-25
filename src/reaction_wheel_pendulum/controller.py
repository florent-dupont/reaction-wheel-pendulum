"""Physics-informed swing-up controller and bounded residual-RL interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from reaction_wheel_pendulum.env import ReactionWheelPendulumEnv


@dataclass(frozen=True)
class ControllerConfig:
    """Controller design parameters.

    The local gains use state ``[upright error, body rate, wheel rate]`` and
    were obtained for the packaged plant around its upright equilibrium. The
    motor limit and energy quantities come from the loaded model, not this
    configuration.
    """

    capture_angle: float = 0.35
    capture_rate: float = 3.0
    local_gains: tuple[float, float, float] = (-129.0204, -38.1556, -0.2766)
    upright_residual_authority: float = 0.15
    fallen_residual_authority: float = 0.50


class SwingUpController:
    """Energy shaping away from upright and local feedback near upright."""

    def __init__(
        self,
        locked_inertia: float,
        upright_energy: float,
        torque_limit: float,
        config: ControllerConfig | None = None,
    ) -> None:
        self.locked_inertia = locked_inertia
        self.upright_energy = upright_energy
        self.torque_limit = torque_limit
        self.config = config or ControllerConfig()
        self._local_gains = np.asarray(self.config.local_gains, dtype=np.float64)

    @classmethod
    def from_env(
        cls,
        env: ReactionWheelPendulumEnv,
        config: ControllerConfig | None = None,
    ) -> SwingUpController:
        properties = env.properties
        return cls(
            properties.locked_inertia,
            properties.upright_energy,
            properties.motor_torque_limit,
            config,
        )

    def action(self, observation: np.ndarray) -> np.ndarray:
        """Return one normalized motor command in ``[-1, 1]``."""
        state = np.asarray(observation, dtype=np.float64)
        if state.shape[0] < 4:
            raise ValueError("Observation must contain angle and velocity state")
        error = float(np.arctan2(state[0], state[1]))
        body_rate = float(state[2])
        wheel_rate = float(state[3])
        if (
            abs(error) < self.config.capture_angle
            and abs(body_rate) < self.config.capture_rate
        ):
            local_state = np.array([error, body_rate, wheel_rate])
            torque = float(-self._local_gains @ local_state)
        else:
            pendulum_energy = (
                0.5 * self.locked_inertia * body_rate**2
                + 0.5 * self.upright_energy * (1.0 + np.cos(error))
            )
            direction = np.sign(body_rate) if abs(body_rate) > 0.02 else 1.0
            torque = -(self.upright_energy - pendulum_energy) * direction
        return np.array(
            [np.clip(torque / self.torque_limit, -1.0, 1.0)],
            dtype=np.float32,
        )

    def residual_authority(self, observation: np.ndarray) -> float:
        """Open learned authority smoothly as the pendulum leaves upright."""
        uprightness = float(np.asarray(observation)[1])
        fallen_fraction = 0.5 * (1.0 - uprightness)
        return float(
            self.config.upright_residual_authority
            + (
                self.config.fallen_residual_authority
                - self.config.upright_residual_authority
            )
            * fallen_fraction
        )

    def combine(
        self, observation: np.ndarray, residual_action: np.ndarray
    ) -> np.ndarray:
        """Add a learned correction without bypassing the motor command bound."""
        residual = np.asarray(residual_action, dtype=np.float32)
        if residual.shape != (1,):
            raise ValueError(f"Expected residual shape (1,), got {residual.shape}")
        action = self.action(observation)
        action += self.residual_authority(observation) * np.clip(
            residual, -1.0, 1.0
        )
        return np.clip(action, -1.0, 1.0)


class ResidualController(
    gym.Wrapper[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
):
    """Gym wrapper exposing residual actions to an RL algorithm."""

    def __init__(
        self,
        env: gym.Env[np.ndarray, np.ndarray],
        controller: SwingUpController | None = None,
    ) -> None:
        super().__init__(env)
        base = env.unwrapped
        if not isinstance(base, ReactionWheelPendulumEnv):
            raise TypeError("ResidualController requires ReactionWheelPendulumEnv")
        self.controller = controller or SwingUpController.from_env(base)
        self._observation: np.ndarray | None = None

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        observation, info = self.env.reset(**kwargs)
        self._observation = observation
        return observation, info

    def step(
        self, residual_action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._observation is None:
            raise RuntimeError("reset() must be called before step()")
        nominal = self.controller.action(self._observation)
        applied = self.controller.combine(self._observation, residual_action)
        observation, reward, terminated, truncated, info = self.env.step(applied)
        info.update(
            nominal_action=float(nominal[0]),
            residual_action=float(np.asarray(residual_action).item()),
            residual_authority=self.controller.residual_authority(self._observation),
            applied_action=float(applied[0]),
        )
        self._observation = observation
        return observation, reward, terminated, truncated, info

