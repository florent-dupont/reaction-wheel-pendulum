"""MuJoCo/Gymnasium environment for an internally actuated pendulum."""

from __future__ import annotations

import time
from dataclasses import dataclass
from importlib.resources import as_file, files
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


@dataclass(frozen=True)
class PlantProperties:
    """Physical quantities derived directly from the loaded MuJoCo model."""

    locked_inertia: float
    upright_energy: float
    motor_torque_limit: float


class ReactionWheelPendulumEnv(gym.Env[np.ndarray, np.ndarray]):
    """Swing up a pendulum using torque from an internal reaction wheel.

    The agent controls one normalized motor command. The carriage actuator is an
    external disturbance source and is never part of the agent action. Pendulum
    angle zero is hanging; the observation represents angle relative to upright.

    Observation: ``[sin(error), cos(error), body_rate, wheel_rate,
    carriage_position, carriage_velocity, carriage_acceleration]``.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}
    _velocity_observation_limit = 100.0

    def __init__(
        self,
        render_mode: str | None = None,
        frame_skip: int = 10,
        reset_mode: str = "hanging",
        reset_noise: float = 0.02,
        max_wheel_speed: float = 100.0,
        random_angle_range: float = np.pi,
        terminate_on_fall: bool = False,
        fall_angle: float = 0.7,
        moving_base: bool = False,
        base_position_limit: float = 0.5,
        base_acceleration_limit: float = 1.0,
        base_jerk_limit: float = 6.0,
        base_velocity_limit: float = 1.0,
        base_goal_kp: float = 4.0,
        base_goal_kd: float = 3.0,
        keyboard_step: float = 0.15,
    ) -> None:
        super().__init__()
        if render_mode not in {None, *self.metadata["render_modes"]}:
            raise ValueError(f"Unsupported render mode: {render_mode}")
        if reset_mode not in {"hanging", "upright", "random", "recovery"}:
            raise ValueError(f"Unsupported reset mode: {reset_mode}")
        if frame_skip < 1:
            raise ValueError("frame_skip must be positive")
        if min(
            max_wheel_speed,
            base_position_limit,
            base_acceleration_limit,
            base_jerk_limit,
            base_velocity_limit,
        ) <= 0:
            raise ValueError("Physical limits must be positive")

        resource = files("reaction_wheel_pendulum.assets").joinpath("model.xml")
        with as_file(resource) as model_path:
            self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)

        self.render_mode = render_mode
        self.frame_skip = frame_skip
        self.reset_mode = reset_mode
        self.reset_noise = reset_noise
        self.max_wheel_speed = max_wheel_speed
        self.random_angle_range = random_angle_range
        self.terminate_on_fall = terminate_on_fall
        self.fall_angle = fall_angle
        self.moving_base = moving_base
        self.base_position_limit = base_position_limit
        self.base_acceleration_limit = base_acceleration_limit
        self.base_jerk_limit = base_jerk_limit
        self.base_velocity_limit = base_velocity_limit
        self.base_goal_kp = base_goal_kp
        self.base_goal_kd = base_goal_kd
        self.keyboard_step = keyboard_step
        self.dt = self.model.opt.timestep * frame_skip
        self.metadata = {**self.metadata, "render_fps": round(1.0 / self.dt)}

        self.base_qpos, self.base_dof = self._joint_addresses("base_slide")
        self.pivot_qpos, self.pivot_dof = self._joint_addresses("pivot")
        self.wheel_qpos, self.wheel_dof = self._joint_addresses("wheel_joint")
        self.wheel_actuator = self._id(
            mujoco.mjtObj.mjOBJ_ACTUATOR, "wheel_motor"
        )
        self.base_actuator = self._id(
            mujoco.mjtObj.mjOBJ_ACTUATOR, "base_position"
        )
        self.gauge_site = self._id(
            mujoco.mjtObj.mjOBJ_SITE, "wheel_speed_gauge_fill"
        )
        self.properties = self._derive_properties()

        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.array(
                [
                    -1.0,
                    -1.0,
                    -self._velocity_observation_limit,
                    -self._velocity_observation_limit,
                    -0.6,
                    -10.0,
                    -base_acceleration_limit,
                ],
                dtype=np.float32,
            ),
            high=np.array(
                [
                    1.0,
                    1.0,
                    self._velocity_observation_limit,
                    self._velocity_observation_limit,
                    0.6,
                    10.0,
                    base_acceleration_limit,
                ],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )

        self._renderer: mujoco.Renderer | None = None
        self._viewer: Any = None
        self._last_render_time: float | None = None
        self._base_goal = 0.0
        self._base_target = 0.0
        self._base_target_velocity = 0.0
        self._base_acceleration = 0.0
        self._base_acceleration_goal = 0.0
        self._disturbance_steps = 0
        self._disturbance_scale = 1.0
        self._previous_abs_error = np.pi
        self._applied_torque = 0.0

    def _id(self, object_type: mujoco.mjtObj, name: str) -> int:
        object_id = mujoco.mj_name2id(self.model, object_type, name)
        if object_id < 0:
            raise ValueError(f"MuJoCo object not found: {name}")
        return object_id

    def _joint_addresses(self, name: str) -> tuple[int, int]:
        joint_id = self._id(mujoco.mjtObj.mjOBJ_JOINT, name)
        return (
            int(self.model.jnt_qposadr[joint_id]),
            int(self.model.jnt_dofadr[joint_id]),
        )

    def _derive_properties(self) -> PlantProperties:
        """Measure inertia and gravitational energy instead of duplicating XML."""
        data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, data)
        mass_matrix = np.empty((self.model.nv, self.model.nv), dtype=np.float64)
        mujoco.mj_fullM(self.model, data, mass_matrix)
        locked_inertia = float(mass_matrix[self.pivot_dof, self.pivot_dof])

        potential = []
        gravity = abs(float(self.model.opt.gravity[2]))
        for angle in (0.0, np.pi):
            data.qpos[self.pivot_qpos] = angle
            mujoco.mj_forward(self.model, data)
            potential.append(
                sum(
                    float(self.model.body_mass[body_id])
                    * gravity
                    * float(data.xipos[body_id, 2])
                    for body_id in range(1, self.model.nbody)
                )
            )
        upright_energy = potential[1] - potential[0]
        torque_limit = float(
            self.model.actuator_ctrlrange[self.wheel_actuator, 1]
        )
        return PlantProperties(locked_inertia, upright_energy, torque_limit)

    def upright_error(self) -> float:
        """Return wrapped pendulum angle relative to upright in radians."""
        angle = float(self.data.qpos[self.pivot_qpos])
        return float((angle - np.pi + np.pi) % (2.0 * np.pi) - np.pi)

    def _observation(self) -> np.ndarray:
        error = self.upright_error()
        return np.array(
            [
                np.sin(error),
                np.cos(error),
                np.clip(
                    self.data.qvel[self.pivot_dof],
                    -self._velocity_observation_limit,
                    self._velocity_observation_limit,
                ),
                np.clip(
                    self.data.qvel[self.wheel_dof],
                    -self._velocity_observation_limit,
                    self._velocity_observation_limit,
                ),
                self.data.qpos[self.base_qpos],
                self.data.qvel[self.base_dof],
                self._base_acceleration,
            ],
            dtype=np.float32,
        )

    def set_base_goal(self, position: float) -> None:
        """Set a bounded carriage goal for interactive disturbances."""
        self._base_goal = float(
            np.clip(position, -self.base_position_limit, self.base_position_limit)
        )

    @property
    def viewer_running(self) -> bool:
        return self._viewer is None or bool(self._viewer.is_running())

    def _advance_base(self) -> None:
        if self.moving_base:
            if self._disturbance_steps <= 0:
                limit = self.base_acceleration_limit * self._disturbance_scale
                self._base_acceleration_goal = float(
                    self.np_random.uniform(-limit, limit)
                )
                self._disturbance_steps = max(
                    1, round(self.np_random.uniform(0.5, 2.0) / self.dt)
                )
            desired_jerk = (
                self._base_acceleration_goal - self._base_acceleration
            ) / self.dt
            self._disturbance_steps -= 1
        else:
            desired_acceleration = np.clip(
                self.base_goal_kp * (self._base_goal - self._base_target)
                - self.base_goal_kd * self._base_target_velocity,
                -self.base_acceleration_limit,
                self.base_acceleration_limit,
            )
            desired_jerk = (
                float(desired_acceleration) - self._base_acceleration
            ) / self.dt

        jerk = float(
            np.clip(desired_jerk, -self.base_jerk_limit, self.base_jerk_limit)
        )
        self._base_acceleration = float(
            np.clip(
                self._base_acceleration + jerk * self.dt,
                -self.base_acceleration_limit,
                self.base_acceleration_limit,
            )
        )
        self._base_target_velocity = float(
            np.clip(
                self._base_target_velocity + self._base_acceleration * self.dt,
                -self.base_velocity_limit,
                self.base_velocity_limit,
            )
        )
        self._base_target += self._base_target_velocity * self.dt
        if abs(self._base_target) >= self.base_position_limit:
            sign = float(np.sign(self._base_target))
            self._base_target = sign * self.base_position_limit
            self._base_target_velocity = -sign * max(
                0.0, -sign * self._base_target_velocity
            )
            if self.moving_base:
                self._base_acceleration_goal = -sign * abs(
                    self._base_acceleration_goal
                )
        self.data.ctrl[self.base_actuator] = self._base_target

    def _key_callback(self, keycode: int) -> None:
        if keycode == 263:  # left
            self.set_base_goal(self._base_goal - self.keyboard_step)
        elif keycode == 262:  # right
            self.set_base_goal(self._base_goal + self.keyboard_step)
        elif keycode == 264:  # down
            self.set_base_goal(0.0)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        options = options or {}
        mode = str(options.get("mode", self.reset_mode))
        if mode not in {"hanging", "upright", "random", "recovery"}:
            raise ValueError(f"Unsupported reset mode: {mode}")
        recovery_reset = mode == "recovery"
        if recovery_reset:
            mode = str(
                self.np_random.choice(
                    ("hanging", "random", "upright"), p=(0.45, 0.30, 0.25)
                )
            )

        if mode == "random":
            center = np.pi + self.np_random.uniform(
                -self.random_angle_range, self.random_angle_range
            )
        else:
            center = np.pi if mode == "upright" else 0.0

        if recovery_reset and self.moving_base:
            self._base_target = float(
                self.np_random.uniform(
                    -0.8 * self.base_position_limit,
                    0.8 * self.base_position_limit,
                )
            )
            self._base_target_velocity = float(
                self.np_random.uniform(
                    -0.5 * self.base_velocity_limit,
                    0.5 * self.base_velocity_limit,
                )
            )
            self._base_acceleration = float(
                self.np_random.uniform(
                    -0.5 * self.base_acceleration_limit,
                    0.5 * self.base_acceleration_limit,
                )
            )
        else:
            self._base_target = 0.0
            self._base_target_velocity = 0.0
            self._base_acceleration = 0.0

        noise = self.reset_noise
        self.data.qpos[self.base_qpos] = self._base_target
        self.data.qpos[self.pivot_qpos] = center + self.np_random.uniform(
            -noise, noise
        )
        self.data.qpos[self.wheel_qpos] = self.np_random.uniform(-noise, noise)
        self.data.qvel[self.base_dof] = self._base_target_velocity
        if recovery_reset:
            self.data.qvel[self.pivot_dof] = self.np_random.uniform(-3.0, 3.0)
            self.data.qvel[self.wheel_dof] = self.np_random.uniform(-40.0, 40.0)
        else:
            self.data.qvel[self.pivot_dof] = self.np_random.uniform(-noise, noise)
            self.data.qvel[self.wheel_dof] = self.np_random.uniform(-noise, noise)

        self._base_goal = 0.0
        self._base_acceleration_goal = self._base_acceleration
        self._disturbance_steps = 0
        self._disturbance_scale = (
            float(self.np_random.uniform(0.4, 1.0)) if self.moving_base else 1.0
        )
        self._applied_torque = 0.0
        self.data.ctrl[self.wheel_actuator] = 0.0
        self.data.ctrl[self.base_actuator] = self._base_target
        mujoco.mj_forward(self.model, self.data)
        self._previous_abs_error = abs(self.upright_error())
        self._update_gauge(float(self.data.qvel[self.wheel_dof]))
        observation = self._observation()
        info = self._info(observation, recovery_progress=0.0)
        if self.render_mode == "human":
            self.render()
        return observation, info

    def _info(
        self, observation: np.ndarray, recovery_progress: float
    ) -> dict[str, Any]:
        body_rate = float(self.data.qvel[self.pivot_dof])
        wheel_rate = float(self.data.qvel[self.wheel_dof])
        wheel_fraction = wheel_rate / self.max_wheel_speed
        torque_fraction = self._applied_torque / self.properties.motor_torque_limit
        friction_power = (
            self.model.dof_damping[self.pivot_dof] * body_rate**2
            + self.model.dof_damping[self.wheel_dof] * wheel_rate**2
            + self.model.dof_frictionloss[self.pivot_dof] * abs(body_rate)
            + self.model.dof_frictionloss[self.wheel_dof] * abs(wheel_rate)
        )
        pendulum_energy = (
            0.5 * self.properties.locked_inertia * body_rate**2
            + 0.5 * self.properties.upright_energy * (1.0 + float(observation[1]))
        )
        return {
            "uprightness": float(observation[1]),
            "upright_error": self.upright_error(),
            "body_angle": float(self.data.qpos[self.pivot_qpos]),
            "body_rate": body_rate,
            "wheel_speed": wheel_rate,
            "wheel_speed_fraction": wheel_fraction,
            "wheel_speed_saturated": abs(wheel_fraction) >= 0.9,
            "torque": self._applied_torque,
            "torque_fraction": torque_fraction,
            "torque_saturated": abs(torque_fraction) >= 0.98,
            "motor_power": self._applied_torque * wheel_rate,
            "rotational_friction_power": float(friction_power),
            "pendulum_energy": pendulum_energy,
            "pendulum_energy_error": pendulum_energy
            - self.properties.upright_energy,
            "base_position": float(self.data.qpos[self.base_qpos]),
            "base_velocity": float(self.data.qvel[self.base_dof]),
            "base_target": self._base_target,
            "base_goal": self._base_goal,
            "base_acceleration_command": self._base_acceleration,
            "recovery_progress": recovery_progress,
        }

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        command = np.asarray(action, dtype=np.float32)
        if command.shape != (1,):
            raise ValueError(f"Expected action shape (1,), got {command.shape}")
        normalized = float(np.clip(command[0], -1.0, 1.0))
        torque = normalized * self.properties.motor_torque_limit
        wheel_speed = float(self.data.qvel[self.wheel_dof])
        if (wheel_speed >= self.max_wheel_speed and torque > 0.0) or (
            wheel_speed <= -self.max_wheel_speed and torque < 0.0
        ):
            torque = 0.0
        self._applied_torque = torque
        self.data.ctrl[self.wheel_actuator] = torque
        self._advance_base()
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)

        observation = self._observation()
        error = self.upright_error()
        recovery_progress = self._previous_abs_error - abs(error)
        self._previous_abs_error = abs(error)
        body_rate = float(self.data.qvel[self.pivot_dof])
        wheel_rate = float(self.data.qvel[self.wheel_dof])
        reward = -(
            error**2
            + 0.05 * body_rate**2
            + 0.05 * (wheel_rate / self.max_wheel_speed) ** 2
            + 0.001 * normalized**2
        ) + 10.0 * recovery_progress + float(observation[1] > 0.95)

        info = self._info(observation, recovery_progress)
        invalid = not np.isfinite(observation).all()
        fell = self.terminate_on_fall and abs(error) > self.fall_angle
        terminated = bool(invalid or fell)
        self._update_gauge(wheel_rate)
        if self.render_mode == "human":
            self.render()
        return observation, float(reward), terminated, False, info

    def _update_gauge(self, wheel_speed: float) -> None:
        fraction = float(np.clip(wheel_speed / self.max_wheel_speed, -1.0, 1.0))
        self.model.site_size[self.gauge_site, 0] = max(0.003, 0.15 * abs(fraction))
        magnitude = abs(fraction)
        color = (
            (0.95, 0.15, 0.12, 1.0)
            if magnitude >= 0.9
            else (0.95, 0.65, 0.10, 1.0)
            if magnitude >= 0.7
            else (0.20, 0.80, 0.35, 1.0)
        )
        self.model.site_rgba[self.gauge_site] = color

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data, camera="tracking")
            return self._renderer.render()
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer

                self._viewer = viewer.launch_passive(
                    self.model, self.data, key_callback=self._key_callback
                )
                self._last_render_time = time.monotonic()
            elif self._last_render_time is not None:
                elapsed = time.monotonic() - self._last_render_time
                time.sleep(max(0.0, self.dt - elapsed))
            self._viewer.sync()
            self._last_render_time = time.monotonic()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
            self._last_render_time = None
