import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from reaction_wheel_pendulum import ReactionWheelPendulumEnv


def test_environment_passes_gymnasium_checker() -> None:
    env = ReactionWheelPendulumEnv()
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_reset_is_deterministic_and_hanging() -> None:
    env = ReactionWheelPendulumEnv()
    try:
        first, _ = env.reset(seed=7)
        second, _ = env.reset(seed=7)
        np.testing.assert_array_equal(first, second)
        assert first[1] < -0.99
    finally:
        env.close()


def test_model_properties_are_derived_correctly() -> None:
    env = ReactionWheelPendulumEnv(reset_noise=0.0)
    try:
        assert env.properties.locked_inertia == pytest.approx(2.1210943, rel=1e-6)
        assert env.properties.upright_energy == pytest.approx(48.37354, rel=1e-6)
        assert env.properties.motor_torque_limit == pytest.approx(2.0)
    finally:
        env.close()


def test_internal_motor_reacts_on_body() -> None:
    env = ReactionWheelPendulumEnv(reset_noise=0.0, frame_skip=1)
    try:
        env.reset(seed=0)
        env.model.opt.gravity[:] = 0.0
        _, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))
        assert info["wheel_speed"] > 0.0
        assert env.data.qvel[env.pivot_dof] < 0.0
    finally:
        env.close()


def test_internal_motor_conserves_generalized_angular_momentum() -> None:
    env = ReactionWheelPendulumEnv(reset_noise=0.0, frame_skip=1)
    try:
        env.reset(seed=0)
        env.model.opt.gravity[:] = 0.0
        env.model.dof_damping[:] = 0.0
        env.model.dof_frictionloss[:] = 0.0
        env.model.actuator_gainprm[env.base_actuator, :] = 0.0
        env.model.actuator_biasprm[env.base_actuator, :] = 0.0
        env.data.qvel[env.pivot_dof] = 0.3
        env.data.qvel[env.wheel_dof] = -0.7
        mujoco.mj_forward(env.model, env.data)
        mass_matrix = np.empty((env.model.nv, env.model.nv))
        mujoco.mj_fullM(env.model, env.data, mass_matrix)
        initial = float((mass_matrix @ env.data.qvel)[env.pivot_dof])
        for _ in range(100):
            env.step(np.array([0.7], dtype=np.float32))
        mujoco.mj_fullM(env.model, env.data, mass_matrix)
        final = float((mass_matrix @ env.data.qvel)[env.pivot_dof])
        assert final == pytest.approx(initial, abs=1e-4)
    finally:
        env.close()


def test_speed_limit_blocks_torque_that_accelerates_wheel() -> None:
    env = ReactionWheelPendulumEnv(
        reset_noise=0.0, frame_skip=1, max_wheel_speed=10.0
    )
    try:
        env.reset(seed=0)
        env.data.qvel[env.wheel_dof] = 10.0
        _, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))
        assert info["torque"] == 0.0
    finally:
        env.close()


def test_disturbance_is_jerk_limited_and_position_bounded() -> None:
    env = ReactionWheelPendulumEnv(moving_base=True)
    try:
        env.reset(seed=11)
        accelerations = []
        targets = []
        for _ in range(2_000):
            _, _, _, _, info = env.step(np.zeros(1, dtype=np.float32))
            accelerations.append(info["base_acceleration_command"])
            targets.append(info["base_target"])
        assert np.max(np.abs(np.diff(accelerations))) <= (
            env.base_jerk_limit * env.dt + 1e-12
        )
        assert np.max(np.abs(targets)) <= env.base_position_limit
    finally:
        env.close()


def test_recovery_resets_cover_falls_and_stored_momentum() -> None:
    env = ReactionWheelPendulumEnv(reset_mode="recovery", moving_base=True)
    try:
        observations = np.asarray([env.reset(seed=seed)[0] for seed in range(20)])
        assert np.min(observations[:, 1]) < -0.9
        assert np.max(np.abs(observations[:, 2])) > 2.0
        assert np.max(np.abs(observations[:, 3])) > 20.0
        assert all(env.observation_space.contains(item) for item in observations)
    finally:
        env.close()


def test_invalid_action_shape_is_rejected() -> None:
    env = ReactionWheelPendulumEnv()
    try:
        env.reset(seed=0)
        with pytest.raises(ValueError, match="action shape"):
            env.step(np.zeros(2, dtype=np.float32))
    finally:
        env.close()

