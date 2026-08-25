from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from reaction_wheel_pendulum import ReactionWheelPendulumEnv, SwingUpController
from reaction_wheel_pendulum.evaluate import evaluate
from reaction_wheel_pendulum.train import make_training_env


def test_nominal_controller_swings_up_and_holds_without_saturation() -> None:
    env = ReactionWheelPendulumEnv(reset_mode="hanging")
    controller = SwingUpController.from_env(env)
    observation, _ = env.reset(seed=1)
    uprightness = []
    wheel_speed = []
    try:
        for _ in range(1_500):
            observation, _, _, _, info = env.step(controller.action(observation))
            uprightness.append(info["uprightness"])
            wheel_speed.append(info["wheel_speed"])
        assert np.mean(uprightness[-300:]) > 0.99999
        assert np.max(np.abs(wheel_speed)) < env.max_wheel_speed
    finally:
        env.close()


def test_residual_authority_is_larger_when_fallen() -> None:
    env = ReactionWheelPendulumEnv()
    controller = SwingUpController.from_env(env)
    try:
        upright = np.array([0, 1, 0, 0, 0, 0, 0], dtype=np.float32)
        fallen = np.array([0, -1, 0, 0, 0, 0, 0], dtype=np.float32)
        assert controller.residual_authority(fallen) > controller.residual_authority(
            upright
        )
    finally:
        env.close()


def test_combined_action_cannot_exceed_motor_command() -> None:
    env = ReactionWheelPendulumEnv()
    controller = SwingUpController.from_env(env)
    try:
        observation = np.array([0, -1, 0, 0, 0, 0, 0], dtype=np.float32)
        assert controller.combine(observation, np.ones(1, dtype=np.float32))[0] <= 1
        assert controller.combine(observation, -np.ones(1, dtype=np.float32))[0] >= -1
    finally:
        env.close()


def test_packaged_checkpoint_loads() -> None:
    checkpoint = Path(__file__).resolve().parents[1] / "models" / "pretrained_sac.zip"
    model = SAC.load(checkpoint, device="cpu")
    assert model.action_space.shape == (1,)
    assert model.observation_space.shape == (7,)


def test_nominal_evaluation_is_deterministic() -> None:
    first = evaluate("nominal", episodes=2, horizon=300, scenario="swing-up", seed=4)
    second = evaluate("nominal", episodes=2, horizon=300, scenario="swing-up", seed=4)
    assert first == second


def test_training_environment_has_finite_episode_horizon() -> None:
    env = make_training_env(training=False)
    try:
        env.reset(seed=0)
        truncated = False
        for _ in range(1_500):
            _, _, terminated, truncated, _ = env.step(
                np.zeros(1, dtype=np.float32)
            )
            assert not terminated
        assert truncated
    finally:
        env.close()
