"""Train a bounded SAC residual on top of the physics controller."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from reaction_wheel_pendulum.controller import ResidualController
from reaction_wheel_pendulum.env import ReactionWheelPendulumEnv


def make_training_env(training: bool) -> Monitor:
    """Build the fixed train/evaluation tasks used for model selection."""
    env = ReactionWheelPendulumEnv(
        reset_mode="recovery" if training else "hanging",
        moving_base=True,
        base_acceleration_limit=1.0,
        base_jerk_limit=6.0,
        base_velocity_limit=1.0,
    )
    episodic = gym.wrappers.TimeLimit(env, max_episode_steps=1_500)
    return Monitor(ResidualController(episodic))


def train(
    total_timesteps: int,
    output_dir: Path,
    seed: int = 0,
    device: str = "auto",
) -> Path:
    """Train from scratch and return the final checkpoint path."""
    if total_timesteps < 1:
        raise ValueError("total_timesteps must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_env = make_training_env(training=True)
    eval_env = make_training_env(training=False)
    callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / "best"),
        log_path=str(output_dir / "evaluation"),
        eval_freq=5_000,
        n_eval_episodes=10,
        deterministic=True,
    )
    model = SAC(
        "MlpPolicy",
        train_env,
        learning_rate=2e-4,
        buffer_size=400_000,
        learning_starts=10_000,
        batch_size=256,
        gamma=0.995,
        train_freq=4,
        gradient_steps=1,
        ent_coef="auto",
        policy_kwargs={"net_arch": [256, 256]},
        tensorboard_log=str(output_dir / "tensorboard"),
        seed=seed,
        device=device,
        verbose=1,
    )
    final_path = output_dir / "final_model"
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=False,
        )
        model.save(final_path)
    finally:
        train_env.close()
        eval_env.close()
    return final_path.with_suffix(".zip")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train residual SAC for the reaction-wheel pendulum"
    )
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--output", type=Path, default=Path("runs/sac"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    final_path = train(args.timesteps, args.output, args.seed, args.device)
    print(f"Final checkpoint: {final_path}")
    selected = args.output / "best" / "best_model.zip"
    if selected.exists():
        print(f"Selected checkpoint: {selected}")
    else:
        print("No evaluation checkpoint yet (first evaluation is at 5,000 steps).")


if __name__ == "__main__":
    main()
