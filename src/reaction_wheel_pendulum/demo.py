"""Unlimited-time interactive MuJoCo demonstration."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import SAC

from reaction_wheel_pendulum.controller import SwingUpController
from reaction_wheel_pendulum.diagnostics import RecoveryDiagnostics
from reaction_wheel_pendulum.env import ReactionWheelPendulumEnv
from reaction_wheel_pendulum.evaluate import default_model_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive reaction-wheel demo")
    parser.add_argument(
        "--controller", choices=("nominal", "residual"), default="residual"
    )
    parser.add_argument("--model", type=Path, default=default_model_path())
    parser.add_argument(
        "--start", choices=("hanging", "upright", "random"), default="hanging"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--base-acceleration", type=float, default=1.0)
    parser.add_argument("--base-jerk", type=float, default=6.0)
    parser.add_argument("--base-velocity", type=float, default=1.0)
    parser.add_argument("--no-diagnostics", action="store_true")
    args = parser.parse_args()

    model = None
    if args.controller == "residual":
        if not args.model.exists():
            raise SystemExit(f"Checkpoint not found: {args.model}")
        model = SAC.load(args.model, device="cpu")
    env = ReactionWheelPendulumEnv(
        render_mode="human",
        reset_mode=args.start,
        base_acceleration_limit=args.base_acceleration,
        base_jerk_limit=args.base_jerk,
        base_velocity_limit=args.base_velocity,
    )
    physics = SwingUpController.from_env(env)
    observation, _ = env.reset(seed=args.seed)
    diagnostics = RecoveryDiagnostics(env.dt)
    episode_return = 0.0
    print("Left/right arrows move the carriage; down returns it to center.")
    try:
        step = 0
        while env.viewer_running and (args.steps <= 0 or step < args.steps):
            if model is None:
                action = physics.action(observation)
            else:
                residual, _ = model.predict(observation, deterministic=True)
                action = physics.combine(observation, residual)
            observation, reward, terminated, _, info = env.step(action)
            episode_return += reward
            step += 1
            diagnostics.update(info)
            if not args.no_diagnostics and step % 5 == 0:
                print(f"\r\033[2K{diagnostics.format_live(info)}", end="", flush=True)
            if terminated:
                observation, _ = env.reset()
    except KeyboardInterrupt:
        pass
    finally:
        env.close()
    if not args.no_diagnostics:
        print(f"\n{diagnostics.summary()}")
    print(f"Accumulated return: {episode_return:.1f}")


if __name__ == "__main__":
    main()

