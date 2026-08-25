"""Seeded evaluation of nominal and residual controllers."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from reaction_wheel_pendulum.controller import SwingUpController
from reaction_wheel_pendulum.env import ReactionWheelPendulumEnv


@dataclass(frozen=True)
class EpisodeResult:
    seed: int
    return_: float
    recovered: bool
    recovery_time_s: float | None
    final_upright_fraction: float
    max_wheel_fraction: float
    torque_saturation_fraction: float


@dataclass(frozen=True)
class EvaluationSummary:
    controller: str
    scenario: str
    episodes: int
    success_rate: float
    median_recovery_time_s: float | None
    mean_final_upright_fraction: float
    max_wheel_fraction: float
    mean_return: float
    trials: tuple[EpisodeResult, ...]


def default_model_path() -> Path:
    return Path(__file__).resolve().parents[2] / "models" / "pretrained_sac.zip"


def evaluate(
    controller_name: str,
    episodes: int,
    horizon: int,
    scenario: str,
    model_path: Path | None = None,
    seed: int = 0,
) -> EvaluationSummary:
    if controller_name not in {"nominal", "residual"}:
        raise ValueError(f"Unknown controller: {controller_name}")
    if scenario not in {"swing-up", "recovery"}:
        raise ValueError(f"Unknown scenario: {scenario}")
    if episodes < 1 or horizon < 1:
        raise ValueError("episodes and horizon must be positive")
    model = None
    if controller_name == "residual":
        path = model_path or default_model_path()
        if not path.exists():
            raise FileNotFoundError(f"Residual checkpoint not found: {path}")
        model = SAC.load(path, device="cpu")

    results: list[EpisodeResult] = []
    for episode in range(episodes):
        env = ReactionWheelPendulumEnv(
            reset_mode="hanging" if scenario == "swing-up" else "recovery",
            moving_base=scenario == "recovery",
        )
        physics = SwingUpController.from_env(env)
        observation, _ = env.reset(seed=seed + episode)
        rewards = 0.0
        upright_history: list[bool] = []
        wheel_fractions: list[float] = []
        torque_saturation: list[bool] = []
        recovered_at: float | None = None
        hold_steps = max(1, round(1.0 / env.dt))
        try:
            for step in range(horizon):
                nominal = physics.action(observation)
                if model is None:
                    action = nominal
                else:
                    residual, _ = model.predict(observation, deterministic=True)
                    action = physics.combine(observation, residual)
                observation, reward, terminated, truncated, info = env.step(action)
                rewards += reward
                upright_history.append(float(info["uprightness"]) > 0.95)
                wheel_fractions.append(abs(float(info["wheel_speed_fraction"])))
                torque_saturation.append(bool(info["torque_saturated"]))
                if (
                    recovered_at is None
                    and len(upright_history) >= hold_steps
                    and all(upright_history[-hold_steps:])
                ):
                    recovered_at = (step + 1) * env.dt
                if terminated or truncated:
                    break
        finally:
            env.close()
        tail = upright_history[-min(250, len(upright_history)) :]
        results.append(
            EpisodeResult(
                seed=seed + episode,
                return_=rewards,
                recovered=recovered_at is not None,
                recovery_time_s=recovered_at,
                final_upright_fraction=float(np.mean(tail)),
                max_wheel_fraction=max(wheel_fractions, default=0.0),
                torque_saturation_fraction=float(np.mean(torque_saturation)),
            )
        )

    recovery_times = [
        result.recovery_time_s
        for result in results
        if result.recovery_time_s is not None
    ]
    return EvaluationSummary(
        controller=controller_name,
        scenario=scenario,
        episodes=episodes,
        success_rate=float(np.mean([result.recovered for result in results])),
        median_recovery_time_s=(
            float(np.median(recovery_times)) if recovery_times else None
        ),
        mean_final_upright_fraction=float(
            np.mean([result.final_upright_fraction for result in results])
        ),
        max_wheel_fraction=max(result.max_wheel_fraction for result in results),
        mean_return=float(np.mean([result.return_ for result in results])),
        trials=tuple(results),
    )


def _print_summary(summary: EvaluationSummary) -> None:
    recovery = (
        f"{summary.median_recovery_time_s:.2f} s"
        if summary.median_recovery_time_s is not None
        else "not recovered"
    )
    print(f"controller:             {summary.controller}")
    print(f"scenario:               {summary.scenario}")
    print(f"success rate:           {summary.success_rate:.1%}")
    print(f"median recovery:        {recovery}")
    print(f"final upright fraction: {summary.mean_final_upright_fraction:.3f}")
    print(f"maximum wheel fraction: {summary.max_wheel_fraction:.3f}")
    print(f"mean return:            {summary.mean_return:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pendulum recovery")
    parser.add_argument(
        "--controller", choices=("nominal", "residual"), default="residual"
    )
    parser.add_argument(
        "--scenario", choices=("swing-up", "recovery"), default="recovery"
    )
    parser.add_argument("--model", type=Path)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=1_500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = evaluate(
        args.controller,
        args.episodes,
        args.horizon,
        args.scenario,
        args.model,
        args.seed,
    )
    _print_summary(summary)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(asdict(summary), indent=2) + "\n")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
