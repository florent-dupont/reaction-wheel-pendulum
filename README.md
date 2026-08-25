# Reaction-Wheel Pendulum

A physically constrained reinforcement-learning project in MuJoCo: swing up and
stabilize a pendulum using only torque exchanged with an internal flywheel.

![MuJoCo reaction-wheel pendulum stabilized above its carriage](docs/demo.png)

This repository is intentionally small. It contains one mechanism, one classical
controller, one bounded residual-RL policy, and seeded evaluation tools. The
moving carriage is an external disturbance actuator; the agent never controls it.

## Why this is an interesting control problem

The wheel motor cannot create net angular momentum for the isolated mechanism.
It accelerates the wheel in one direction and the pendulum in the other. Swing-up
requires energy management, upright capture, and preservation of finite wheel
momentum capacity. A controller can therefore fail for two different reasons:

- a control failure: poor timing or poor momentum management;
- a physical limit: motor saturation, wheel-speed saturation, or dissipation.

The demo exposes those quantities instead of hiding failure behind an episode
reward.

## Architecture

```text
7 measured states
      │
      ├── energy-shaping swing-up / local upright feedback ──┐
      │                                                       ├── bounded motor command
      └── SAC residual (15% authority upright, 50% fallen) ──┘
                                                                  │
                                                       ±2 N·m internal motor
                                                                  │
                                                     MuJoCo model at 500 Hz
```

The policy acts at 50 Hz. MuJoCo integrates ten 2 ms physics steps per action.
The observation is

```text
[sin(upright error), cos(upright error), body rate, wheel rate,
 carriage position, carriage velocity, commanded carriage acceleration]
```

Using sine and cosine avoids an angle discontinuity at ±π. The motor action is
normalized to `[-1, 1]` and maps to the XML's `±2 N·m` limit. Torque that would
drive the wheel farther beyond `100 rad/s` is blocked, but braking torque remains
available.

The pendulum inertia and gravitational energy required by the controller are
computed from the loaded MuJoCo model. They are not duplicated as unexplained
constants. See [docs/physics.md](docs/physics.md) for the model and reward details.

## Quick start

Install the exact locked environment:

```bash
uv sync --extra dev --locked
uv run pytest -q
```

Run the included policy in real time on macOS:

```bash
uv run mjpython -m reaction_wheel_pendulum.demo
```

On Linux, ordinary Python is sufficient:

```bash
uv run rwp-demo
```

The demo has no time limit. With the viewer focused:

- left/right arrows move the carriage target;
- down arrow returns the target to the center;
- close the viewer or press `Ctrl-C` to stop.

The orange wheel has a bright spoke so its relative rotation is visible. The bar
above the pivot is green below 70% wheel speed, amber from 70–90%, and red above
90%.

To inspect the physics controller without RL:

```bash
uv run mjpython -m reaction_wheel_pendulum.demo --controller nominal
```

## Evaluation

Every benchmark uses explicit seeds and reports sustained recovery, recovery
time, final upright occupancy, wheel-speed utilization, torque saturation, and
return. A recovery counts only after one continuous second above 95% uprightness.

```bash
uv run rwp-evaluate --controller nominal --scenario swing-up --episodes 20
uv run rwp-evaluate --controller residual --scenario swing-up --episodes 20
uv run rwp-evaluate --controller nominal --scenario recovery --episodes 20
uv run rwp-evaluate --controller residual --scenario recovery --episodes 20
```

`recovery` resets include random body velocity, stored wheel momentum, random
angles, and a smooth moving-base disturbance. Save every per-seed result as JSON:

```bash
uv run rwp-evaluate --controller residual --scenario recovery \
  --episodes 50 --output runs/recovery.json
```

The included checkpoint is small enough for GitHub and makes the demo runnable
immediately. It is an experiment artifact, not evidence by itself; use the
benchmark above when changing dynamics or reward terms.

### Reference result

The following numbers were reproduced from the checked-in code and checkpoint
over seeds 0–19, with 1,500 control steps per episode:

| Scenario | Controller | Sustained recovery | Median recovery | Final upright fraction | Max wheel fraction |
|---|---:|---:|---:|---:|---:|
| Hanging swing-up | Nominal | 20/20 | 14.04 s | 1.000 | 0.487 |
| Hanging swing-up | Residual SAC | 20/20 | 14.96 s | 0.974 | 0.495 |
| Momentum-loaded moving base | Nominal | 19/20 | 8.78 s | 0.312 | 1.037 |
| Momentum-loaded moving base | Residual SAC | 20/20 | 10.26 s | 0.419 | 1.026 |

This is a tradeoff, not a blanket RL victory. The residual policy improves the
difficult recovery success rate from 95% to 100% and increases final upright
occupancy, but its median recovery is slower and it is worse on the simple
hanging task. A wheel fraction slightly above one is possible from integration
overshoot: accelerating torque is cut at the threshold, while braking torque is
still permitted.

## Training

Train residual SAC from scratch:

```bash
uv run rwp-train --timesteps 200000 --seed 0 --output runs/sac
```

Training samples hanging, upright, random-angle, and momentum-loaded recovery
states while the base follows jerk-limited acceleration commands. Checkpoints are
selected on deterministic hanging swing-up with moving-base disturbances.

TensorBoard logs are written below the chosen output directory:

```bash
uv run tensorboard --logdir runs/sac/tensorboard
```

## Physics diagnostics

The real-time terminal display reports signed wheel speed, speed utilization,
motor-torque utilization, pendulum energy error, and a recovery assessment. The
assessment distinguishes:

- `WHEEL MOMENTUM SATURATED`;
- `MOTOR TORQUE/ENERGY LIMITED`;
- `FRICTION-DOMINATED`;
- `CONTROL/RL DEFECT LIKELY`.

These labels are transparent heuristics, not mathematical proofs. Their thresholds
and accumulated quantities live in
[`diagnostics.py`](src/reaction_wheel_pendulum/diagnostics.py).

## Repository layout

```text
src/reaction_wheel_pendulum/
  assets/model.xml   MuJoCo mechanism and visible speed gauge
  env.py             Gymnasium environment and disturbance generator
  controller.py      energy shaping, upright feedback, residual bound
  train.py           reproducible SAC training and checkpoint selection
  evaluate.py        seeded nominal-versus-residual benchmark
  diagnostics.py     saturation and energy telemetry
  demo.py            unlimited interactive viewer
tests/
  test_environment.py   API and physical invariants
  test_controller.py    controller and checkpoint behavior
  test_diagnostics.py   failure-classification behavior
models/
  pretrained_sac.zip   included portfolio checkpoint
```

## Scope and limitations

- This is simulation, not a claim of sim-to-real transfer.
- The carriage position actuator represents an imposed disturbance and has much
  more authority than the internal wheel motor.
- The wheel-speed cutoff is a controller/electronics constraint, not a MuJoCo
  joint limit.
- Residual SAC improves a known controller; this is not an end-to-end learned
  torque policy.
- The local feedback gains are specific to the packaged plant. Changing mass,
  geometry, or motor torque requires redesign and retraining.

## License

MIT. See [LICENSE](LICENSE).
