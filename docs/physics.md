# Physics and control notes

## Coordinates and actuation

The carriage translates along the world x-axis. The pendulum rotates about the
carriage around the y-axis, and the reaction wheel rotates relative to the
pendulum around the same axis.

The learning action controls only `wheel_motor`. Because that motor connects two
parts of the same mechanism, its torque appears as equal and opposite reaction on
the pendulum. With gravity, joint damping, friction loss, and the carriage servo
disabled, the generalized angular momentum conjugate to the pendulum coordinate
is conserved. The test suite checks this numerically over 100 actuated steps.

## Model-derived quantities

At load time, the environment expands MuJoCo's mass matrix at the hanging state.
The pivot diagonal gives the inertia of the mechanism when the relative wheel
coordinate is locked:

```text
I_locked = M[pivot, pivot] = 2.121094 kg·m²
```

Gravitational potential is evaluated from each body's mass and center of mass at
the hanging and upright configurations:

```text
ΔV = Σ mᵢ g (zᵢ,upright - zᵢ,hanging) = 48.373540 J
```

Both displayed values are consequences of `assets/model.xml`; the implementation
uses the computed values rather than the rounded documentation values.

## Classical controller

Away from upright, the controller estimates the pendulum-mode energy

```text
E = ½ I_locked θ̇² + ½ ΔV (1 + cos(e))
```

where `e` is wrapped angle relative to upright. The saturated wheel torque is
timed using the sign of body velocity to move `E` toward `ΔV`.

Inside a 0.35 rad, 3 rad/s capture region, local state feedback uses

```text
x = [e, θ̇, φ̇]
u = clip(-Kx, -2, 2) N·m
K = [-129.0204, -38.1556, -0.2766]
```

The wheel-rate term unloads stored momentum near equilibrium.

## Residual policy

SAC outputs a normalized correction `r ∈ [-1, 1]`. Its authority depends on
uprightness `c = cos(e)`:

```text
fallen_fraction = (1 - c) / 2
authority = 0.15 + (0.50 - 0.15) fallen_fraction
action = clip(nominal + authority × r, -1, 1)
```

This design lets learning change swing-up timing substantially while preventing a
poor residual from replacing the upright stabilizer or exceeding the motor limit.

## Reward

For one 20 ms control step:

```text
r = -e²
    -0.05 θ̇²
    -0.05 (φ̇ / φ̇max)²
    -0.001 a²
    +10 (|e_previous| - |e|)
    +1[cos(e) > 0.95]
```

The progress term is potential-based over an undiscounted trajectory and supplies
a directional recovery signal. Wheel speed and action penalties discourage using
all momentum capacity when a lower-energy solution exists.

## Moving-base disturbance

The base target follows an acceleration state. Acceleration goals are held for
0.5–2.0 seconds, acceleration changes obey a jerk limit, velocity is bounded, and
the target reflects at a fixed position bound. The position servo acts on the
carriage only; it is deliberately excluded from the agent action space.

