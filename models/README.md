# Included checkpoint

`pretrained_sac.zip` is a Stable-Baselines3 SAC residual policy with a one-action,
seven-observation interface. It was selected after recovery-focused continuation
training with smooth moving-base disturbances.

SHA-256:

```text
01f769ddfc64fc11001ac71c2f86e24ddd9373bb503b22c694acc1aa72799c29
```

The checkpoint is included only to make the portfolio demo runnable immediately.
Do not compare policies by checkpoint name or training return; run
`rwp-evaluate` on identical seeds and scenarios.
