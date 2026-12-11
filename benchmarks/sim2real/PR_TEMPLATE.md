# Add exact to the sim2real leaderboard

## Model

- Display name: `exact`
- Policy key: `exact`
- Organization: `UCAS`
- Inference repository: https://github.com/qinghuan0/MotionChallenge-exact
- Hugging Face weights: `<configure before opening the PR>`

The attached package contains `policy.yaml`, `motion.onnx`, `motion.json`, and
`manifest.json`. It contains inference artifacts only.

## Reproduction

```bash
python benchmarks/sim2real/export_sim2real_package.py \
  --onnx /path/to/motion.onnx \
  --output /path/to/exact

python -m sim2real.rl_policy.tracking \
  --robot g1 \
  --policy_config /path/to/exact/policy.yaml \
  --motion_path /path/to/one_motion.npz \
  --inference_backend onnx-cpu \
  --rl-rate 50
```

MotionDecode submission settings

- Seed `0`
- Initial pause `0.0 s`
- Locomotion-80, Manipulation-48, Ground-60, and Dance-40
- 50 Hz reference contract
- `motion.onnx` loaded with ONNX Runtime CPU

## Leaderboard data

Attach the generated `leaderboard_entry`, `gpu_hours_entry`, and
`readme_latency_entry` from `generate_leaderboard_entry.py`.

The exact preview lookahead is `46 * 0.02 s = 0.92 s`.

## GPU-hours provenance

- Value: `<configure before opening the PR>`
- Hardware and run scope: `<configure before opening the PR>`
- Public source: `<configure before opening the PR>`

If no public GPU-hours record exists, leave the value empty and set the
provenance status to `not_reported`.

## Checks

- [ ] `manifest.json` SHA-256 values match the package files.
- [ ] `policy.yaml` resolves `motion.onnx` relative to its own directory.
- [ ] The package contains only public inference artifacts and no private path.
- [ ] The four subset result identities and seed are recorded.
- [ ] A CPU dry run completes without runtime errors.
