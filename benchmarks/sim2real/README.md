# exact sim2real submission kit

This directory packages the inference endpoint for the
[EGalahad/sim2real](https://github.com/EGalahad/sim2real) runtime and formats
MotionDecode leaderboard records.

The public defaults are model `exact`, organization `UCAS`, and
https://github.com/qinghuan0/MotionChallenge-exact. The Hugging Face weights URL stays a
command-line option because the public artifact location can change.

## Build a package

```bash
python benchmarks/sim2real/export_sim2real_package.py \
  --onnx /path/to/motion.onnx \
  --output /path/to/exact
```

The result is relocatable. `policy.yaml` points to `motion.onnx` by filename,
`motion.json` maps sim2real's `action` output, `exact_md_adapter.py` registers
the three inference observations, `sitecustomize.py` registers that namespace,
and `manifest.json` records SHA-256 digests.
The package uses the 50 Hz G1 motion contract and the
preview offsets `0, 1, 3, 5, 7, 10, 15, 22, 32, 45`.

## Format MotionDecode results

```bash
python benchmarks/sim2real/generate_leaderboard_entry.py \
  --input /path/to/motiondecode_subsets.json \
  --output /path/to/exact-submission.json
```

The runner sets `SIM2REAL_EXACT_ADAPTER=1` for the policy process so the
package-local observation namespace is registered only for this evaluation.

The input must contain all four subsets under `Locomotion-80`,
`Manipulation-48`, `Ground-60`, and `Dance-40` aliases. Each subset provides
progress, body position error, and normalized tracking return. The formatter
also accepts the `global` and `per_policy` summaries emitted by the
MotionDecode evaluator.

The output contains one exact-schema leaderboard entry, one GPU-hours
provenance entry, and one README latency record. The preview latency is
`46 * 0.02 s = 0.92 s`.

## Evaluation settings

Use seed `0`, `initial_pause_s=0.0`, all 228 clips, and CPU ONNX inference.
Keep the ONNX file and MotionDecode JSON outside Git when they are large.
