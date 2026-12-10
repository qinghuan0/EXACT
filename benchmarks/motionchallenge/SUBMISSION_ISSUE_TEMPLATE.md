# exact leaderboard submission — LAFAN1 and BONES-SEED

Hi MotionChallenge team,

Please review **exact** (`<VERSION>`) from **UCAS** for the **LAFAN1** and **BONES-SEED** Unitree G1 29-DoF MuJoCo Warp tracks (`lafan-g1-mjwarp-no-linear-velocity-v1` and `seed-g1-mjwarp-no-linear-velocity-v1`) under `proprioceptive-no-position-no-linear-velocity-v1`.

Both full suites were evaluated with the same released checkpoint (`<CHECKPOINT_ID>`).

## Metrics Summary

All MPKPE values are in mm.

| Benchmark | No termination: XY only | No termination: XY + yaw | No termination: No alignment | Early termination: XY only | Early termination: XY + yaw | Early termination: No alignment | Failed | Success | Completion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LAFAN1 | **<LAFAN_FULL_XY>** | <LAFAN_FULL_XY_YAW> | <LAFAN_FULL_WORLD> | <LAFAN_PRE_XY> | <LAFAN_PRE_XY_YAW> | <LAFAN_PRE_WORLD> | <LAFAN_FAILED> | <LAFAN_PASSED> / 40 (<LAFAN_RATE>%) | <LAFAN_COMP>% |
| BONES-SEED | **<SEED_FULL_XY>** | <SEED_FULL_XY_YAW> | <SEED_FULL_WORLD> | <SEED_PRE_XY> | <SEED_PRE_XY_YAW> | <SEED_PRE_WORLD> | <SEED_FAILED> | <SEED_PASSED> / 129,561 (<SEED_RATE>%) | <SEED_COMP>% |

## Disclosure & Compliance

- **Model Display Name**: `exact`
- **Organization**: `UCAS`
- **Inference Code Repository**: <https://github.com/qinghuan0/EXACT>
- **Adapter Repository (with pinned `MotionChallenge-Core@83be9235`)**: `<ADAPTER_REPO_URL>`
- **Public Weights URL & SHA256**: `<WEIGHTS_URL>` (`<WEIGHTS_SHA256>`)
- **Results, Pose Traces & CPU Verification Receipts**: `<ARTIFACTS_URL>`
- **Observation Contract (`proprioceptive-no-position-no-linear-velocity-v1`)**:
  - The adapter strictly receives only joint positions, joint velocities, root orientation, root angular velocity, evaluation clock, and allowed reference previews (`0.02 s` to `0.92 s`).
  - Zero actual global position, zero actual linear velocity in any coordinate frame, and **zero external state/velocity estimator** enter the policy.
  - The policy's internal proprioceptive history network consumes solely the 50-frame causal body-93 history (`q - nominal`, `dq`, body angular velocity, projected gravity, previous clean action).
- **Training Data Overlap**:
  - Training data overlaps with both **LAFAN1** and **BONES-SEED** (`103,267 / 129,561` BONES-SEED source clip IDs appear in the training corpus; `26,294 / 129,561` clips are completely outside the training corpus).
  - BONES-SEED out-of-corpus (unseen `26,294` clips): `<OOC_PASSED> / 26,294` (`<OOC_RATE>%`), Full XY `<OOC_XY> mm`.

## Verification Receipts

- `validate_inference.py`: 55-step permuted-joint parity (`max_abs_target_rad = <PARITY_ERR>`) and 4096-environment batch test passed.
- `motionchallenge-verify`: `independent_cpu_trace_recomputation_passed` (`max_metric_abs_error = <LAFAN_CPU_ERR>` on LAFAN1, `<SEED_CPU_ERR>` on BONES-SEED).
- `motionchallenge-reproduce`: `pipeline_reproduction_passed` across two clean runs (`<REPRO_SUMMARY>`).
