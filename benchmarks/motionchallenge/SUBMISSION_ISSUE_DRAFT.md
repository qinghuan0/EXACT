# Draft MotionChallenge review request

Hello MotionChallenge team,

Please review the `exact` controller from UCAS for the Unitree G1 29-DoF MJWarp tracks
`lafan-g1-mjwarp-no-linear-velocity-v1` and
`seed-g1-mjwarp-no-linear-velocity-v1`, under
`proprioceptive-no-position-no-linear-velocity-v1`.

The two tracks use the same public EXACT policy bundle.

## Candidate results

MPKPE values are in millimetres. These are the second clean runs. The first run and
all verification files are included in the linked release receipts.

| Benchmark | Full XY | Full XY + yaw | Full world | Prefix XY | Prefix XY + yaw | Prefix world | Failed | Passed | Completion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LAFAN1 | 24.4771 | 22.5158 | 1069.4521 | 23.7899 | 21.8514 | 1043.6530 | 3 | 37 / 40 | 97.3466% |
| BONES-SEED | 15.7844 | 15.0240 | 67.4048 | 15.6370 | 14.8793 | 66.9937 | 171 | 129,390 / 129,561 | 99.9263% |

## Public materials

- Inference code: https://github.com/qinghuan0/EXACT
- Public policy bundle: https://github.com/qinghuan0/EXACT/releases/download/motionchallenge/exact-motion-bundle.tar.gz
- Policy bundle SHA-256: `356eb207813e467f9421b8532718afd31add716764b9b2f6b563668d515431af`
- Evaluation receipts: https://github.com/qinghuan0/EXACT/releases/download/motionchallenge/motionchallenge-results.tar.gz
- Pinned `MotionChallenge-Core`: `83be9235ce9c7e407dc4c6c300a1067b40fa1525`
- Source commit: `432ece4ef151b15205e5dae568abefb5deaf8f70`

The adapter is at the repository root and uses the Core submodule without copying or
changing the benchmark physics, data, metrics, or verification code.

## Observation and training-data disclosure

The policy uses joint positions and velocities, root orientation, root angular
velocity, previous action history, and declared reference motion. It does not receive
actual global position, actual linear velocity, or an external velocity estimate.

The training data overlaps with LAFAN1 and BONES-SEED. Of the 129,561 BONES-SEED
source clips, 103,267 occur in the training corpus and 26,294 are outside it. The
receipts include the complete-suite results and the split definition.

## Verification

- The adapter validation covers a 55-step permuted-joint parity sequence and a
  4096-slot forward with partial-reset isolation.
- Each full run records the protocol, source files, checkpoint, data identity and
  trajectories.
- `motionchallenge-verify` independently recomputes the recorded traces on CPU.
- `motionchallenge-reproduce` compares two complete runs for each benchmark.

Please let us know if any additional provenance or receipt is required for review.
