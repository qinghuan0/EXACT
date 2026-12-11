Proposed issue title
BONES-SEED leaderboard submission — EXACT

Hi MotionChallenge team,

Please review `exact` from Qinghuan at UCAS for the Unitree G1 29-DoF MJWarp BONES-SEED track `seed-g1-mjwarp-no-linear-velocity-v1`, under the `proprioceptive-no-position-no-linear-velocity-v1` observation contract.

The two complete runs below use the same public policy bundle and pinned benchmark code.

All MPKPE values are in millimetres.

| Run | Full XY | Full XY + yaw | Full world | Prefix XY | Prefix XY + yaw | Prefix world | Failed | Passed | Completion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Run 1 | **15.7876** | 15.0276 | 67.4012 | 15.6377 | 14.8803 | 66.9819 | 174 | 129,387 / 129,561 | 99.9252% |
| Run 2 | **15.7867** | 15.0266 | 67.3609 | 15.6376 | 14.8799 | 66.9479 | 172 | 129,389 / 129,561 | 99.9258% |

Current public results list HoloMotion-1.5 at 17.6602 mm Full XY, 128,559 / 129,561 successful motions, and 99.5211% completion. The two `exact` runs are lower by about 1.873 mm and complete about 830 additional motions.

Public materials

- Submitter: Qinghuan, UCAS
- Inference code and adapter: https://github.com/qinghuan0/EXACT
- Adapter commit: `82790897c972a084b0210feea205e72f92e16510`
- Public policy bundle: https://github.com/qinghuan0/EXACT/releases/download/motionchallenge/exact-motion-bundle.tar.gz
- Policy bundle SHA-256: `e1657512404ce85d717dd05f50ae5146f750d96ecdd3fb89db2762976b573f2e`
- Pinned `MotionChallenge-Core`: `83be9235ce9c7e407dc4c6c300a1067b40fa1525`
- Full results, CPU verification and reproduction receipts: `motionchallenge-seed-results.tar.gz` attached to the `motionchallenge` release

Training-data disclosure

The training corpus overlaps with BONES-SEED. The audited corpus contains 103,267 of the 129,561 source clips, while 26,294 clips are outside the training corpus. The reported scores cover the complete selected suite.

Observation contract and adaptation

The adapter receives joint positions and velocities, root orientation, root angular velocity, previous action history, and declared reference motion. It does not receive actual global position, actual linear velocity, or an external velocity estimate. The adapter assembles allowed reference features and maintains independent batched history and reset state. The pinned Core supplies the unchanged dataset, physics, scoring, and CPU verification.

Verification

- Adapter parity passed for 55 steps with permuted joint order. Maximum joint-target error was `1.66893e-6 rad`.
- The 4096-slot batch and partial-reset isolation checks passed.
- Both full runs covered all 129,561 motions and passed independent CPU trace verification. Maximum metric errors were `3.33105e-8` and `3.74790e-8`.
- The clean reproduction reported the same pipeline identity and independently verified both runs. The success count changed by two motions and Full XY changed by `-0.000817 mm` from Run 1 to Run 2. Six motion success labels changed between runs.

Thank you for reviewing the submission.
