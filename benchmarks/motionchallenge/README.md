# MotionChallenge adapter

The adapter files live at the root of `EXACT` because MotionChallenge expects a repository with a root-level Core submodule and a complete local evaluation entry point.

- `MotionChallenge-Core/` is pinned to the reviewed Core commit.
- `tensor_adapter.py` assembles the allowed observations and keeps independent per-slot history.
- `convert_weights.py` verifies and unpacks the public release bundle.
- `runtime.mjwarp.json` and `admission.mjwarp.json` describe the clocks, inputs, and validation evidence.
- `validation/` contains small parity receipts. Full rollout traces and CPU verification receipts are attached to the public EXACT release.

## Run

```bash
uv sync --locked
uv run --locked python evaluate.py --dataset lafan --data /data/lafan --device cuda:0 --output results/lafan
uv run --locked python evaluate.py --dataset seed --data /data/seed/g1.tar.gz --device cuda:0 --output results/seed
uv run --locked motionchallenge-verify results/seed/result.json --jobs 8
uv run --locked motionchallenge-reproduce results/seed results/seed-repeat --output results/seed-reproduction.json
```

The adapter does not include the dataset or the policy bundle in Git. `runtime.mjwarp.json` records the public release URL and SHA-256.

The observation contract is `proprioceptive-no-position-no-linear-velocity-v1`. The policy receives joint state, root orientation, root angular velocity, previous action history, and reference motion features. It receives no actual global position, actual linear velocity, or external velocity estimate.

The submission wording is kept in [`SUBMISSION_ISSUE_DRAFT.md`](SUBMISSION_ISSUE_DRAFT.md). It is a draft for review and does not create a GitHub issue.
