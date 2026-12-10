# MotionChallenge Submission Kit (`exact`)

This folder contains the self-contained **MotionChallenge** adapter and submission repository generator for **exact** (**UCAS**).

- Inference Repository: <https://github.com/qinghuan0/EXACT>
- Pinned `MotionChallenge-Core`: `83be9235ce9c7e407dc4c6c300a1067b40fa1525`
- Observation Contract: `proprioceptive-no-position-no-linear-velocity-v1`

## Files

- [`tensor_adapter.py`](tensor_adapter.py): Zero-external-dependency batched PyTorch adapter (`ExactMotionPolicy`).
- [`convert_weights.py`](convert_weights.py): Local weight verification and cache preparation hook.
- [`verify_sources.py`](verify_sources.py) / [`evaluate.py`](evaluate.py): Pinned source verification and `MotionChallenge-Core` evaluation entrypoint.
- [`validate_inference.py`](validate_inference.py): Standalone 55-step permuted-joint parity + 4096-environment batch test.
- [`build_standalone_repo.py`](build_standalone_repo.py): Exports a standalone `MotionChallenge-exact` repository with recomputed SHA-256 digests.
- [`SUBMISSION_ISSUE_TEMPLATE.md`](SUBMISSION_ISSUE_TEMPLATE.md): GitHub submission issue template for `MotionChallenge-Project/MotionChallenge-Core`.

## Validate Locally

```bash
python benchmarks/motionchallenge/validate_inference.py --weights /path/to/exported_bundle
```

## Export Standalone Submission Repository

```bash
python benchmarks/motionchallenge/build_standalone_repo.py \
  --output /tmp/MotionChallenge-exact \
  --bundle-dir /path/to/exported_bundle \
  --display-name exact \
  --organization UCAS \
  --upstream https://github.com/qinghuan0/EXACT \
  --weights-url https://huggingface.co/<org>/<repo>/resolve/main/<bundle>.tar.gz \
  --init-git
```
