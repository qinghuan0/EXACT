# EXACT

Public inference code for a 50 Hz whole-body motion-tracking controller on the Unitree G1.

EXACT provides the controller, TorchScript and ONNX Runtime loading, stateful history, and reproducible benchmark adapters. The repository contains inference code only.

## MotionChallenge

The MotionChallenge adapter is kept at the repository root so a fresh clone follows the benchmark workflow directly. It uses a pinned `MotionChallenge-Core` submodule and downloads the public policy bundle from the EXACT release.

```bash
git clone --recurse-submodules https://github.com/qinghuan0/MotionChallenge-exact.git
cd MotionChallenge-exact
uv sync --locked
uv run --locked python evaluate.py --dataset seed --data /data/seed/g1.tar.gz --device cuda:0 --output results/seed
uv run --locked motionchallenge-verify results/seed/result.json --jobs 8
```

The same entry point accepts the LAFAN1 directory with `--dataset lafan`. Motion data and evaluation outputs stay outside Git.

The policy receives joint positions and velocities, root orientation, root angular velocity, previous action history, and declared reference motion. Actual global position, actual linear velocity, and external velocity estimates are excluded.

See [`benchmarks/motionchallenge/README.md`](benchmarks/motionchallenge/README.md) for the adapter contract and the review draft.

## Python runtime

```bash
pip install -e .
```

The package requires Python 3.12 and PyTorch.

## License

Released under the [Apache License 2.0](LICENSE).
