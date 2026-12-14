# EXACT

Whole-body motion tracking for the Unitree G1 (29-DoF) at 50 Hz.

This repository currently hosts the inference package, pretrained ONNX checkpoint, and evaluation configs for [sim2real](https://github.com/EGalahad/sim2real). Full code and paper materials will be released here upon publication.

## MotionDecode Results

Evaluated on the Unitree G1 with CPU ONNX inference under the shared [sim2real](https://github.com/EGalahad/sim2real) benchmark:

| Split | Body Pos (mm) ↓ | Body Ori (rad) ↓ | Global Root (m) ↓ | Wrist Pos (mm) ↓ | Return ↑ | Progress (%) ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Primary (Loc + Man)** | **23.78** | 0.074 | **0.397** | 26.01 | **1.936** | **100.0** |
| **All 4 Splits** | **37.14** | **0.136** | **0.397** | 26.01 | **1.818** | **98.2** |
| Locomotion (80) | 23.82 | 0.071 | 0.397 | 25.14 | 1.941 | 100.0 |
| Manipulation (48) | 23.74 | 0.076 | — | 26.88 | 1.931 | 100.0 |
| Ground (60) | 67.42 | 0.258 | — | — | 1.612 | 94.0 |
| Dance (40) | 33.58 | 0.139 | — | — | 1.789 | 98.9 |

## Quick Start

### Evaluate with `sim2real`

Download the pretrained checkpoint from the [v1.0 release](https://github.com/qinghuan0/EXACT/releases/tag/v1.0) into a `sim2real` checkout:

```bash
mkdir -p checkpoints
curl -L https://github.com/qinghuan0/EXACT/releases/download/v1.0/exact-sim2real-bundle.tar.gz \
  | tar -xz -C checkpoints

uv run scripts/tracking_experiment/run_motiondecode_eval.py \
  --download --splits locomotion manipulation ground dance \
  --policy exact=checkpoints/exact/policy.yaml
```

### Python Package

```bash
pip install -e ".[onnx]"
```

## Layout

- `exact/` — standalone inference runtime and controller
- `deploy/sim2real/` — deployment config and observation adapter for `sim2real`
- `results/motiondecode/` — evaluation summaries
- `tests/` — unit tests

## License

[Apache 2.0](LICENSE)
