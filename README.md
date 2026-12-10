# exact

Deployable **50 Hz** whole-body motion tracking and control inference runtime for the **Unitree G1** (29-DoF), developed at **UCAS**.

Repository: <https://github.com/qinghuan0/EXACT>

## Scope

This repository provides the **public inference runtime and benchmark evaluation kits**:

- **Pure PyTorch / TorchScript & ONNX Runtime controllers** (`PolicyController`, `OnnxPolicyController`) with stateful causal 50-frame proprioceptive history and per-slot resets.
- **Strict proprioceptive observation contract** (`proprioceptive-no-position-no-linear-velocity-v1`): consumes only joint positions (`q - nominal`), joint velocities (`dq`), body-frame angular velocity, projected gravity, previous clean action, and reference goal previews (`0.02 s` to `0.92 s` lookahead). No global position, no actual linear velocity, and no external velocity estimator are passed to the policy.
- **Standardized public benchmark adapters** under [`benchmarks/`](benchmarks/README.md).

## Installation

```bash
pip install -e .
# Optional ONNX Runtime support:
pip install -e ".[onnx]"
```

Requires Python 3.12+ and PyTorch 2.5+.

## Quickstart

### TorchScript Policy Bundle

```python
import torch
from exact import BodyObservation, PolicyController, load_bundle

bundle = load_bundle("path/to/exported_bundle", device="cpu")
controller = PolicyController(
    bundle.policy,
    bundle.robot,
    batch_size=1,
    device="cpu",
    gait_clock=bundle.gait_clock,
    dt=bundle.timing.control_period_s,
)

obs = BodyObservation(
    joint_position=torch.tensor(bundle.robot.nominal),
    joint_velocity=torch.zeros(29),
    gyro=torch.zeros(3),
    gravity=torch.tensor([0.0, 0.0, -1.0]),
)
goal = torch.zeros(670)  # 10-step multiscale motion preview
action = controller.step_motion(obs, goal)
target_q = action.joint_target
```

### ONNX Runtime Policy

```python
from exact import OnnxPolicyController, load_bundle

bundle = load_bundle("path/to/exported_bundle", device="cpu")
onnx_ctrl = OnnxPolicyController(
    "path/to/motion.onnx",
    bundle.robot,
    batch_size=1,
    providers=["CPUExecutionProvider"],
)
```

### CLI

```bash
exact inspect-bundle path/to/exported_bundle
exact verify-parity path/to/exported_bundle path/to/motion.onnx
```

## Benchmarks

See [`benchmarks/README.md`](benchmarks/README.md) for reproducible evaluation kits:

- **MotionChallenge** (LAFAN1-40 & BONES-SEED 129,561)
- **sim2real / MotionDecode** (upcoming integration)
- **HumanTracker** (upcoming integration)

## License

Released under the [Apache License 2.0](LICENSE).
