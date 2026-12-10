"""Portable bundle loader for exported TorchScript policy bundles."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from exact.core.estimator_schema import ESTIMATOR_DIM, ESTIMATOR_SCHEMA
from exact.core.reference import GENCOORD_MULTISCALE_GOAL, MULTISCALE_OFFSETS
from exact.core.robot import CONTROL_ATOL, ENDPOINTS, RobotControl, endpoint_width
from exact.policy.actor import validate_architecture

# Exported bundle manifest compatibility constants.
BUNDLE_FORMAT = "hilac_policy_bundle_v13"
RELEASE_VERSION = "hilac_release_v11"

POLICY_INPUTS = ("history", "valid", "goal")
POLICY_OUTPUTS = ("clean",)
INPUT_SPEC = {
    "history": [50, 93],
    "valid": [50],
    "history_order": "oldest_to_newest_left_padded",
    "invalid_history": "fill_with_earliest_valid_before_normalization",
    "observation": (
        "measured_position_minus_nominal29,joint_velocity29,body_gyro3,"
        "projected_gravity3,previous_clean29"
    ),
    "rot6d": "first two matrix columns, row-major",
    "joint_target": "nominal + action_scale * clean_action",
    "normalization": "embedded_in_policy",
    "embedded_estimator": ESTIMATOR_SCHEMA,
}
OUTPUT_SPEC = {"clean": [29]}
PRIOR_CONTROL_FIELDS = ("kp", "kd", "action_scale", "nominal_effort")


@dataclass(frozen=True)
class ControlTiming:
    physics_period_s: float
    substeps: int

    def __post_init__(self):
        if (self.physics_period_s, self.substeps) not in ((0.005, 4), (0.0025, 8)):
            raise ValueError(
                "Expected a 20 ms control period with four 5 ms or eight 2.5 ms substeps"
            )

    @property
    def control_period_s(self) -> float:
        return self.physics_period_s * self.substeps


@dataclass(frozen=True)
class PolicySource:
    checkpoint: str
    variant: str
    step: int
    git_commit: str
    git_tags: tuple[str, ...]
    generation: str
    parent_generation: str | None = None

    def __post_init__(self):
        if (
            not self.generation
            or not self.checkpoint
            or self.variant not in ("live", "ema")
            or self.step < 0
        ):
            raise ValueError("Policy source needs a checkpoint, live/ema variant and step")
        if not self.git_commit or not all(isinstance(tag, str) and tag for tag in self.git_tags):
            raise ValueError("Policy source needs its frozen Git reference")
        object.__setattr__(self, "git_tags", tuple(self.git_tags))


@dataclass(frozen=True)
class PolicyBundle:
    policy: torch.jit.ScriptModule
    hidden: tuple[int, ...]
    robot: RobotControl
    timing: ControlTiming
    source: PolicySource
    interfaces: tuple[str, ...]
    encoder_sources: dict[str, PolicySource]
    motion_goal: str | None
    gait_clock: bool = False


def policy_endpoints(model: dict) -> dict:
    return {
        name: {
            "inputs": list(POLICY_INPUTS),
            "outputs": list(POLICY_OUTPUTS),
            "goal_shape": [endpoint_width(name, gait_clock=model.get("gait_clock", False))],
            "goal": ENDPOINTS[name].goal
            + (
                "; gait clock amplitude*sin(2*pi*phase),amplitude*cos(2*pi*phase)"
                if model.get("gait_clock", False) and name in ("velocity", "three_point")
                else ""
            ),
            **(
                {"preview_offsets": list(MULTISCALE_OFFSETS)}
                if name == "motion" and model["motion_goal"] == GENCOORD_MULTISCALE_GOAL
                else {}
            ),
        }
        for name in model["interfaces"]
    }


def bundle_manifest(model, robot, timing, source, encoder_sources) -> dict:
    validate_architecture(model)
    return {
        "format": BUNDLE_FORMAT,
        "policy_file": "policy.ts",
        "endpoints": policy_endpoints(model),
        "model": model,
        "input": INPUT_SPEC,
        "output": OUTPUT_SPEC,
        "robot": asdict(robot),
        "timing": asdict(timing),
        "source": asdict(source),
        "encoder_sources": {name: asdict(encoder_sources[name]) for name in model["interfaces"]},
        "decoder_sources": {
            name: asdict(
                encoder_sources[name] if name in model.get("endpoint_decoders", ()) else source
            )
            for name in model["interfaces"]
        },
    }


def bundle_release(manifest: dict) -> dict:
    return dict(
        format=RELEASE_VERSION,
        **manifest["source"],
        endpoints=list(manifest["endpoints"]),
        encoder_sources=manifest["encoder_sources"],
        **(
            {"decoder_sources": manifest["decoder_sources"]}
            if "decoder_sources" in manifest
            else {}
        ),
    )


def _validate_tensor(name: str, actual: torch.Tensor, robot: RobotControl) -> None:
    robot_field = "effort" if name == "nominal_effort" and hasattr(robot, "effort") else name
    expected = torch.as_tensor(
        getattr(robot, robot_field), dtype=actual.dtype, device=actual.device
    )
    if actual.shape != expected.shape or not torch.allclose(
        actual, expected, rtol=0, atol=CONTROL_ATOL
    ):
        raise ValueError(f"Estimator physics prior {name} differs from robot control")


def _frozen_operand(value, policy):
    node = value.node()
    if node.kind() == "prim::GetAttr":
        return getattr(_frozen_operand(node.inputsAt(0), policy), node.s("name"))
    if node.kind() == "prim::Param" and value.type().kind() == "ClassType":
        return policy
    if node.kind() == "aten::neg":
        operand = _frozen_operand(node.inputsAt(0), policy)
        return -operand if isinstance(operand, torch.Tensor) else None
    return value.toIValue()


def _legacy_pd_controls(method, policy):
    for clamp in method.graph.findAllNodes("aten::clamp"):
        torque = clamp.inputsAt(0).node()
        if torque.kind() != "aten::sub":
            continue
        spring, damper = (torque.inputsAt(index).node() for index in (0, 1))
        if spring.kind() != "aten::mul" or damper.kind() != "aten::mul":
            continue
        error = spring.inputsAt(1).node()
        if error.kind() != "aten::sub" or error.inputsAt(0).node().kind() != "aten::mul":
            continue
        target = error.inputsAt(0).node()
        gains = tuple(
            _frozen_operand(term.inputsAt(0), policy) for term in (spring, damper, target)
        )
        if all(isinstance(value, torch.Tensor) for value in gains):
            lower, upper = (_frozen_operand(clamp.inputsAt(index), policy) for index in (1, 2))
            if not isinstance(lower, torch.Tensor) or not isinstance(upper, torch.Tensor):
                raise ValueError("Frozen physics prior nominal_effort clamp is unavailable")
            yield (*gains, upper), -lower


def _inlined_estimator_is_disabled(method) -> bool:
    for node in method.graph.findAllNodes("aten::new_zeros"):
        shape = node.inputsAt(1).node()
        if (
            shape.kind() == "prim::ListConstruct"
            and shape.inputsSize() > 0
            and shape.inputsAt(shape.inputsSize() - 1).toIValue() == ESTIMATOR_DIM
        ):
            return True
    return False


def _validate_frozen_prior_control(policy, robot: RobotControl, model: dict, endpoints) -> None:
    estimator = getattr(policy, "estimator", None)
    prior = getattr(getattr(estimator, "proprio", None), "prior", None)
    if prior is not None:
        fields = [name for name in PRIOR_CONTROL_FIELDS if hasattr(prior, name)]
        for name in fields:
            _validate_tensor(name, getattr(prior, name), robot)
        if len(fields) == len(PRIOR_CONTROL_FIELDS):
            return
    methods = (*endpoints, "estimate") if hasattr(policy, "estimate") else endpoints
    for name in methods:
        method = getattr(policy, name)
        found = False
        for tensors, lower_magnitude in _legacy_pd_controls(method, policy):
            for field, tensor in zip(PRIOR_CONTROL_FIELDS, tensors, strict=True):
                _validate_tensor(field, tensor, robot)
            _validate_tensor("nominal_effort", lower_magnitude, robot)
            found = True
        if (
            model.get("estimator_physics_prior")
            and not found
            and not _inlined_estimator_is_disabled(method)
        ):
            raise ValueError(
                f"Frozen physics prior calibration is unavailable for {name}."
            )


def load_bundle(path, device="cpu", *, manifest: dict | None = None) -> PolicyBundle:
    path = Path(path)
    if manifest is None:
        manifest = json.loads((path / "manifest.json").read_text())
    return _decode_bundle(manifest, str(path / "policy.ts"), device, path)


def load_measured_bundle(
    path, device="cpu", *, manifest: dict | None = None
) -> tuple[PolicyBundle, str]:
    """Bind the parsed deployment manifest and the exact bytes passed to TorchScript."""
    path = Path(path)
    if manifest is None:
        manifest = json.loads((path / "manifest.json").read_text())
    metadata = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    weights = (path / "policy.ts").read_bytes()
    digest = hashlib.sha256(len(metadata).to_bytes(8, "big"))
    digest.update(metadata)
    digest.update(weights)
    bundle = _decode_bundle(manifest, io.BytesIO(weights), device, path)
    return bundle, digest.hexdigest()


def _decode_bundle(manifest: dict, executable, device, path: Path) -> PolicyBundle:
    if manifest.get("format") != BUNDLE_FORMAT or manifest.get("policy_file") != "policy.ts":
        raise ValueError(f"Unsupported policy bundle format or interface: {path}")
    model = manifest["model"]
    validate_architecture(model)
    endpoints = policy_endpoints(model)
    if (
        manifest.get("endpoints") != endpoints
        or manifest.get("input") != INPUT_SPEC
        or manifest.get("output") != OUTPUT_SPEC
    ):
        raise ValueError(f"Unsupported policy endpoints or input specification: {path}")
    robot = RobotControl(**manifest["robot"])
    robot.validate_g1()
    robot.require_hard_limits()
    timing = ControlTiming(**manifest["timing"])
    source = PolicySource(**manifest["source"])
    policy = torch.jit.load(executable, map_location=device).eval()
    if {name for name in ENDPOINTS if hasattr(policy, name)} != endpoints.keys():
        raise ValueError("Bundle policy methods differ from declared endpoints")
    if any(
        tuple(arg.name for arg in getattr(policy, name).schema.arguments[1:]) != POLICY_INPUTS
        for name in endpoints
    ):
        raise ValueError("Bundle policy methods require inputs (history, valid, goal)")
    _validate_frozen_prior_control(policy, robot, model, endpoints)
    sources = {name: PolicySource(**values) for name, values in manifest["encoder_sources"].items()}
    if sources.keys() != endpoints.keys():
        raise ValueError("Bundle encoder provenance differs from declared endpoints")
    return PolicyBundle(
        policy,
        tuple(model["hidden"]),
        robot,
        timing,
        source,
        tuple(endpoints),
        sources,
        model["motion_goal"],
        model.get("gait_clock", False),
    )
