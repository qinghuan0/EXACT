"""Inference parity and bundle verification tests for EXACT."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from exact.core.estimator_schema import ESTIMATOR_DIM
from exact.core.reference import GENCOORD_MULTISCALE_GOAL, MOTION_GOALS
from exact.core.robot import (
    CANONICAL_JOINTS,
    G1_ACTION_BOUNDS,
    G1_ACTION_SCALE_FACTOR,
    JOINT_DOF,
    RobotControl,
    g1_body_armatures,
    g1_body_control_parameters,
    g1_default_joint_position,
)
from exact.policy.actor import (
    Actor,
    ForceEstimator,
    PublicPolicy,
    actor_from_architecture,
    validate_architecture,
)
from exact.runtime.bundle import (
    BUNDLE_FORMAT,
    INPUT_SPEC,
    OUTPUT_SPEC,
    ControlTiming,
    PolicySource,
    bundle_manifest,
    load_bundle,
    load_measured_bundle,
)
from exact.runtime.controller import BodyObservation, OnnxPolicyController, PolicyController


def make_g1_robot_control() -> RobotControl:
    kp, kd, effort = g1_body_control_parameters("waist_stiff_v20")
    nominal = g1_default_joint_position()
    return RobotControl(
        joint_names=CANONICAL_JOINTS,
        nominal=tuple(nominal.tolist()),
        action_scale=tuple((G1_ACTION_SCALE_FACTOR * effort / kp).tolist()),
        kp=tuple(kp.tolist()),
        kd=tuple(kd.tolist()),
        effort=tuple(effort.tolist()),
        armature=tuple(g1_body_armatures().tolist()),
        action_lower=(G1_ACTION_BOUNDS[0],) * JOINT_DOF,
        action_upper=(G1_ACTION_BOUNDS[1],) * JOINT_DOF,
        hard_lower=tuple((nominal - 2.0).tolist()),
        hard_upper=tuple((nominal + 2.0).tolist()),
    )


def make_synthetic_policy(
    robot: RobotControl,
    *,
    seed: int = 7,
    motion_goal: str = GENCOORD_MULTISCALE_GOAL,
    motion_goal_vel_clamp: float | None = None,
) -> PublicPolicy:
    gen = torch.Generator().manual_seed(seed)
    actor = Actor(
        torch.tensor(robot.action_lower, dtype=torch.float32),
        torch.tensor(robot.action_upper, dtype=torch.float32),
        hidden=(64, 64),
        encoder_hidden={"motion": (64, 64)},
        interfaces=("motion",),
        latent_dim=16,
        activation="silu",
        motion_goal=motion_goal,
        motion_goal_vel_clamp=motion_goal_vel_clamp,
        action_scale=robot.action_scale,
        action_offset=robot.nominal,
    )
    estimator = ForceEstimator()
    policy = PublicPolicy(actor, estimator).eval()
    with torch.no_grad():
        for param in policy.parameters():
            param.copy_(torch.randn(param.shape, generator=gen) * 0.05)
    return policy


def export_synthetic_bundle(bundle_dir: Path, policy: PublicPolicy, robot: RobotControl) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    history = torch.zeros(2, 50, 93)
    valid = torch.ones(2, 50, dtype=torch.bool)
    goal = torch.zeros(2, 670)
    traced = torch.jit.trace_module(
        policy,
        {"motion": (history, valid, goal), "estimate": (history, valid)},
    ).eval()
    traced.save(str(bundle_dir / "policy.ts"))

    model_meta = {
        **policy.actor.architecture(),
        **policy.estimator.architecture(),
    }
    timing = ControlTiming(physics_period_s=0.005, substeps=4)
    source = PolicySource(
        checkpoint="synthetic.pt",
        variant="ema",
        step=100,
        git_commit="00000000",
        git_tags=("synthetic-test",),
        generation="step-100",
        parent_generation=None,
    )
    manifest = bundle_manifest(model_meta, robot, timing, source, {"motion": source})
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return bundle_dir


@pytest.mark.parametrize("motion_goal", MOTION_GOALS)
@torch.no_grad()
def test_motion_goal_vel_clamp_parity(motion_goal):
    robot = make_g1_robot_control()
    legacy = make_synthetic_policy(robot, motion_goal=motion_goal).actor
    assert "motion_goal_vel_clamp" not in legacy.architecture()

    clamped = make_synthetic_policy(robot, motion_goal=motion_goal, motion_goal_vel_clamp=15.0).actor
    model = clamped.architecture()
    assert model["motion_goal_vel_clamp"] == 15.0
    restored = actor_from_architecture(model, robot).eval()

    norm = legacy.goal_norms["motion"]
    norm.mean.zero_()
    norm.variance.fill_((0.5 - 1e-2) ** 2)
    state = legacy.state_dict()
    for actor in (clamped, restored):
        actor.load_state_dict(state, strict=True)

    within_normalized = torch.zeros(1, 670)
    within_normalized[0, 639] = 30.0
    within_normalized[0, 640:670] = torch.linspace(-10.0, 10.0, 30)
    signs = torch.where(torch.arange(30) % 2 == 0, -1.0, 1.0)
    spike_normalized = torch.zeros(1, 670)
    spike_normalized[0, 639] = 30.0
    spike_normalized[0, 640:670] = signs * 1500.0
    bounded_normalized = torch.zeros(1, 670)
    bounded_normalized[0, 639] = 30.0
    bounded_normalized[0, 640:670] = signs * 15.0
    # A 0.5 normalization denominator represents both ±15 and ±1500 exactly in FP32.
    denominator = norm.variance.sqrt() + 1e-2
    within_goal = within_normalized * denominator + norm.mean
    spike_goal = spike_normalized * denominator + norm.mean
    bounded_goal = bounded_normalized * denominator + norm.mean
    normalized_input = legacy._normalize_motion_goal(within_goal)
    assert bool((normalized_input[..., 640:670].abs() <= 15.0).all())

    history = torch.zeros(1, 50, 93)
    valid = torch.ones(1, 50, dtype=torch.bool)
    force_hat = torch.zeros(1, ESTIMATOR_DIM)
    expected_within = legacy.motion(history, valid, within_goal, force_hat)
    expected_spike = legacy.motion(history, valid, bounded_goal, force_hat)
    for actor in (clamped, restored):
        actual_within = actor.motion(history, valid, within_goal, force_hat)
        actual_spike = actor.motion(history, valid, spike_goal, force_hat)
        assert torch.equal(actual_within, expected_within)
        assert torch.equal(actual_spike, expected_spike)


@pytest.mark.parametrize(
    "value, interface",
    [
        (0, "motion"),
        (-1.0, "motion"),
        (float("inf"), "motion"),
        (float("nan"), "motion"),
        (True, "motion"),
        (15.0, "velocity"),
    ],
)
def test_invalid_motion_goal_vel_clamp(value, interface):
    robot = make_g1_robot_control()
    bounds = torch.tensor(robot.action_lower), torch.tensor(robot.action_upper)
    options = dict(hidden=(8,), encoder_hidden={interface: (8,)}, interfaces=(interface,))
    model = Actor(*bounds, **options).architecture()

    with pytest.raises(ValueError, match="motion_goal_vel_clamp"):
        Actor(*bounds, **options, motion_goal_vel_clamp=value)
    with pytest.raises(ValueError, match="motion_goal_vel_clamp"):
        validate_architecture({**model, "motion_goal_vel_clamp": value})


def test_policy_controller_and_bundle_roundtrip(tmp_path: Path):
    robot = make_g1_robot_control()
    policy = make_synthetic_policy(robot, seed=11)
    bundle_dir = export_synthetic_bundle(tmp_path / "bundle", policy, robot)

    bundle, digest = load_measured_bundle(bundle_dir, device="cpu")
    assert len(digest) == 64
    assert bundle.interfaces == ("motion",)

    ctrl_ts = PolicyController(bundle.policy, bundle.robot, batch_size=2, device="cpu")
    ctrl_eager = PolicyController(policy, robot, batch_size=2, device="cpu")

    gen = torch.Generator().manual_seed(99)
    nominal = torch.tensor(robot.nominal, dtype=torch.float32)
    max_diff = 0.0
    for step in range(25):
        if step in (7, 19):
            idx = torch.tensor([step % 2], dtype=torch.long)
            ctrl_ts.reset(idx)
            ctrl_eager.reset(idx)
        obs = BodyObservation(
            joint_position=nominal + 0.1 * torch.randn(2, JOINT_DOF, generator=gen),
            joint_velocity=0.5 * torch.randn(2, JOINT_DOF, generator=gen),
            gyro=0.2 * torch.randn(2, 3, generator=gen),
            gravity=torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]),
        )
        goal = 0.1 * torch.randn(2, 670, generator=gen)
        a_ts = ctrl_ts.step_motion(obs, goal)
        a_eager = ctrl_eager.step_motion(obs, goal)
        max_diff = max(max_diff, float((a_ts.joint_target - a_eager.joint_target).abs().max()))
    assert max_diff < 1e-6

    # Verify single-slot unbatched controller path and reset isolation.
    single_ctrl = PolicyController(bundle.policy, bundle.robot, batch_size=1, device="cpu")
    obs1 = BodyObservation(
        joint_position=nominal,
        joint_velocity=torch.zeros(JOINT_DOF),
        gyro=torch.zeros(3),
        gravity=torch.tensor([0.0, 0.0, -1.0]),
    )
    act1 = single_ctrl.step_motion(obs1, torch.zeros(670))
    assert act1.clean.shape == (JOINT_DOF,)
    assert act1.joint_target.shape == (JOINT_DOF,)


def test_onnx_controller_parity_with_mock_session():
    robot = make_g1_robot_control()
    policy = make_synthetic_policy(robot, seed=17)

    class _FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name=n) for n in ("history", "valid", "goal")]

        def get_outputs(self):
            return [SimpleNamespace(name="clean")]

        def run(self, _outputs, inputs):
            with torch.no_grad():
                out = policy.motion(
                    torch.from_numpy(inputs["history"]),
                    torch.from_numpy(inputs["valid"]),
                    torch.from_numpy(inputs["goal"]),
                )
            return [out.numpy()]

    ctrl_pt = PolicyController(policy, robot, batch_size=2)
    ctrl_ort = OnnxPolicyController(_FakeSession(), robot, batch_size=2)

    gen = torch.Generator().manual_seed(5)
    nominal = torch.tensor(robot.nominal, dtype=torch.float32)
    for step in range(15):
        if step == 8:
            ctrl_pt.reset(torch.tensor([0]))
            ctrl_ort.reset(torch.tensor([0]))
        obs = BodyObservation(
            joint_position=nominal + 0.05 * torch.randn(2, JOINT_DOF, generator=gen),
            joint_velocity=0.2 * torch.randn(2, JOINT_DOF, generator=gen),
            gyro=0.1 * torch.randn(2, 3, generator=gen),
            gravity=torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]),
        )
        goal = 0.1 * torch.randn(2, 670, generator=gen)
        a_pt = ctrl_pt.step_motion(obs, goal)
        a_ort = ctrl_ort.step_motion(obs, goal)
        assert float((a_pt.joint_target - a_ort.joint_target).abs().max()) < 1e-6


def test_cross_repo_hilac_parity(tmp_path: Path):
    hilac_actor = pytest.importorskip("hilac.policy.actor")
    hilac_bundle = pytest.importorskip("hilac.runtime.bundle")
    hilac_control = pytest.importorskip("hilac.runtime.control")
    hilac_export = pytest.importorskip("hilac.runtime.export")
    hilac_policy_pkg = pytest.importorskip("hilac.policy")
    hilac_robot_mod = pytest.importorskip("hilac.core.robot")
    hilac_wm_est = pytest.importorskip("hilac.world_model.estimator")

    robot = make_g1_robot_control()
    exact_policy = make_synthetic_policy(robot, seed=2026)

    h_actor = hilac_actor.Actor(
        torch.tensor(robot.action_lower, dtype=torch.float32),
        torch.tensor(robot.action_upper, dtype=torch.float32),
        hidden=(64, 64),
        encoder_hidden={"motion": (64, 64)},
        interfaces=("motion",),
        latent_dim=16,
        activation="silu",
        motion_goal=GENCOORD_MULTISCALE_GOAL,
        action_scale=robot.action_scale,
        action_offset=robot.nominal,
    )
    h_est = hilac_wm_est.ForceEstimator()
    h_policy = hilac_policy_pkg.PublicPolicy(h_actor, h_est).eval()
    h_policy.load_state_dict(exact_policy.state_dict(), strict=True)

    h_robot = hilac_robot_mod.RobotControl(**vars(robot))
    h_timing = hilac_bundle.ControlTiming(physics_period_s=0.005, substeps=4)
    h_source = hilac_bundle.PolicySource(
        checkpoint="cross-repo.pt",
        variant="ema",
        step=100,
        git_commit="00000000",
        git_tags=("cross-repo-test",),
        generation="step-100",
        parent_generation=None,
    )
    bundle_dir = tmp_path / "hilac_exported_bundle"
    hilac_export.export_bundle(h_policy, bundle_dir, h_robot, h_timing, h_source)

    loaded_exact = load_bundle(bundle_dir, device="cpu")
    loaded_hilac = hilac_bundle.load_bundle(bundle_dir, device="cpu")

    ctrl_exact_ts = PolicyController(loaded_exact.policy, loaded_exact.robot, batch_size=2)
    ctrl_exact_eager = PolicyController(exact_policy, robot, batch_size=2)
    ctrl_hilac = hilac_control.PolicyController(loaded_hilac.policy, loaded_hilac.robot, 2, "cpu")

    gen = torch.Generator().manual_seed(314)
    nominal = torch.tensor(robot.nominal, dtype=torch.float32)
    max_ts_diff = 0.0
    max_eager_diff = 0.0
    for step in range(55):
        if step in (18, 51):
            idx = torch.tensor([int(step == 51)], dtype=torch.long)
            ctrl_exact_ts.reset(idx)
            ctrl_exact_eager.reset(idx)
            ctrl_hilac.reset(idx)
        q = nominal + 0.08 * torch.randn(2, JOINT_DOF, generator=gen)
        dq = 0.4 * torch.randn(2, JOINT_DOF, generator=gen)
        gyro = 0.2 * torch.randn(2, 3, generator=gen)
        gravity = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
        goal = 0.1 * torch.randn(2, 670, generator=gen)

        act_exact_ts = ctrl_exact_ts.step_motion(BodyObservation(q, dq, gyro, gravity), goal)
        act_exact_eager = ctrl_exact_eager.step_motion(BodyObservation(q, dq, gyro, gravity), goal)
        act_hilac = ctrl_hilac.step_motion(
            hilac_control.BodyObservation(q, dq, gyro, gravity), goal
        )
        max_ts_diff = max(
            max_ts_diff, float((act_exact_ts.joint_target - act_hilac.joint_target).abs().max())
        )
        max_eager_diff = max(
            max_eager_diff,
            float((act_exact_eager.joint_target - act_hilac.joint_target).abs().max()),
        )

    assert max_ts_diff < 1e-6
    assert max_eager_diff < 1e-6


def test_manifest_spec_constants():
    assert BUNDLE_FORMAT == "hilac_policy_bundle_v13"
    assert INPUT_SPEC["history"] == [50, 93]
    assert OUTPUT_SPEC["clean"] == [29]
    assert ESTIMATOR_DIM == 38
    assert isinstance(np.zeros(1), np.ndarray)
