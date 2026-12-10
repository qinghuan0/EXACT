"""Stateful inference controllers for TorchScript, PyTorch, and ONNX policies."""

from __future__ import annotations

from dataclasses import dataclass
from math import tau
from pathlib import Path

import numpy as np
import torch

from exact.core.robot import RobotControl, endpoint_width
from exact.policy.actor import append_history


@dataclass(frozen=True)
class BodyObservation:
    """Measured G1 position, velocity, gyro, and projected gravity."""

    joint_position: torch.Tensor
    joint_velocity: torch.Tensor
    gyro: torch.Tensor
    gravity: torch.Tensor


def body93_frame(
    observation: BodyObservation,
    nominal: torch.Tensor,
    previous_clean: torch.Tensor,
) -> torch.Tensor:
    return torch.cat(
        (
            observation.joint_position - nominal,
            observation.joint_velocity,
            observation.gyro,
            observation.gravity,
            previous_clean,
        ),
        dim=-1,
    )


@dataclass(frozen=True)
class PolicyAction:
    clean: torch.Tensor
    joint_target: torch.Tensor


ControlAction = PolicyAction


class PolicyOutputError(RuntimeError):
    def __init__(self, message: str, clean=None):
        super().__init__(message)
        self.clean = clean


class ObservationHistory:
    def __init__(self, batch_size: int, device="cpu", dtype=torch.float32):
        self.frames = torch.zeros(batch_size, 50, 93, device=device, dtype=dtype)
        self.valid = torch.zeros(batch_size, 50, dtype=torch.bool, device=device)

    def reset(self, indices=None):
        indices = slice(None) if indices is None else indices
        self.frames[indices] = 0
        self.valid[indices] = False

    def with_frame(self, observation):
        return append_history(self.frames, self.valid, observation)


def _effective_speed(command: torch.Tensor) -> torch.Tensor:
    vx, vy, wz = command.unbind(-1)
    squared = vx.square() + vy.square() + (0.35 * wz).square()
    return torch.where(squared == 0, torch.zeros_like(squared), squared.sqrt())


def _stride_frequency(speed: torch.Tensor) -> torch.Tensor:
    return 0.54 + 0.44 * speed.clamp(0.0, 1.5)


def _clock_features(phase: torch.Tensor, amplitude: torch.Tensor) -> torch.Tensor:
    angle = (tau * phase).double()
    return torch.stack(
        (amplitude * angle.sin().to(phase.dtype), amplitude * angle.cos().to(phase.dtype)),
        dim=-1,
    )


def _step_clock(
    phase: torch.Tensor,
    amplitude: torch.Tensor,
    command: torch.Tensor,
    dt: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(dt, torch.Tensor):
        dt = phase.new_full((), dt)
    speed = _effective_speed(command)
    moving = speed > 1e-3
    phase_m = (phase + dt * _stride_frequency(speed)).remainder(1.0)
    amp_m = (amplitude + dt / 0.16).clamp_max(1.0)
    first, second = 0.25, 0.75
    d25, d75 = (first - phase).remainder(1.0), (second - phase).remainder(1.0)
    forward_ds = torch.where(d25 <= d75, first, second).to(phase)
    circular_ds = torch.where(phase < 0.5, first, second).to(phase)
    distance = torch.minimum(d25, d75)
    increment = dt * 0.60
    advancing = (amplitude > 0) & (distance > increment) & (distance < 0.45)
    amp_decayed = (amplitude - dt / 0.20).clamp_min(0.0)
    snapped = torch.where(
        distance <= increment,
        forward_ds,
        torch.where(amp_decayed == 0, circular_ds, phase),
    )
    phase_s = torch.where(advancing, (phase + increment).remainder(1.0), snapped)
    amp_s = torch.where(advancing, amplitude, amp_decayed)
    return torch.where(moving, phase_m, phase_s), torch.where(moving, amp_m, amp_s)


def _as_batch(value: torch.Tensor, width: int, batch_size: int) -> tuple[torch.Tensor, bool]:
    value = torch.as_tensor(value)
    if value.shape == (width,):
        if batch_size != 1:
            raise ValueError(f"Expected a batch of {batch_size}, got single value with shape {value.shape}")
        return value.unsqueeze(0), True
    if value.shape != (batch_size, width):
        raise ValueError(f"Expected shape {(batch_size, width)}, got {tuple(value.shape)}")
    return value, False


class PolicyController:
    """Retain one 50-frame public history per environment slot."""

    def __init__(
        self,
        policy,
        robot: RobotControl,
        batch_size: int = 1,
        device="cpu",
        *,
        gait_clock: bool = False,
        dt: float = 0.02,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.policy = policy
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.history = ObservationHistory(batch_size, self.device)
        self.nominal = torch.as_tensor(robot.nominal, dtype=torch.float32, device=self.device)
        self.action_scale = torch.as_tensor(robot.action_scale, dtype=torch.float32, device=self.device)
        self.previous_clean = torch.zeros(batch_size, 29, device=self.device)
        self.gait_clock, self.dt = gait_clock, dt
        self.issued_goal = None
        if gait_clock:
            self.clock_phase = self.previous_clean.new_full((batch_size,), 0.25)
            self.clock_amp = torch.zeros_like(self.clock_phase)

    def reset(self, slots=None):
        indices = slice(None) if slots is None else slots
        self.history.reset(indices)
        self.previous_clean[indices] = 0
        if self.gait_clock:
            self.clock_phase[indices], self.clock_amp[indices] = 0.25, 0.0

    @torch.no_grad()
    def step(self, branch: str, observation: BodyObservation, goal: torch.Tensor) -> PolicyAction:
        q, single = _as_batch(observation.joint_position, 29, self.batch_size)
        dq, dq_single = _as_batch(observation.joint_velocity, 29, self.batch_size)
        gyro, gyro_single = _as_batch(observation.gyro, 3, self.batch_size)
        gravity, gravity_single = _as_batch(observation.gravity, 3, self.batch_size)
        if not (single == dq_single == gyro_single == gravity_single):
            raise ValueError("Observation fields must use the same batch shape")
        q = q.to(self.device)
        dq = dq.to(self.device)
        gyro = gyro.to(self.device)
        gravity = gravity.to(self.device)
        goal_width = endpoint_width(branch, gait_clock=False)
        goal_batch, goal_single = _as_batch(goal, goal_width, self.batch_size)
        if goal_single != single:
            raise ValueError("Goal and observation must use the same batch shape")
        goal_batch = goal_batch.to(self.device)
        observation = BodyObservation(q, dq, gyro, gravity)
        frame = body93_frame(observation, self.nominal, self.previous_clean)
        history, valid = self.history.with_frame(frame)
        clocked = (
            self.gait_clock
            and branch in ("velocity", "three_point")
            and goal_batch.shape[-1] == endpoint_width(branch)
        )
        if clocked:
            phase, amp = _step_clock(
                self.clock_phase,
                self.clock_amp,
                goal_batch[..., -3:],
                self.dt,
            )
            goal_batch = torch.cat((goal_batch, _clock_features(phase, amp)), -1)
        endpoint = getattr(self.policy, branch)
        clean = endpoint(history, valid, goal_batch)
        if not isinstance(clean, torch.Tensor) or clean.shape != self.previous_clean.shape:
            raise PolicyOutputError(
                f"Policy must return an action tensor with shape {tuple(self.previous_clean.shape)}",
                clean,
            )
        target = self.nominal + self.action_scale * clean
        if not torch.isfinite(target).all():
            raise PolicyOutputError("Policy returned a non-finite action or joint target", clean)
        self.history.frames, self.history.valid = history, valid
        self.previous_clean.copy_(clean)
        self.issued_goal = goal_batch
        if clocked:
            self.clock_phase, self.clock_amp = phase, amp
        action = PolicyAction(clean, target)
        if single:
            return PolicyAction(clean[0], target[0])
        return action

    def step_velocity(self, observation, velocity):
        return self.step("velocity", observation, velocity)

    def step_motion(self, observation, motion_goal):
        return self.step("motion", observation, motion_goal)

    def step_three_point(self, observation, goal):
        return self.step("three_point", observation, goal)

    def step_five_point(self, observation, goal):
        return self.step("five_point", observation, goal)


class OnnxPolicyController(PolicyController):
    """ONNX Runtime controller with the same per-slot history semantics."""

    def __init__(
        self,
        session_or_path,
        robot: RobotControl,
        batch_size: int = 1,
        device="cpu",
        *,
        gait_clock: bool = False,
        dt: float = 0.02,
        providers=None,
    ):
        if hasattr(session_or_path, "run"):
            session = session_or_path
        else:
            try:
                import onnxruntime as ort
            except ImportError as error:
                raise ImportError("onnxruntime is required for OnnxPolicyController") from error
            options = {} if providers is None else {"providers": providers}
            session = ort.InferenceSession(str(Path(session_or_path)), **options)
        self.session = session
        self._input_names = tuple(item.name for item in session.get_inputs())
        self._output_names = tuple(item.name for item in session.get_outputs())
        if not {"history", "valid", "goal"} <= set(self._input_names):
            raise ValueError(f"ONNX policy inputs must include history, valid, goal, got {self._input_names}")
        super().__init__(self, robot, batch_size, device, gait_clock=gait_clock, dt=dt)

    def _run(self, branch, history, valid, goal):
        del branch
        values = {
            "history": history.detach().cpu().numpy().astype(np.float32, copy=False),
            "valid": valid.detach().cpu().numpy().astype(np.bool_, copy=False),
            "goal": goal.detach().cpu().numpy().astype(np.float32, copy=False),
        }
        outputs = self.session.run(list(self._output_names[:1]), values)
        if not outputs:
            raise PolicyOutputError("ONNX policy returned no output")
        return torch.as_tensor(outputs[0], dtype=torch.float32, device=self.device)

    def __getattr__(self, name):
        if name in {"motion", "velocity", "three_point", "five_point"}:
            return lambda history, valid, goal, _name=name: self._run(_name, history, valid, goal)
        return super().__getattribute__(name)
