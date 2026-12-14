"""PyTorch inference graph for exported G1 policy bundles.

The public graph consumes a causal body-93 history, validity flags, a selected
reference goal, and an optional interaction estimate. It returns bounded clean
29-DoF actions. No optimizer or gradient-management helpers are part of this
module.
"""

from __future__ import annotations

import math
from copy import deepcopy

import torch
from torch import nn

from exact.core.estimator_schema import (
    ESTIMATOR_DIM,
    ESTIMATOR_STD_FLOORS,
    ESTIMATOR_TORQUE,
    ESTIMATOR_VEL,
    ESTIMATOR_WRENCH,
    POLICY_MASKED_CHANNELS,
    estimator_std_floors,
    resolve_policy_force_mask,
)
from exact.core.reference import MOTION_GOAL_STANDARD, MOTION_GOALS
from exact.core.robot import (
    CANONICAL_JOINTS,
    DEFAULT_INTERFACES,
    endpoint_width,
    selected_interfaces,
)

ENCODER_HISTORY = 10
VELOCITY_HIDDEN = (256, 256)
# Both motion layouts end with ten 3D root linear velocities.
MOTION_GOAL_VEL_SLICE = slice(640, 670)
FORCE_NORM_BOUND = 5.0
FORCE_ESTIMATOR_HIDDEN = (512, 512, 512)
UPPER_START = CANONICAL_JOINTS.index("waist_yaw_joint")


def append_history(history: torch.Tensor, valid: torch.Tensor, observation: torch.Tensor):
    """Append one body-93 frame to each batched causal history."""
    return (
        torch.cat((history[:, 1:], observation[:, None]), 1),
        torch.cat((valid[:, 1:], torch.ones_like(valid[:, :1])), 1),
    )


def fill_history(history: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    first = valid.long().argmax(-1)
    earliest = history.gather(-2, first[..., None, None].expand(*first.shape, 1, history.shape[-1]))
    return torch.where(valid[..., None], history, earliest)


def official_history(history: torch.Tensor) -> torch.Tensor:
    """Convert wire order q,dq,gyro,gravity,action to model order gravity,gyro,q,dq,action."""
    return torch.cat(
        (history[..., 61:64], history[..., 58:61], history[..., :58], history[..., 64:]), -1
    )


def recent_body93(
    history: torch.Tensor,
    valid: torch.Tensor,
    frames: int = ENCODER_HISTORY,
    *,
    validate: bool = True,
) -> torch.Tensor:
    """Return the most recent causal frames after left-padding with the earliest valid row."""
    if validate:
        if history.ndim < 3 or history.shape[-1] != 93:
            raise ValueError("History must have shape [..., time, 93] with a batch dimension")
        if valid.shape != history.shape[:-1]:
            raise ValueError("History validity must match the batch and time dimensions")
        if not 1 <= frames <= history.shape[-2]:
            raise ValueError(f"History must contain at least {frames} frames")
        if not bool(valid[..., -1].all()):
            raise ValueError("The current history frame must be valid")
    return fill_history(history, valid)[..., -frames:, :]


def prepare_recent_history(
    history: torch.Tensor,
    valid: torch.Tensor,
    frames: int = ENCODER_HISTORY,
    *,
    validate: bool = True,
) -> torch.Tensor:
    return official_history(recent_body93(history, valid, frames, validate=validate))


def scaled_tanh(value: torch.Tensor, input_bound: float, output_bound) -> torch.Tensor:
    return output_bound * torch.tanh(value / input_bound)


def bound_normalized_force(
    normalized: torch.Tensor, bound: float = FORCE_NORM_BOUND
) -> torch.Tensor:
    return scaled_tanh(normalized, bound, bound)


def build_mlp(input_dim, hidden_dims, output_dim, *, activation: str = "gelu"):
    layers = []
    nonlinear = {"gelu": nn.GELU, "silu": nn.SiLU}[activation]
    for width in hidden_dims:
        layers.extend((nn.Linear(input_dim, width), nn.LayerNorm(width), nonlinear()))
        input_dim = width
    return nn.Sequential(*layers, nn.Linear(input_dim, output_dim))


class RunningNorm(nn.Module):
    """FP32 population normalization with optional valid-row masking."""

    def __init__(self, width: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("variance", torch.ones(width))
        self.register_buffer("count", torch.zeros(()))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim == 0 or value.shape[-1] != self.mean.numel():
            raise ValueError(f"Expected last dimension {self.mean.numel()}, got {value.shape}")
        return (value - self.mean) / (self.variance.sqrt() + 1e-2)


class EstimatorInputNorm(RunningNorm):
    def __init__(self, std_floors=ESTIMATOR_STD_FLOORS):
        super().__init__(ESTIMATOR_DIM)
        self.register_buffer("std_floor", torch.tensor(std_floors), persistent=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return (value - self.mean) / torch.maximum(self.variance.sqrt(), self.std_floor)


def goal_encoders(widths, latent_dim: int = 32, activation: str = "gelu", *, gait_clock: bool = False):
    return nn.ModuleDict(
        {
            name: build_mlp(
                endpoint_width(name, gait_clock=gait_clock)
                + (0 if name == "motion" else ENCODER_HISTORY * 93),
                hidden,
                latent_dim,
                activation=activation,
            )
            for name, hidden in widths.items()
        }
    )


def _widths(values):
    values = tuple(values)
    if not values or any(type(width) is not int or width <= 0 for width in values):
        raise ValueError(f"Expected positive MLP widths: {values}")
    return values


def _private_endpoints(names, interfaces):
    names = tuple(names)
    if len(names) != len(set(names)) or not set(names) <= set(interfaces) - {"motion"}:
        raise ValueError("Only selected non-motion endpoints may own a private decoder")
    return names


class Actor(nn.Module):
    """Inference-only actor with shared history, goal encoders, and action decoder."""

    def __init__(
        self,
        action_lower,
        action_upper,
        *,
        hidden=(2048, 1024, 512, 256),
        velocity_hidden=VELOCITY_HIDDEN,
        interfaces=DEFAULT_INTERFACES,
        decoder_history=ENCODER_HISTORY,
        motion_goal=MOTION_GOAL_STANDARD,
        encoder_hidden=None,
        latent_dim=32,
        activation="gelu",
        kinematic_decoder=False,
        endpoint_decoders=(),
        action_scale=None,
        action_offset=None,
        force_norm_bound=FORCE_NORM_BOUND,
        root_force_std_floor=None,
        root_torque_std_floor=None,
        joint_torque_std_floor=None,
        zero_policy_force=False,
        policy_force_mask=None,
        gait_clock: bool = False,
        motion_goal_vel_clamp=None,
    ):
        super().__init__()
        self.interfaces = selected_interfaces(interfaces)
        if motion_goal_vel_clamp is not None:
            if "motion" not in self.interfaces:
                raise ValueError("Policy motion_goal_vel_clamp requires the motion interface")
            if (
                type(motion_goal_vel_clamp) not in (float, int)
                or not math.isfinite(motion_goal_vel_clamp)
                or motion_goal_vel_clamp <= 0
            ):
                raise ValueError("Policy motion_goal_vel_clamp must be finite and positive")
        self.motion_goal_vel_clamp = (
            None if motion_goal_vel_clamp is None else float(motion_goal_vel_clamp)
        )
        self.gait_clock = gait_clock
        if decoder_history != ENCODER_HISTORY or motion_goal not in MOTION_GOALS:
            raise ValueError("Policy requires a supported motion goal and ten decoder frames")
        if type(latent_dim) is not int or latent_dim <= 0 or activation not in ("gelu", "silu"):
            raise ValueError("Unsupported policy latent dimension or activation")
        if kinematic_decoder and "motion" not in self.interfaces:
            raise ValueError("Kinematic reconstruction requires the motion encoder")
        self.latent_dim, self.activation = latent_dim, activation
        self.decoder_history = decoder_history
        self.motion_goal = motion_goal if "motion" in self.interfaces else None
        self.hidden = _widths(hidden)
        overrides = {} if encoder_hidden is None else encoder_hidden
        if set(overrides) - set(self.interfaces):
            raise ValueError("Encoder widths specified for an unselected interface")
        self.encoder_hidden = {
            name: _widths(overrides.get(name, self.hidden if name == "motion" else velocity_hidden))
            for name in self.interfaces
        }
        self.register_buffer("action_lower", action_lower.detach().clone())
        self.register_buffer("action_upper", action_upper.detach().clone())
        for name, value, default in (
            ("action_scale", action_scale, 1.0),
            ("action_offset", action_offset, 0.0),
        ):
            parameter = (
                action_lower.new_full((29,), default)
                if value is None
                else torch.as_tensor(value, dtype=action_lower.dtype, device=action_lower.device)
            )
            self.register_buffer(name, parameter.detach().clone(), persistent=False)
        self.encoders = goal_encoders(
            self.encoder_hidden, latent_dim, activation, gait_clock=gait_clock
        )
        self.goal_norms = nn.ModuleDict(
            {
                name: RunningNorm(endpoint_width(name, gait_clock=gait_clock))
                for name in self.interfaces
            }
        )
        self.history_norm = RunningNorm(93)
        self.decoder = build_mlp(
            decoder_history * 93 + latent_dim + ESTIMATOR_DIM,
            self.hidden,
            29,
            activation=activation,
        )
        with torch.no_grad():
            estimator_columns = self.decoder[0].weight[:, -ESTIMATOR_DIM:]
            estimator_columns[:, ESTIMATOR_WRENCH].zero_()
            estimator_columns[:, ESTIMATOR_TORQUE].zero_()
        self.endpoint_decoders = nn.ModuleDict(
            {
                name: deepcopy(self.decoder)
                for name in _private_endpoints(endpoint_decoders, self.interfaces)
            }
        )
        self.force_norm_bound = force_norm_bound
        self.zero_policy_force = zero_policy_force
        self.policy_force_mask = policy_force_mask
        self.force_input_mode = resolve_policy_force_mask(policy_force_mask, zero_policy_force)
        if self.force_input_mode == "none":
            self._decoder_force = torch.zeros_like
        elif self.force_input_mode == "all":
            self.force_output_bound = force_norm_bound
        else:
            output_bound = action_lower.new_full((ESTIMATOR_DIM,), force_norm_bound)
            for channels in POLICY_MASKED_CHANNELS[self.force_input_mode]:
                output_bound[channels] = 0
            self.register_buffer("force_output_bound", output_bound, persistent=False)
        self.root_force_std_floor = root_force_std_floor
        self.root_torque_std_floor = root_torque_std_floor
        self.joint_torque_std_floor = joint_torque_std_floor
        self.force_norm = EstimatorInputNorm(
            estimator_std_floors(
                root_force_floor=root_force_std_floor,
                root_torque_floor=root_torque_std_floor,
                joint_torque_floor=joint_torque_std_floor,
            )
        )

    def architecture(self):
        model = dict(
            hidden=list(self.hidden),
            interfaces=list(self.interfaces),
            encoder_hidden={k: list(v) for k, v in self.encoder_hidden.items()},
            encoder_history=ENCODER_HISTORY,
            decoder_history=self.decoder_history,
            latent_dim=self.latent_dim,
            motion_goal=self.motion_goal,
        )
        if self.activation != "gelu":
            model["activation"] = self.activation
        if self.zero_policy_force:
            model["zero_policy_force"] = True
        if self.policy_force_mask is not None:
            model["policy_force_mask"] = self.force_input_mode
        if self.gait_clock:
            model["gait_clock"] = True
        if self.motion_goal_vel_clamp is not None:
            model["motion_goal_vel_clamp"] = self.motion_goal_vel_clamp
        if self.endpoint_decoders:
            model["endpoint_decoders"] = list(self.endpoint_decoders)
        if self.force_norm_bound != FORCE_NORM_BOUND:
            model["force_norm_bound"] = self.force_norm_bound
        for name in ("root_force_std_floor", "root_torque_std_floor", "joint_torque_std_floor"):
            value = getattr(self, name)
            if value is not None:
                model[name] = value
        return model

    def _normalize_motion_goal(self, motion_goal):
        normalized = self.goal_norms["motion"](motion_goal)
        if self.motion_goal_vel_clamp is None:
            return normalized
        bound = self.motion_goal_vel_clamp
        return torch.cat(
            (
                normalized[..., : MOTION_GOAL_VEL_SLICE.start],
                normalized[..., MOTION_GOAL_VEL_SLICE].clamp(min=-bound, max=bound),
            ),
            dim=-1,
        )

    def motion_latent(self, motion_goal):
        return torch.tanh(self.encoders["motion"](self._normalize_motion_goal(motion_goal)))

    def _recent_history(self, history, valid, *, validate=True):
        prepared = prepare_recent_history(
            history, valid, frames=self.decoder_history, validate=validate
        )
        return self.history_norm(prepared).flatten(-2)

    def _goal_latent(self, goal, branch, recent):
        goal = self.goal_norms[branch](goal)
        return torch.tanh(self.encoders[branch](torch.cat((goal, recent), -1)))

    def interface_latent(self, history, valid, goal, branch, *, validate=True):
        if branch not in self.interfaces:
            raise ValueError(f"Unknown or unselected policy endpoint: {branch}")
        if branch == "motion":
            return self.motion_latent(goal)
        return self._goal_latent(
            goal, branch, self._recent_history(history, valid, validate=validate)
        )

    def velocity_latent(self, history, valid, velocity):
        return self.interface_latent(history, valid, velocity, "velocity")

    def decoder_for(self, endpoint):
        return self.endpoint_decoders[endpoint] if endpoint in self.endpoint_decoders else self.decoder

    def _decoder_force(self, force_hat):
        return scaled_tanh(
            self.force_norm(force_hat), self.force_norm_bound, self.force_output_bound
        )

    def _decode(self, recent, latent, *, force_hat, branch, check_finite=True):
        force = self._decoder_force(force_hat)
        features = torch.cat((latent, recent, force), -1)
        clean = self.decoder_for(branch)(features)
        if check_finite and not bool(torch.isfinite(clean).all()):
            raise FloatingPointError("Non-finite actor output before clamping")
        return clean.clamp(min=self.action_lower, max=self.action_upper)

    def decode(
        self,
        history,
        valid,
        latent,
        *,
        force_hat,
        branch="motion",
        check_finite=True,
    ):
        return self._decode(
            self._recent_history(history, valid, validate=check_finite),
            latent,
            force_hat=force_hat,
            branch=branch,
            check_finite=check_finite,
        )

    def act(self, history, valid, goal, force_hat, *, branch, check_finite=True):
        recent = self._recent_history(history, valid, validate=check_finite)
        latent = (
            self.motion_latent(goal)
            if branch == "motion"
            else self._goal_latent(goal, branch, recent)
        )
        return self._decode(
            recent,
            latent,
            force_hat=force_hat,
            branch=branch,
            check_finite=check_finite,
        )

    def forward(self, history, valid, goal, force_hat, *, branch, check_finite=True):
        return self.act(history, valid, goal, force_hat, branch=branch, check_finite=check_finite)

    def motion(self, history, valid, motion_goal, force_hat):
        return self(history, valid, motion_goal, force_hat, branch="motion")

    def velocity(self, history, valid, velocity, force_hat):
        return self(history, valid, velocity, force_hat, branch="velocity")

    def three_point(self, history, valid, three_point, force_hat):
        return self(history, valid, three_point, force_hat, branch="three_point")

    def five_point(self, history, valid, five_point, force_hat):
        return self(history, valid, five_point, force_hat, branch="five_point")


class ProprioHistoryEncoder(nn.Module):
    def __init__(self, width: int = 128):
        super().__init__()
        self.normalizer = RunningNorm(93)
        self.mlp = build_mlp(ENCODER_HISTORY * 93, (width, width), width)

    def forward(self, history, valid, *, validate=True):
        recent = prepare_recent_history(history, valid, frames=ENCODER_HISTORY, validate=validate)
        return self.mlp(self.normalizer(recent).flatten(-2))


class NoForceEstimator(nn.Module):
    """Parameter-free estimator used by history-only exported policies."""

    def architecture(self):
        return {"history_only": True}

    def forward(self, history, valid, *, validate=True):
        return history.new_zeros((*history.shape[:-2], ESTIMATOR_DIM))


class ForceEstimator(nn.Module):
    """Inference estimator for root wrench, root velocity, and joint torque channels."""

    def __init__(self, *, zero_load: bool = False, skip_all: bool = False, physics_prior=None):
        super().__init__()
        if physics_prior is not None:
            raise ValueError("Physics-prior estimator graphs are not part of the portable runtime")
        self.zero_load, self.skip_all = zero_load, skip_all
        self.uses_physics_prior = False
        self.proprio = ProprioHistoryEncoder(128)
        self.head = build_mlp(128, FORCE_ESTIMATOR_HIDDEN, ESTIMATOR_DIM)

    @classmethod
    def from_architecture(cls, model):
        if model.get("history_only"):
            return NoForceEstimator()
        if model.get("estimator_physics_prior"):
            raise ValueError("Physics-prior estimator graphs are not part of the portable runtime")
        return cls()

    def architecture(self):
        return {"estimator_physics_prior": True} if self.uses_physics_prior else {}

    def get_extra_state(self):
        return torch.tensor((self.zero_load, self.skip_all), dtype=torch.bool)

    def set_extra_state(self, state):
        self.zero_load, self.skip_all = state.tolist()

    @staticmethod
    def mask_load_channels(value):
        return torch.cat(
            (
                torch.zeros_like(value[..., ESTIMATOR_WRENCH]),
                value[..., ESTIMATOR_VEL],
                torch.zeros_like(value[..., ESTIMATOR_TORQUE]),
            ),
            -1,
        )

    def forward(self, history, valid, *, validate=True):
        if self.skip_all:
            return history.new_zeros((*history.shape[:-2], ESTIMATOR_DIM))
        recent = self.proprio(history, valid, validate=validate)
        value = self.head(recent)
        return self.mask_load_channels(value) if self.zero_load else value


class PublicPolicy(nn.Module):
    """Combined estimator and actor inference module."""

    def __init__(self, actor: Actor, estimator: nn.Module):
        super().__init__()
        self.actor, self.estimator = actor, estimator

    def estimate(self, history, valid):
        if self.estimator.architecture().get("history_only"):
            raise ValueError("This history-only policy has no interaction estimate")
        return self.estimator(history, valid)

    def _step(self, history, valid, goal, *, branch, validate=True):
        force_hat = self.estimator(history, valid, validate=validate)
        return self.actor(history, valid, goal, force_hat, branch=branch, check_finite=validate)

    def motion(self, history, valid, goal, *, validate=True):
        return self._step(history, valid, goal, branch="motion", validate=validate)

    def velocity(self, history, valid, goal):
        return self._step(history, valid, goal, branch="velocity")

    def three_point(self, history, valid, goal):
        return self._step(history, valid, goal, branch="three_point")

    def five_point(self, history, valid, goal):
        return self._step(history, valid, goal, branch="five_point")


_FORCE_SETTINGS = (
    "force_norm_bound",
    "root_force_std_floor",
    "root_torque_std_floor",
    "joint_torque_std_floor",
)


def validate_architecture(model):
    if set(model) - {
        "estimator_physics_prior",
        "history_only",
        "zero_policy_force",
        "policy_force_mask",
        "gait_clock",
        "endpoint_decoders",
        "activation",
        "motion_goal_vel_clamp",
        *_FORCE_SETTINGS,
    } != {
        "hidden",
        "interfaces",
        "encoder_hidden",
        "encoder_history",
        "decoder_history",
        "latent_dim",
        "motion_goal",
    }:
        raise ValueError("Unsupported policy architecture fields")
    if "estimator_physics_prior" in model and model["estimator_physics_prior"] is not True:
        raise ValueError("Unsupported estimator_physics_prior setting")
    if "zero_policy_force" in model and model["zero_policy_force"] is not True:
        raise ValueError("Unsupported zero_policy_force setting")
    force_mode = resolve_policy_force_mask(
        model.get("policy_force_mask"), model.get("zero_policy_force", False)
    )
    if "history_only" in model and (
        model["history_only"] is not True
        or force_mode != "none"
        or model.get("estimator_physics_prior")
    ):
        raise ValueError("A history-only policy requires no estimator and a disabled force input")
    if type(model.get("gait_clock", False)) is not bool:
        raise ValueError("Unsupported gait_clock setting")
    for name in (*_FORCE_SETTINGS, "motion_goal_vel_clamp"):
        if name in model:
            value = model[name]
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Policy {name} must be finite and positive")
    names = selected_interfaces(model["interfaces"])
    if "motion_goal_vel_clamp" in model and "motion" not in names:
        raise ValueError("Policy motion_goal_vel_clamp requires the motion interface")
    _private_endpoints(model.get("endpoint_decoders", ()), names)
    if (
        model["decoder_history"] != ENCODER_HISTORY
        or model["encoder_history"] != ENCODER_HISTORY
        or type(model["latent_dim"]) is not int
        or model["latent_dim"] <= 0
        or model["motion_goal"] not in (MOTION_GOALS if "motion" in names else (None,))
        or model.get("activation", "gelu") not in ("gelu", "silu")
        or set(model["encoder_hidden"]) != set(names)
    ):
        raise ValueError("Unsupported policy architecture")
    for widths in (model["hidden"], *model["encoder_hidden"].values()):
        _widths(widths)


def actor_from_architecture(model, robot):
    validate_architecture(model)
    return Actor(
        torch.as_tensor(robot.action_lower),
        torch.as_tensor(robot.action_upper),
        hidden=model["hidden"],
        encoder_hidden=model["encoder_hidden"],
        latent_dim=model["latent_dim"],
        activation=model.get("activation", "gelu"),
        motion_goal=model["motion_goal"] or MOTION_GOAL_STANDARD,
        endpoint_decoders=model.get("endpoint_decoders", ()),
        interfaces=model["interfaces"],
        zero_policy_force=model.get("zero_policy_force", False),
        policy_force_mask=model.get("policy_force_mask"),
        gait_clock=model.get("gait_clock", False),
        motion_goal_vel_clamp=model.get("motion_goal_vel_clamp"),
        action_scale=robot.action_scale,
        action_offset=getattr(robot, "body_default", robot.nominal),
        **{name: model[name] for name in _FORCE_SETTINGS if name in model},
    )
