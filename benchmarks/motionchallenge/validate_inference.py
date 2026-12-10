"""Validate standalone tensor_adapter parity, resets, joint permutations, and 4096-env batching."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from tensor_adapter import ExactMotionPolicy  # noqa: E402


def _quat_mul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.split(a, 4, axis=-1)
    bw, bx, by, bz = np.split(b, 4, axis=-1)
    return np.concatenate(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def _quat_conj_np(q: np.ndarray) -> np.ndarray:
    return np.concatenate((q[..., :1], -q[..., 1:]), axis=-1)


def _quat_rotate_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = q[..., 1:]
    qw = q[..., :1]
    t = 2.0 * np.cross(qv, v, axis=-1)
    return v + qw * t + np.cross(qv, t, axis=-1)


def _quat_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - w * z)
    r02 = 2 * (x * z + w * y)
    r10 = 2 * (x * y + w * z)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - w * x)
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    return np.stack((r00, r01, r02, r10, r11, r12, r20, r21, r22), axis=-1).reshape(*q.shape[:-1], 3, 3)


def validate_parity(
    adapter_root: Path,
    weights_dir: Path,
    *,
    ticks: int = 55,
    slots: int = 2,
    seed: int = 4817,
    device: str = "cpu",
) -> dict:
    runtime = json.loads((adapter_root / "runtime.mjwarp.json").read_text())
    spec = json.loads((weights_dir / "manifest.json").read_text())
    names = list(spec["robot"]["joint_names"])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(names))
    sim_names = [names[i] for i in idx]
    inv_idx = np.argsort(idx)

    model = ExactMotionPolicy(adapter_root, runtime, sim_names, slots, device, weights_dir)
    native = torch.jit.load(str(weights_dir / spec.get("policy_file", "policy.ts")), map_location=device).eval()

    nominal = np.asarray(spec["robot"]["nominal"], dtype=np.float32)
    scale = np.asarray(spec["robot"]["action_scale"], dtype=np.float32)
    kp = np.asarray(spec["robot"]["kp"], dtype=np.float32)
    kd = np.asarray(spec["robot"]["kd"], dtype=np.float32)

    history = np.zeros((slots, 50, 93), dtype=np.float32)
    valid = np.zeros((slots, 50), dtype=bool)
    prev = np.zeros((slots, len(names)), dtype=np.float32)
    max_err = 0.0

    with torch.inference_mode():
        for tick in range(ticks):
            if tick in (0, 18, 51):
                lanes = list(range(slots)) if tick == 0 else [int(tick == 51) % slots]
                model.reset(torch.as_tensor(lanes, device=device, dtype=torch.long))
                history[lanes] = 0
                valid[lanes] = False
                prev[lanes] = 0

            raw_root = rng.normal(size=(slots, 4)).astype(np.float32)
            raw_root /= np.linalg.norm(raw_root, axis=-1, keepdims=True)
            raw_ref_q = rng.normal(size=(slots, 10, 4)).astype(np.float32)
            raw_ref_q /= np.linalg.norm(raw_ref_q, axis=-1, keepdims=True)

            q = rng.normal(size=(slots, len(names))).astype(np.float32) * 0.4
            dq = rng.normal(size=(slots, len(names))).astype(np.float32) * 1.2
            gyro = rng.normal(size=(slots, 3)).astype(np.float32) * 0.8
            jq = rng.normal(size=(slots, 10, len(names))).astype(np.float32) * 0.4
            jv = rng.normal(size=(slots, 10, len(names))).astype(np.float32) * 1.2
            lv = rng.normal(size=(slots, 10, 3)).astype(np.float32) * 0.8

            root_xyzw = raw_root[:, [1, 2, 3, 0]]
            ref_xyzw = raw_ref_q[:, :, [1, 2, 3, 0]]

            state = SimpleNamespace(
                joint_position_rad=torch.as_tensor(q[:, idx].copy(), device=device),
                joint_velocity_rad_s=torch.as_tensor(dq[:, idx].copy(), device=device),
                root_orientation_xyzw=torch.as_tensor(root_xyzw.copy(), device=device),
                root_angular_velocity_world_rad_s=torch.as_tensor(gyro.copy(), device=device),
            )
            reference = SimpleNamespace(
                joint_position_rad=torch.as_tensor(jq[:, :, idx].copy(), device=device),
                joint_velocity_rad_s=torch.as_tensor(jv[:, :, idx].copy(), device=device),
                root_orientation_xyzw=torch.as_tensor(ref_xyzw.copy(), device=device),
                root_linear_velocity_world_m_s=torch.as_tensor(lv.copy(), device=device),
            )

            root_conj = _quat_conj_np(raw_root)
            body_gyro = _quat_rotate_np(root_conj, gyro)
            gravity = _quat_rotate_np(root_conj, np.broadcast_to(np.array([0.0, 0.0, -1.0], np.float32), (slots, 3)))
            history[:, :-1] = history[:, 1:]
            history[:, -1] = np.concatenate((q - nominal, dq, body_gyro, gravity, prev), axis=-1)
            valid[:, :-1] = valid[:, 1:]
            valid[:, -1] = True

            rel = _quat_mul_np(root_conj[:, None, :], raw_ref_q)
            rot6d = _quat_to_rotmat_np(rel)[..., :2].reshape(slots, 60)
            vel = _quat_rotate_np(root_conj[:, None, :], lv).reshape(slots, 30)
            joints = np.concatenate((jq, jv), axis=-1).reshape(slots, 580)
            goal = np.concatenate((joints, rot6d, vel), axis=-1).astype(np.float32)

            expected_clean = native.motion(
                torch.as_tensor(history.copy(), device=device),
                torch.as_tensor(valid.copy(), device=device),
                torch.as_tensor(goal.copy(), device=device),
            ).cpu().numpy()

            cmds = model.act(state, reference).cpu().numpy()
            assert np.allclose(cmds[:, 2], kp[idx], atol=1e-6, rtol=0)
            assert np.allclose(cmds[:, 3], kd[idx], atol=1e-6, rtol=0)
            assert np.all(cmds[:, [1, 4]] == 0)

            expected_target_sim = (nominal + scale * expected_clean)[:, idx]
            max_err = max(max_err, float(np.max(np.abs(cmds[:, 0] - expected_target_sim))))
            prev[:] = model.previous_clean.cpu().numpy()
            assert np.allclose(cmds[:, 0, inv_idx], nominal + scale * prev, atol=1e-5, rtol=0)

    if max_err >= 1e-5:
        raise ValueError(f"Parity check exceeded 1e-5 rad: {max_err}")
    return {
        "ticks": ticks,
        "lanes": slots,
        "independent_lane_resets": [18, 51],
        "seed": seed,
        "permuted_joint_order": True,
        "max_abs_target_rad": max_err,
        "kp_kd_match": True,
    }


def validate_full_batch(
    adapter_root: Path,
    weights_dir: Path,
    *,
    slots: int = 4096,
    steps: int = 4,
    device: str = "cpu",
) -> dict:
    runtime = json.loads((adapter_root / "runtime.mjwarp.json").read_text())
    spec = json.loads((weights_dir / "manifest.json").read_text())
    names = list(spec["robot"]["joint_names"])

    model = ExactMotionPolicy(adapter_root, runtime, names, slots, device, weights_dir)
    gen = torch.Generator(device="cpu").manual_seed(1234)

    q = (torch.randn(slots, len(names), generator=gen) * 0.2).to(device)
    dq = (torch.randn(slots, len(names), generator=gen) * 0.5).to(device)
    root_xyzw = torch.randn(slots, 4, generator=gen).to(device)
    root_xyzw = root_xyzw / root_xyzw.norm(dim=-1, keepdim=True)
    gyro = (torch.randn(slots, 3, generator=gen) * 0.3).to(device)
    ref_q = (torch.randn(slots, 10, len(names), generator=gen) * 0.2).to(device)
    ref_dq = (torch.randn(slots, 10, len(names), generator=gen) * 0.5).to(device)
    ref_xyzw = torch.randn(slots, 10, 4, generator=gen).to(device)
    ref_xyzw = ref_xyzw / ref_xyzw.norm(dim=-1, keepdim=True)
    ref_lv = (torch.randn(slots, 10, 3, generator=gen) * 0.3).to(device)

    state = SimpleNamespace(
        joint_position_rad=q,
        joint_velocity_rad_s=dq,
        root_orientation_xyzw=root_xyzw,
        root_angular_velocity_world_rad_s=gyro,
    )
    reference = SimpleNamespace(
        joint_position_rad=ref_q,
        joint_velocity_rad_s=ref_dq,
        root_orientation_xyzw=ref_xyzw,
        root_linear_velocity_world_m_s=ref_lv,
    )

    for step in range(steps):
        if step == 2:
            reset_ids = torch.arange(0, slots, 2, device=device, dtype=torch.long)
            model.reset(reset_ids)
        cmds = model.act(state, reference)
        assert cmds.shape == (slots, 5, len(names))
        assert bool(torch.isfinite(cmds).all())

    # After resetting even slots at step 2 and advancing 2 ticks, odd and even slots with identical inputs differ only via history if non-identical; verify isolation explicitly.
    reset_model = ExactMotionPolicy(adapter_root, runtime, names, 4, device, weights_dir)
    s4 = SimpleNamespace(
        joint_position_rad=q[:4].clone(),
        joint_velocity_rad_s=dq[:4].clone(),
        root_orientation_xyzw=root_xyzw[:4].clone(),
        root_angular_velocity_world_rad_s=gyro[:4].clone(),
    )
    r4 = SimpleNamespace(
        joint_position_rad=ref_q[:4].clone(),
        joint_velocity_rad_s=ref_dq[:4].clone(),
        root_orientation_xyzw=ref_xyzw[:4].clone(),
        root_linear_velocity_world_m_s=ref_lv[:4].clone(),
    )
    reset_model.act(s4, r4)
    before = reset_model.history[1].clone()
    reset_model.reset(torch.tensor([0, 2], device=device))
    assert bool((reset_model.history[[0, 2]] == 0).all())
    assert bool(torch.equal(reset_model.history[1], before))

    return {
        "slots": slots,
        "steps": steps,
        "device": device,
        "output_shape": [slots, 5, len(names)],
        "finite": True,
        "reset_slot_isolation_passed": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate standalone MotionChallenge adapter")
    parser.add_argument("--root", type=Path, default=_HERE)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-slots", type=int, default=4096)
    parser.add_argument("--output-dir", type=Path, default=_HERE / "validation")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    parity = validate_parity(args.root, args.weights, device=args.device)
    batch = validate_full_batch(args.root, args.weights, slots=args.batch_slots, device=args.device)
    (args.output_dir / "parity.json").write_text(json.dumps(parity, indent=2) + "\n")
    (args.output_dir / "full-batch-4096.json").write_text(json.dumps(batch, indent=2) + "\n")
    print(json.dumps({"parity": parity, "full_batch": batch}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
