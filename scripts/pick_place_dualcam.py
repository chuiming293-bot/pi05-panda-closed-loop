"""Dual-camera (overview + wrist) strict Panda pick-and-place expert at 20 Hz."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import mujoco
import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent
HOME = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
TOOL_OFFSET = np.array([0.0, 0.0, 0.103])
DEFAULT_CUBE_XY = np.array([0.55, 0.08])
DEFAULT_TARGET_XY = np.array([0.57, -0.20])


def compute_home_rot(model):
    ref = mujoco.MjData(model)
    mujoco.mj_resetData(model, ref)
    ref.qpos[:7] = HOME
    mujoco.mj_forward(model, ref)
    return ref.body("hand").xmat.reshape(3, 3).copy()


def render_camera_256(renderer, data, camera_name):
    renderer.update_scene(data, camera=camera_name)
    frame = renderer.render()
    return Image.fromarray(frame).resize((256, 256), Image.Resampling.BILINEAR)


def run_episode(
    model,
    data,
    renderer,
    out_dir: Path,
    cube_xy=None,
    target_xy=None,
    home_noise: float = 0.0,
    seed: int = 0,
    settle_record_ticks: int = 15,
    save_preview: bool = False,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    mujoco.mj_resetData(model, data)
    rng = np.random.default_rng(seed)

    start_q = np.clip(
        HOME + rng.uniform(-home_noise, home_noise, size=7),
        model.actuator_ctrlrange[:7, 0],
        model.actuator_ctrlrange[:7, 1],
    )
    data.qpos[:7] = start_q
    data.qpos[7:9] = 0.04

    cube_adr = model.jnt_qposadr[model.joint("cube_free").id]
    use_cube_xy = DEFAULT_CUBE_XY if cube_xy is None else np.asarray(cube_xy, dtype=float)
    use_target_xy = DEFAULT_TARGET_XY if target_xy is None else np.asarray(target_xy, dtype=float)
    data.qpos[cube_adr : cube_adr + 2] = use_cube_xy
    model.body("target").pos[:2] = use_target_xy
    data.ctrl[:7] = start_q
    data.ctrl[7] = 255.0
    mujoco.mj_forward(model, data)

    hand_id = model.body("hand").id
    home_rot = compute_home_rot(model)
    cube_start = data.body("cube").xpos.copy()
    actual_target_xy = data.body("target").xpos[:2].copy()
    physics_steps = round(1.0 / (20.0 * model.opt.timestep))

    trajectory = []
    frame_index = 0
    preview_tiles = []

    def record(stage: str, cmd: np.ndarray):
        nonlocal frame_index
        row = {
            "stage": stage,
            "time": float(data.time),
            "state": data.qpos[:9].copy().tolist(),
            "action": cmd.copy().tolist(),
            "cube_xyz": data.body("cube").xpos.copy().tolist(),
        }
        if renderer is not None:
            ov = render_camera_256(renderer, data, "overview")
            wr = render_camera_256(renderer, data, "wrist")
            ov_name = f"overview_{frame_index:04d}.jpg"
            wr_name = f"wrist_{frame_index:04d}.jpg"
            ov.save(out_dir / ov_name, quality=90)
            wr.save(out_dir / wr_name, quality=90)
            row["image"] = ov_name
            row["wrist_image"] = wr_name
            if save_preview and frame_index in (0, 28, 45, 98, 128):
                pair = Image.new("RGB", (512, 256))
                pair.paste(ov, (0, 0))
                pair.paste(wr, (256, 0))
                preview_tiles.append(pair)
            frame_index += 1
        trajectory.append(row)

    def move(stage: str, target_pos, ticks: int, grip: float = 255.0):
        target_pos = np.asarray(target_pos, dtype=float)
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = data.qpos
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        for _ in range(250):
            mujoco.mj_forward(model, scratch)
            hand = scratch.body("hand")
            rot = hand.xmat.reshape(3, 3)
            pos = hand.xpos + rot @ TOOL_OFFSET
            rot_err = 0.5 * sum(np.cross(rot[:, i], home_rot[:, i]) for i in range(3))
            err = np.concatenate((target_pos - pos, rot_err))
            if np.linalg.norm(err) < 0.003:
                break
            mujoco.mj_jac(model, scratch, jacp, jacr, pos, hand_id)
            jac = np.vstack((jacp[:, :7], jacr[:, :7]))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.005 * np.eye(6), err)
            scratch.qpos[:7] += np.clip(dq, -0.08, 0.08)
            scratch.qpos[:7] = np.clip(
                scratch.qpos[:7],
                model.actuator_ctrlrange[:7, 0],
                model.actuator_ctrlrange[:7, 1],
            )
        q_goal = scratch.qpos[:7].copy()
        q_start = data.ctrl[:7].copy()
        move_ticks = max(1, ticks - 2)
        for tick in range(ticks):
            phase = min(1.0, (tick + 1) / move_ticks)
            smooth = phase * phase * (3.0 - 2.0 * phase)
            cmd = np.empty(8, dtype=float)
            cmd[:7] = q_start + smooth * (q_goal - q_start)
            cmd[7] = grip
            # Record (obs_t, action_t) BEFORE applying action_t for exact 20 Hz parity with eval.
            record(stage, cmd)
            data.ctrl[:] = cmd
            for _ in range(physics_steps):
                mujoco.mj_step(model, data)

    cube_start_xy = cube_start[:2]
    move("approach", [cube_start_xy[0], cube_start_xy[1], 0.20], ticks=18, grip=255.0)
    move("descend", [cube_start_xy[0], cube_start_xy[1], 0.027], ticks=18, grip=255.0)
    move("close", [cube_start_xy[0], cube_start_xy[1], 0.027], ticks=14, grip=0.0)
    move("lift", [cube_start_xy[0], cube_start_xy[1], 0.22], ticks=20, grip=0.0)
    move("transfer", [actual_target_xy[0], actual_target_xy[1], 0.22], ticks=24, grip=0.0)
    move("place", [actual_target_xy[0], actual_target_xy[1], 0.035], ticks=18, grip=0.0)
    move("open", [actual_target_xy[0], actual_target_xy[1], 0.035], ticks=12, grip=255.0)
    move("retreat", [actual_target_xy[0], actual_target_xy[1], 0.20], ticks=14, grip=255.0)

    hold_cmd = data.ctrl.copy()
    hold_cmd[7] = 255.0
    stable_ticks = 0
    best_stable_ticks = 0
    target_radius = float(model.geom("target_marker").size[0])
    half = model.geom("cube_geom").size.copy()
    corners = np.array([
        [x, y, z]
        for x in (-half[0], half[0])
        for y in (-half[1], half[1])
        for z in (-half[2], half[2])
    ])

    for tick in range(50):
        if tick < settle_record_ticks:
            record("settle", hold_cmd)
        data.ctrl[:] = hold_cmd
        for _ in range(physics_steps):
            mujoco.mj_step(model, data)
        cube = data.body("cube").xpos.copy()
        rotation = data.geom("cube_geom").xmat.reshape(3, 3)
        corner_xy = (corners @ rotation.T + cube)[:, :2]
        fully_inside = bool(np.all(np.linalg.norm(corner_xy - actual_target_xy, axis=1) <= target_radius))
        on_table = bool(0.020 <= cube[2] <= 0.040)
        stable_ticks = stable_ticks + 1 if (fully_inside and on_table and data.ctrl[7] > 127.5) else 0
        best_stable_ticks = max(best_stable_ticks, stable_ticks)

    if save_preview and preview_tiles:
        grid = Image.new("RGB", (512, 256 * len(preview_tiles)))
        for idx, tile in enumerate(preview_tiles):
            grid.paste(tile, (0, idx * 256))
        grid.save(out_dir / "camera_preview_grid.jpg", quality=92)

    cube_final = data.body("cube").xpos.copy()
    success = best_stable_ticks >= 40
    report = {
        "success": success,
        "cube_start_xyz": cube_start.tolist(),
        "cube_final_xyz": cube_final.tolist(),
        "target_xy": actual_target_xy.tolist(),
        "strict_hold_seconds": best_stable_ticks / 20.0,
        "start_qpos": start_q.tolist(),
        "frames": frame_index,
        "samples": len(trajectory),
        "cameras": ["overview", "wrist"],
        "render_backend": os.environ.get("MUJOCO_GL", "default"),
    }
    (out_dir / "trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=REPO_ROOT / "model" / "scene.xml")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "dualcam_probe")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--cube-xy", nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--target-xy", nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--home-noise", type=float, default=0.06)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--settle-record-ticks", type=int, default=15)
    parser.add_argument("--save-preview", action="store_true")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    renderer = None if args.no_render else mujoco.Renderer(model, height=480, width=640)
    try:
        report = run_episode(
            model=model,
            data=data,
            renderer=renderer,
            out_dir=args.out,
            cube_xy=args.cube_xy,
            target_xy=args.target_xy,
            home_noise=args.home_noise,
            seed=args.seed,
            settle_record_ticks=args.settle_record_ticks,
            save_preview=args.save_preview,
        )
    finally:
        if renderer is not None:
            renderer.close()

    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
