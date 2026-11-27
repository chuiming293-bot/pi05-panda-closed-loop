"""Render a side-by-side (overview + wrist) MP4 video from a recorded closed-loop eval episode."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import mujoco
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
HOME = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])


def ffmpeg_executable() -> str:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError("ffmpeg not found; install ffmpeg or imageio-ffmpeg") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=REPO_ROOT / "model" / "scene.xml")
    parser.add_argument("--eval-dir", type=Path, required=True, help="Directory containing report.json and episode_XX_trajectory.json")
    parser.add_argument("--episode", type=int, default=0, help="Zero-based episode index in report.json")
    parser.add_argument("--out", type=Path, default=Path("dualcam_demo.mp4"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    report = json.loads((args.eval_dir / "report.json").read_text(encoding="utf-8"))
    ep_meta = report["results"][args.episode]
    trajectory = json.loads((args.eval_dir / f"episode_{args.episode:02d}_trajectory.json").read_text(encoding="utf-8"))

    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    cube_adr = model.jnt_qposadr[model.joint("cube_free").id]
    data.qpos[:7] = HOME
    data.qpos[7:9] = 0.04
    data.qpos[cube_adr : cube_adr + 2] = ep_meta["cube_start_xy"]
    model.body("target").pos[:2] = ep_meta["target_xy"]
    data.ctrl[:7] = HOME
    data.ctrl[7] = 255.0
    mujoco.mj_forward(model, data)

    fps = 20
    width, height = 640, 480
    physics_steps = round(1.0 / (fps * model.opt.timestep))
    command = [
        ffmpeg_executable(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width * 2}x{height}",
        "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", str(args.out),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    renderer = mujoco.Renderer(model, height=height, width=width)
    frames = 0

    def write_frame():
        nonlocal frames
        renderer.update_scene(data, camera="overview")
        left = renderer.render()
        renderer.update_scene(data, camera="wrist")
        right = renderer.render()
        combined = np.concatenate([left, right], axis=1)
        process.stdin.write(combined.tobytes())
        frames += 1

    try:
        write_frame()
        for row in trajectory:
            action = np.asarray(row["action"], dtype=float)
            data.ctrl[:7] = np.clip(action[:7], model.actuator_ctrlrange[:7, 0], model.actuator_ctrlrange[:7, 1])
            data.ctrl[7] = 255.0 if action[7] >= 127.5 else 0.0
            for _ in range(physics_steps):
                mujoco.mj_step(model, data)
            write_frame()
        for _ in range(fps):
            write_frame()
    finally:
        renderer.close()
        process.stdin.close()

    error = process.stderr.read().decode("utf-8", errors="replace")
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {error}")
    print(f"Saved {args.out} ({frames} frames, {frames / fps:.2f}s, seed={ep_meta['seed']}, success={ep_meta['success']})", flush=True)


if __name__ == "__main__":
    main()
