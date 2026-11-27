"""In-process batch collector for dual-camera strict Panda demonstrations."""

import argparse
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import mujoco
import numpy as np

from pick_place_dualcam import REPO_ROOT, run_episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=REPO_ROOT / "model" / "scene.xml")
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--home-noise", type=float, default=0.06)
    parser.add_argument("--settle-record-ticks", type=int, default=15)
    parser.add_argument("--out", type=Path, default=Path("/mnt/workspace/pi05_dualcam_raw"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=480, width=640)

    rng = np.random.default_rng(args.seed)
    successes = []
    attempts = 0
    max_attempts = args.episodes * 3

    try:
        while len(successes) < args.episodes and attempts < max_attempts:
            attempts += 1
            cube_xy = [round(float(rng.uniform(0.52, 0.59)), 4), round(float(rng.uniform(0.04, 0.12)), 4)]
            target_xy = [round(float(rng.uniform(0.53, 0.62)), 4), round(float(rng.uniform(-0.24, -0.16)), 4)]
            episode_dir = args.out / f"episode_{len(successes) + 1:03d}"
            if episode_dir.exists():
                shutil.rmtree(episode_dir)
            report = run_episode(
                model=model,
                data=data,
                renderer=renderer,
                out_dir=episode_dir,
                cube_xy=cube_xy,
                target_xy=target_xy,
                home_noise=args.home_noise,
                seed=args.seed + attempts,
                settle_record_ticks=args.settle_record_ticks,
                save_preview=(len(successes) == 0),
            )
            if report["success"]:
                successes.append({
                    "path": episode_dir.name,
                    "cube_xy": cube_xy,
                    "target_xy": target_xy,
                    "frames": report["frames"],
                })
                if len(successes) % 10 == 0 or len(successes) <= 3 or len(successes) == args.episodes:
                    print(
                        f"attempt {attempts}: success ({len(successes)}/{args.episodes}, frames={report['frames']})",
                        flush=True,
                    )
            else:
                shutil.rmtree(episode_dir, ignore_errors=True)
                print(
                    f"attempt {attempts}: miss (hold={report['strict_hold_seconds']:.2f}s, {len(successes)}/{args.episodes})",
                    flush=True,
                )
    finally:
        renderer.close()

    manifest = {
        "requested": args.episodes,
        "successful": len(successes),
        "attempts": attempts,
        "cameras": ["overview", "wrist"],
        "episodes": successes,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("requested", "successful", "attempts")}, indent=2), flush=True)
    if len(successes) < args.episodes:
        raise SystemExit("Not enough successful episodes; existing successful trajectories are saved.")


if __name__ == "__main__":
    main()
