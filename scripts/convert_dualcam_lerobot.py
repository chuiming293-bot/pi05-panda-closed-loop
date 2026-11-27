"""Convert dual-camera raw Panda demonstrations to a local LeRobotDataset v3."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from lerobot.datasets import LeRobotDataset


TASK = "Pick up the red cube and place it in the green target area."
STATE_NAMES = [f"joint{i}" for i in range(1, 8)] + ["left_finger", "right_finger"]
ACTION_NAMES = [f"joint{i}_target" for i in range(1, 8)] + ["gripper_command"]


def load_rgb_256(path: Path) -> np.ndarray:
    with Image.open(path) as image_file:
        rgb = image_file.convert("RGB")
        if rgb.size != (256, 256):
            rgb = rgb.resize((256, 256), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo-id", default="local/pi05_panda_dualcam_strict")
    args = parser.parse_args()

    source_episodes = []
    for raw_root in args.raw:
        manifest = json.loads((raw_root / "manifest.json").read_text(encoding="utf-8"))
        source_episodes.extend((raw_root, episode) for episode in manifest["episodes"])
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"Output directory already has files: {args.out}")

    features = {
        "observation.images.image": {
            "dtype": "image",
            "shape": (256, 256, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.wrist": {
            "dtype": "image",
            "shape": (256, 256, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (9,),
            "names": STATE_NAMES,
        },
        "action": {
            "dtype": "float32",
            "shape": (8,),
            "names": ACTION_NAMES,
        },
    }
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=20,
        root=args.out,
        robot_type="franka_panda_mujoco",
        features=features,
        use_videos=False,
    )

    total_frames = 0
    for index, (raw_root, episode) in enumerate(source_episodes, start=1):
        episode_dir = raw_root / episode["path"]
        records = json.loads((episode_dir / "trajectory.json").read_text(encoding="utf-8"))
        for record in records:
            dataset.add_frame({
                "observation.images.image": load_rgb_256(episode_dir / record["image"]),
                "observation.images.wrist": load_rgb_256(episode_dir / record["wrist_image"]),
                "observation.state": np.asarray(record["state"], dtype=np.float32),
                "action": np.asarray(record["action"], dtype=np.float32),
                "task": TASK,
            })
            total_frames += 1
        dataset.save_episode()
        if index % 10 == 0 or index <= 3 or index == len(source_episodes):
            print(f"episode {index}/{len(source_episodes)}: {len(records)} frames", flush=True)

    dataset.finalize()
    print(json.dumps({
        "dataset_root": str(args.out),
        "repo_id": args.repo_id,
        "episodes": len(source_episodes),
        "frames": total_frames,
        "fps": 20,
        "cameras": ["observation.images.image", "observation.images.wrist"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
