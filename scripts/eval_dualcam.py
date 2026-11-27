"""Measure strict pick-and-place success over seeded dual-camera PI05 rollouts."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import torchvision  # Load Torch/Triton before OSMesa to avoid a library-order crash.
import triton
from PIL import Image

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.processor import policy_output_to_transition, transition_to_policy_action

import mujoco


REPO_ROOT = Path(__file__).resolve().parent.parent
HOME = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
DEFAULT_CUBE_XY = np.array([0.55, 0.08])
DEFAULT_TARGET_XY = np.array([0.57, -0.20])
TASK = "Pick up the red cube and place it in the green target area."


def render_tensor(renderer, data, camera_name: str) -> torch.Tensor:
    renderer.update_scene(data, camera=camera_name)
    image = np.asarray(
        Image.fromarray(renderer.render()).resize((256, 256), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    return torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=REPO_ROOT / "model" / "scene.xml")
    parser.add_argument("--dataset", type=Path, default=Path("/mnt/workspace/pi05_dualcam_lerobot_dataset"))
    parser.add_argument("--repo-id", default="local/pi05_panda_dualcam_strict")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/mnt/workspace/pi05_panda_lora_dualcam_v2/checkpoints/last/pretrained_model"),
    )
    parser.add_argument("--out", type=Path, default=Path("/mnt/workspace/pi05_dualcam_v2_eval"))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=220)
    parser.add_argument("--hold-seconds", type=float, default=2.0)
    parser.add_argument("--action-steps", type=int, default=10)
    parser.add_argument("--randomize", action="store_true", help="Randomize cube/target XY across episodes")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    meta = LeRobotDatasetMetadata(args.repo_id, root=args.dataset)
    cfg = PreTrainedConfig.from_pretrained(str(args.checkpoint))
    cfg.pretrained_path = args.checkpoint
    cfg.device = "cuda"
    cfg.compile_model = False
    cfg.n_action_steps = args.action_steps
    policy = make_policy(cfg=cfg, ds_meta=meta)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=args.checkpoint,
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )

    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=480, width=640)
    cube_adr = model.jnt_qposadr[model.joint("cube_free").id]
    target_radius = float(model.geom("target_marker").size[0])
    cube_halfsize = model.geom("cube_geom").size.copy()
    corners = np.array([
        [x, y, z]
        for x in (-cube_halfsize[0], cube_halfsize[0])
        for y in (-cube_halfsize[1], cube_halfsize[1])
        for z in (-cube_halfsize[2], cube_halfsize[2])
    ])
    physics_steps = round(1.0 / (20.0 * model.opt.timestep))
    hold_required = max(1, round(args.hold_seconds * 20))
    results = []

    try:
        for episode in range(args.episodes):
            seed = args.seed_start + episode
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)
            rng = np.random.default_rng(seed)

            policy.reset()
            preprocessor.reset()
            postprocessor.reset()
            mujoco.mj_resetData(model, data)

            if args.randomize:
                cube_xy = np.array([rng.uniform(0.52, 0.59), rng.uniform(0.04, 0.12)])
                target_xy = np.array([rng.uniform(0.53, 0.62), rng.uniform(-0.24, -0.16)])
            else:
                cube_xy = DEFAULT_CUBE_XY.copy()
                target_xy = DEFAULT_TARGET_XY.copy()

            data.qpos[:7] = HOME
            data.qpos[7:9] = 0.04
            data.qpos[cube_adr : cube_adr + 2] = cube_xy
            model.body("target").pos[:2] = target_xy
            data.ctrl[:7] = HOME
            data.ctrl[7] = 255.0
            mujoco.mj_forward(model, data)

            hold = 0
            max_hold = 0
            trace = []
            success = False
            for step in range(args.max_steps):
                observation = {
                    "observation.images.image": render_tensor(renderer, data, "overview"),
                    "observation.images.wrist": render_tensor(renderer, data, "wrist"),
                    "observation.state": torch.from_numpy(data.qpos[:9].copy()).unsqueeze(0).float(),
                    "task": [TASK],
                }
                with torch.inference_mode():
                    processed = preprocessor(observation)
                    action = transition_to_policy_action(
                        policy_output_to_transition(policy.select_action(processed))
                    )
                    raw = postprocessor(action).squeeze(0).detach().cpu().numpy()
                data.ctrl[:7] = np.clip(raw[:7], model.actuator_ctrlrange[:7, 0], model.actuator_ctrlrange[:7, 1])
                data.ctrl[7] = 255.0 if raw[7] >= 127.5 else 0.0
                for _ in range(physics_steps):
                    mujoco.mj_step(model, data)
                cube = data.body("cube").xpos.copy()
                rotation = data.geom("cube_geom").xmat.reshape(3, 3)
                corner_xy = (corners @ rotation.T + cube)[:, :2]
                fully_inside = bool(np.all(np.linalg.norm(corner_xy - target_xy, axis=1) <= target_radius))
                released = bool(data.ctrl[7] > 127.5)
                on_table = bool(0.020 <= cube[2] <= 0.040)
                hold = hold + 1 if (fully_inside and released and on_table) else 0
                max_hold = max(max_hold, hold)
                success = hold >= hold_required
                trace.append({
                    "step": step,
                    "action": raw.tolist(),
                    "cube_xyz": cube.tolist(),
                    "fully_inside": fully_inside,
                    "hold_seconds": hold / 20.0,
                })
                if success:
                    break

            result = {
                "seed": seed,
                "success": success,
                "steps": len(trace),
                "max_continuous_hold_seconds": max_hold / 20.0,
                "cube_start_xy": cube_xy.tolist(),
                "target_xy": target_xy.tolist(),
                "cube_final_xyz": data.body("cube").xpos.copy().tolist(),
            }
            results.append(result)
            (args.out / f"episode_{episode:02d}_trajectory.json").write_text(json.dumps(trace), encoding="utf-8")
            print(f"{episode + 1}/{args.episodes} seed={seed} success={success} hold={max_hold / 20.0:.2f}s", flush=True)
    finally:
        renderer.close()

    successes = sum(r["success"] for r in results)
    report = {
        "episodes": args.episodes,
        "successes": successes,
        "success_rate": successes / args.episodes,
        "randomized": args.randomize,
        "criterion": f"cube fully inside target, gripper open, on table for {args.hold_seconds}s",
        "action_steps": args.action_steps,
        "checkpoint": str(args.checkpoint),
        "results": results,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"successes": successes, "episodes": args.episodes, "success_rate": report["success_rate"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
