"""Diagnostic tool for inspecting PI05 checkpoint config, wrist camera visibility, and eval rollouts."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/mnt/workspace/pi05_panda_lora_dualcam_v2/checkpoints/last/pretrained_model"),
    )
    parser.add_argument("--raw-episode", type=Path, default=Path("/mnt/workspace/pi05_dualcam_raw/episode_001"))
    parser.add_argument("--eval-dir", type=Path, default=Path("/mnt/workspace/pi05_dualcam_v2_eval"))
    args = parser.parse_args()

    cfg_path = args.checkpoint / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        print("=== MODEL CONFIG ===")
        for key in (
            "type", "input_features", "output_features", "chunk_size", "n_action_steps",
            "freeze_vision_encoder", "train_expert_only", "image_resolution",
            "empty_cameras", "normalization_mapping",
        ):
            if key in cfg:
                print(f"  {key}: {cfg[key]}")

    acfg_path = args.checkpoint / "adapter_config.json"
    if acfg_path.exists():
        acfg = json.loads(acfg_path.read_text(encoding="utf-8"))
        print("=== ADAPTER CONFIG ===")
        for key in ("peft_type", "r", "lora_alpha", "target_modules", "modules_to_save"):
            if key in acfg:
                print(f"  {key}: {acfg[key]}")

    if args.raw_episode.exists():
        print(f"=== WRIST CAMERA VISIBILITY ({args.raw_episode.name}) ===")
        for frame_idx in (0, 18, 35, 70, 110):
            img_path = args.raw_episode / f"wrist_{frame_idx:04d}.jpg"
            if img_path.exists():
                arr = np.asarray(Image.open(img_path))
                red = int(((arr[:, :, 0] > 140) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)).sum())
                green = int(((arr[:, :, 1] > 120) & (arr[:, :, 0] < 80) & (arr[:, :, 2] < 90)).sum())
                print(f"  frame {frame_idx:04d}: mean_rgb={arr.mean(axis=(0, 1)).round(1).tolist()} red_px={red} green_px={green}")

    report_path = args.eval_dir / "report.json"
    if report_path.exists():
        print(f"=== EVAL TRAJECTORY DIAGNOSIS ({args.eval_dir.name}) ===")
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        for idx, res in enumerate(rep["results"]):
            trace_path = args.eval_dir / f"episode_{idx:02d}_trajectory.json"
            if not trace_path.exists():
                continue
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            zs = [row["cube_xyz"][2] for row in trace]
            close_steps = [row["step"] for row in trace if row["action"][7] < 127.5]
            open_after = [row["step"] for row in trace if close_steps and row["step"] > close_steps[0] and row["action"][7] >= 127.5]
            tx, ty = res["target_xy"]
            dists = [((row["cube_xyz"][0] - tx) ** 2 + (row["cube_xyz"][1] - ty) ** 2) ** 0.5 for row in trace]
            print(
                f"  seed={res['seed']} ok={str(res['success']):5s} max_z={max(zs):.3f} "
                f"min_tgt_d={min(dists):.3f} final_d={dists[-1]:.3f} "
                f"close_s={close_steps[0] if close_steps else None} "
                f"reopen_s={open_after[0] if open_after else None} close_cnt={len(close_steps)}"
            )


if __name__ == "__main__":
    main()
