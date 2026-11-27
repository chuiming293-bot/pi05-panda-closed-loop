# π0.5 Franka Panda Dual-Camera Closed-Loop Pick-and-Place (MuJoCo + LeRobot)

在**单张 NVIDIA A10（24 GB）无头云端环境**上，基于 **MuJoCo（OSMesa）** 与 **LeRobot 0.7.0** 完整复现 **π₀.₅（PaliGemma-2B + Gemma-300M Flow Matching）LoRA 微调与严格闭环抓放**，并记录了从 `30% → 40% → 90%` 的完整诊断与消融过程。

- **严格固定位置闭环成功率**：**9 / 10（90%）**，平均落点误差 **1.24 cm**（最优 **3.7 mm**）
- **随机方块 + 随机目标位置泛化成功率**：**9 / 10（90%）**，平均落点误差 **1.61 cm**（最优 **7.7 mm**）
- **单卡显存与耗时**：NVIDIA A10 峰值显存 **9.89 GB**，仅需 **6,000 步（约 2.2 小时）** 即可复现

![Panda Tabletop Scene](assets/day2_pick_place_preview.jpg)

---

## 1. 任务与严格成功判定

- **仿真平台**：MuJoCo 3.3.7（OSMesa 无头软件渲染），Franka Emika Panda 7-DoF 机械臂 + 二指平行夹爪
- **任务指令**：`"Pick up the red cube and place it in the green target area."`
- **观测与动作接口（20 Hz）**：
  - 双视角图像：`observation.images.image`（第三人称全局相机 `overview`，`256×256` RGB）+ `observation.images.wrist`（末端腕部相机 `wrist`，`256×256` RGB）
  - 本体状态：`observation.state`（9 维 `float32`：`joint1..7`, `left_finger`, `right_finger`）
  - 控制动作：`action`（8 维 `float32`：`joint1..7_target`, `gripper_command`，阈值 `127.5` 映射为 `0` 闭合 / `255` 张开）
- **严格成功标准（220 步内）**：
  1. 边长 `5 cm` 红色方块的 **8 个角点 XY 投影全部落入半径 `7 cm` 的绿色目标圆内**（方块中心允许最大偏差仅 `3.46–4.04 cm`）；
  2. 夹爪处于张开状态（`ctrl[7] > 127.5`）；
  3. 方块稳定位于桌面高度（`0.020 <= z <= 0.040`）；
  4. 以上条件**连续保持 `>= 2.0 s`（40 个 20 Hz 控制步）**。

---

## 2. 消融实验与核心根因定位（30% → 90%）

| 阶段 | 数据规模与视角 | 归一化与 LoRA 配置 | 训练步数 | 固定位置严格成功率 | 随机位置严格成功率 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Baseline（单目） | 20 条单目 (`overview`) | `MEAN_STD` + LeRobot 默认 LoRA | 16,000 (`bs=1`) | `3 / 10` (30%) | — |
| `strict40` | 40 条严格单目 + 初始关节扰动 | `MEAN_STD` + 默认 LoRA 续训 | +16,000 (`bs=2`) | `3 / 10` (30%) | — |
| `recovery_v1` | 80 条（40 原轨迹 + 40 专家接管纠偏） | `MEAN_STD` + 默认 LoRA 续训 | +16,000 (`bs=2`) | `4 / 10` (40%) | — |
| `dualcam_fast` | 120 条双视角 (`overview` + `wrist`) | `MEAN_STD` + 默认 LoRA (`r=32`) | 12,000 (`bs=4`) | `4 / 10` (40%) | — |
| **`dualcam_v2`（本仓库）** | **120 条双视角 (`overview` + `wrist`)** | **`QUANTILES` + VLM 注意力 & Expert 全线性层 LoRA (`r=16, alpha=32`)** | **6,000 (`bs=4`)** | **`9 / 10` (90%)** | **`9 / 10` (90%)** |

### 关键定位到的两项源码级瓶颈

1. **`STATE` 误用 `MEAN_STD` 导致抓放极值姿态被截断**
   - LeRobot 的 `processor_pi05.py` 将归一化后的 `observation.state` 离散化为 256 个文本 token：
     ```python
     discretized_states = np.digitize(state_np, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
     ```
   - 当使用 `MEAN_STD` 时，机械臂下探抓取或伸向目标区放置的极限关节角会超出 `[-1, 1]`（达到 `±1.5 ~ ±2.5`），被 `np.digitize` 统一压扁为 `0` 或 `255`，在最后几厘米精细对准时丧失本体位置分辨能力。
   - 切换为 π₀.₅ 原生默认的 `QUANTILES`（`q01 / q99` 线性映射至 `[-1, 1]`）后，全行程恢复完整 256 级分辨率。

2. **LeRobot 0.7.0 对 π₀.₅ 的默认 LoRA 未微调 VLM 骨干网络**
   - 不显式传 `--peft.target_modules` 时，LeRobot 0.7.0 默认正则为：
     ```text
     (.*\.gemma_expert\..*\.self_attn\.(q|v)_proj|model\.(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out))
     ```
   - 这意味着整个 2B 的 `paligemma` 语言模型、`multi_modal_projector`，以及 `gemma_expert` 的 `k/o_proj` 和 MLP（`gate/up/down_proj`）均被冻结，无法有效适配新接入的末端腕部视角。
   - 保持 `vision_tower` 冻结以控制显存，将 LoRA 扩展至 `language_model` 全 18 层注意力（`q/k/v/o_proj`）、`multi_modal_projector.linear` 及 `gemma_expert` 全 7 层线性模块 + 动作/时间投影层后：
     - 3,200 步训练 `loss` 即降至 `0.013`（修改前 16,000 步仍停留在 `0.083`）；
     - 仅训练 6,000 步（单卡 A10 峰值显存 `9.89 GB`），固定与随机位置闭环成功率均达到 **90%**。

详细评测 JSON 见 [results/eval_fixed_v2_report.json](results/eval_fixed_v2_report.json) 与 [results/eval_randomized_v2_report.json](results/eval_randomized_v2_report.json)。

---

## 3. 仓库结构

```text
pi05-panda-closed-loop/
├── model/
│   ├── scene.xml                      # 桌面场景 + overview 相机 + 红方块 + 绿目标圆
│   ├── panda.xml                      # Franka Panda 模型（hand 上挂载 wrist 腕部相机）
│   └── assets/                        # Panda STL/OBJ 网格资源
├── scripts/
│   ├── pick_place_dualcam.py          # 20 Hz 双视角严格 IK 专家（先记录 obs_t/action_t 再步进）
│   ├── collect_dualcam.py             # 同进程批量采集 120 条严格示范（复用渲染器）
│   ├── convert_dualcam_lerobot.py     # 转换为 LeRobotDataset v3（含 q01/q99 分位数统计）
│   ├── train_pi05_dualcam_v2.sh       # 单卡 A10 LoRA V2 训练脚本（QUANTILES + 扩展 LoRA）
│   ├── resume_pi05_dualcam_v2.sh      # 断点续训脚本（--resume=true）
│   ├── run_dualcam_pipeline.sh        # 一键串联 [1/3 采集 → 2/3 转换 → 3/3 训练]
│   ├── eval_dualcam.py                # 严格闭环评测（支持固定位置 & --randomize 随机泛化）
│   ├── diagnose_run.py                # 配置/LoRA 层/腕部可见性/失败轨迹快速诊断工具
│   └── render_dualcam_video.py        # 渲染「全局 + 腕部」双视角并排 MP4 演示视频
├── results/
│   ├── eval_fixed_v2_report.json      # 固定位置 10 轮评测原始结果（9/10）
│   └── eval_randomized_v2_report.json # 随机位置 10 轮泛化评测原始结果（9/10）
├── assets/
│   └── day2_pick_place_preview.jpg
├── requirements.txt
└── LICENSE
```

---

## 4. 环境搭建（Ubuntu 22.04 + NVIDIA A10 / ModelScope DSW）

### 4.1 Python 虚拟环境与依赖
```bash
python3 -m venv /mnt/workspace/pi05_a10_env
source /mnt/workspace/pi05_a10_env/bin/activate

pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
pip install torchcodec==0.17.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 4.2 无头 OSMesa 渲染库（重要）
云端无头容器通常缺少 `libosmesa6`，需安装与系统 `libglapi-mesa` 同版本的 `libosmesa6`：
```bash
MESA_VER=$(dpkg-query -W -f='${Version}' libglapi-mesa)
curl -fL --retry 3 -o /tmp/libosmesa6.deb \
  "https://mirrors.tuna.tsinghua.edu.cn/ubuntu/pool/main/m/mesa/libosmesa6_${MESA_VER}_amd64.deb"
dpkg -i /tmp/libosmesa6.deb
```
> **动态库加载顺序提示**：同时导入 PyTorch 与 MuJoCo OSMesa 时，必须先 `import torch, torchvision, triton` 再 `import mujoco`（本项目 `eval_dualcam.py` 已内置该顺序）。

### 4.3 离线下载 π₀.₅ 基座权重与 PaliGemma Tokenizer
```bash
modelscope download --model lerobot/pi05_base --local_dir /mnt/workspace/models/pi05_base
python - <<'PY'
from modelscope import snapshot_download
snapshot_download(
    "google/paligemma-3b-pt-224",
    local_dir="/mnt/workspace/models/paligemma-3b-pt-224",
    allow_file_pattern=["*.json", "*.model"],
)
PY
sed -i 's#google/paligemma-3b-pt-224#/mnt/workspace/models/paligemma-3b-pt-224#g' \
  /mnt/workspace/models/pi05_base/policy_preprocessor.json
```

---

## 5. 一键复现流程

### 5.1 试采 1 条示范并检查双视角相机
```bash
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
python scripts/pick_place_dualcam.py --save-preview --out dualcam_probe
```
确认输出 `"success": true`、`"frames": 153`，可查看 `dualcam_probe/camera_preview_grid.jpg` 确认全局与腕部视角对齐正常。

### 5.2 采集 120 条严格示范 + 转换数据集 + 启动 V2 训练
```bash
bash scripts/run_dualcam_pipeline.sh
```
支持通过环境变量覆盖参数（如 `EPISODES=120 STEPS=6000 BATCH_SIZE=4`）；若云端实例中途重启，可直接执行断点续训：
```bash
bash scripts/resume_pi05_dualcam_v2.sh
```

### 5.3 严格闭环评测（固定位置 & 随机泛化）
```bash
# 固定位置 10 轮对照评测
python scripts/eval_dualcam.py \
  --dataset /mnt/workspace/pi05_dualcam_lerobot_dataset \
  --checkpoint /mnt/workspace/pi05_panda_lora_dualcam_v2/checkpoints/last/pretrained_model \
  --episodes 10 --seed-start 100 --max-steps 220 --action-steps 10 \
  --out /mnt/workspace/pi05_dualcam_v2_eval

# 随机方块 + 随机目标位置 10 轮泛化评测
python scripts/eval_dualcam.py \
  --dataset /mnt/workspace/pi05_dualcam_lerobot_dataset \
  --checkpoint /mnt/workspace/pi05_panda_lora_dualcam_v2/checkpoints/last/pretrained_model \
  --episodes 10 --seed-start 200 --max-steps 220 --action-steps 10 --randomize \
  --out /mnt/workspace/pi05_dualcam_v2_eval_rand
```

### 5.4 渲染「全局 + 腕部」双视角并排演示视频
```bash
python scripts/render_dualcam_video.py \
  --eval-dir /mnt/workspace/pi05_dualcam_v2_eval_rand \
  --episode 0 \
  --out assets/dualcam_rand_demo.mp4
```

---

## 6. 致谢

- [Hugging Face LeRobot](https://github.com/huggingface/lerobot)
- [Physical Intelligence OpenPI (π₀.₅)](https://github.com/Physical-Intelligence/openpi)
- [MuJoCo Menagerie — Franka Emika Panda](https://github.com/google-deepmind/mujoco_menagerie)
