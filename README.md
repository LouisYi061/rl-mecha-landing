# 机甲软着陆 · V1–V11 强化学习实验

四个动作能否让机甲从不同位置安全着陆？在 Mac 最终实验中，同一套 DQN 从固定起点训练时，在每个种子的 20 个留出起点上合计成功 **30/100** 次。从 15 个起点随机训练后，成功 **85/100** 次。五个种子使用相同的测试起点和每次 800 回合的训练预算。[逐种子原始汇总](experiments/mac/output/v11_summary_20261203_142940_304710.txt)

## 快速开始

安装 uv 后，在终端运行以下命令。Mac 实验使用 Python 3.14.5、PyTorch 2.15.0、NumPy 2.5.5。Python 版本记录在 `.python-version`，依赖声明和精确版本分别见 `pyproject.toml`、`uv.lock`。

```sh
git clone https://github.com/LouisYi061/rl-mecha-landing.git
cd rl-mecha-landing
uv sync --locked
uv run --locked main.py
```

预设轨迹从 `(-2, 4, 0, 2)` 出发，依次向右上、向上、向左上推，最后在平台中心软着陆。用 `uv run --locked main.py --play` 可自己输入动作 0–3，输入 q 退出。状态依次为横向位置、高度、横向速度、下降速度。每步先更新速度，再更新位置。触地时平台范围为 −1 至 1，横向速率与下降速度均至多为 1 才算成功。[物理规则](environment.py)

## 复现最终对照

```sh
uv run --locked dqn_v11.py
```

脚本依次运行 fixed 和 diverse 两组，每组种子为 42、1、7、21、100。每 200 回合保存一次模型。一次完整运行在 `output/` 下产生 10 份训练日志、40 份权重和一份带时间戳的 `v11_summary_*.txt`。已归档的 Mac 运行位于 [experiments/mac/output](experiments/mac/output)。

| Mac 最终评估 | Seed 42 | Seed 1 | Seed 7 | Seed 21 | Seed 100 | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| 固定起点 | 3/20 | 3/20 | 15/20 | 3/20 | 6/20 | 30/100 |
| 随机训练起点 | 19/20 | 19/20 | 20/20 | 9/20 | 18/20 | 85/100 |

网络结构为 4 → 24 → 4。固定组每回合从原始起点出发，多起点组从原始起点和高度 2、6 的 14 个起点中抽取。评估时关闭探索，冻结权重，改变初始横向位置与高度，初速度始终为 (0, 2)。留出起点与训练初始化集合分开，但训练轨迹可能经过这些状态。两组的训练步数和参数更新次数随轨迹长度变化。多起点组 seed 21 在原始起点也会落在平台外。[V11 源码](dqn_v11.py)

直接用归档权重复查 seed 7，无需重新训练。在仓库根目录运行以下命令，预期输出为 20/20。

```sh
uv run --locked python - <<'PY'
from pathlib import Path
import torch
import dqn_v11 as v11

checkpoint = Path("experiments/mac/output/dqn_v11_diverse_seed7_20261203_142940_304710_ep800.pt")
v11.network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
v11.network.eval()
starts = [s for s in v11.TEST_STARTS if v11.solvable(s)]
wins = sum(v11.evaluate(s) == "软着陆" for s in starts)
print(f"{wins}/{len(starts)}")
PY
```

## 历史实验

在仓库根目录使用 `uv run --locked 脚本名.py`。V1–V3 使用固定的输出文件名，重跑前请使用新的工作目录或备份该次运行的输出。以下命令可以在新克隆的仓库里复现 V1，并把终端输出保存为日志。

```sh
mkdir -p output
uv run --locked dqn.py > output/experiment01.log
```

| 版本 | 入口 | 实验内容 |
|---|---|---|
| V1 | `dqn.py` | 在线神经网络 Q 学习。原权重含 93 个 NaN，作为失败基线保留。 |
| V2、V3 | `dqn_v2.py`、`dqn_v3.py` | 梯度裁剪与非有限值检测，再加入经验回放。 |
| V4、V5 | `dqn_v4.py`、`dqn_v5.py` | 引入目标网络、延长训练，再调慢探索率衰减。保留 V5 注释前的源码。 |
| V6 | `dqn_v6a.py`、`dqn_v6b.py` | 终局奖励与横向进度奖励对照。 |
| V7 | `dqn_v7.py`、`qlearning_v7.py` | Adam DQN 与表格 Q-learning 基准，Q 表保存为 JSON。 |
| V8 | `dqn_v8a.py`、`dqn_v8b.py`、`dqn_v8c.py` | 分别检验梯度裁剪、输入尺度和奖励尺度。 |
| V9 | `dqn_v9.py` | 默认有界飞行区域，使用 `--unbounded` 运行原环境对照。 |
| V10 | `dqn_v10.py`、`test_v10.py` | 用 `--success-bonus 1` 或 `2` 比较成功奖励。测试脚本重新训练五个种子并评估留出起点。 |
| V11 | `dqn_v11.py` | 固定与随机训练起点的配对实验。 |

Mac 归档共 149 个文件，含 111 份 PyTorch 权重、4 份 Q 表、32 份实验日志和 2 份汇总。V1 的原始归档及当时规划的对照实验也保留在基线目录。两个 `*_practice.py` 是早期练习，其中 `network_practice.py` 是未完成的草稿。组员复现实验时可从当前 main 新建分支，记录改动、种子、日志和贪心测试结果，通过 Pull Request 互相复核。[V1 基线记录](experiments/01-online-q-seed42/README.md) · [V10 五种子汇总](experiments/mac/output/v10_seed_summary_20261203_140819_784529.txt)

另存的聊天预实验使用重建环境和 PyTorch 2.10.0 CPU。其固定组 seed 7 为 13/20，对应总成绩 28/100；Mac 上为 15/20，对应 30/100。此目录保留原报告、V11 权重、日志及中断记录。分析本机结果时使用上表和 Mac 原始日志。[预实验归档](experiments/pretests-torch2.10) · [预实验 V11 报告](experiments/pretests-torch2.10/v11/V11_TEST_RESULTS.txt)
