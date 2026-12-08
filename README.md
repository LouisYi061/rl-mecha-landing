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

## Robustness Experiment

本实验对归档策略做确定性推理，检查横向初速度和外部侧向扰动怎样改变软着陆表现。比较 V7 固定起点 Q 表（seed 42，2,000 回合）、V10-A 固定起点和 V11 多起点 DQN（各 800 回合，五个种子 42、1、7、21、100）。两个 DQN 使用 4–24–4 网络，共 220 个参数。主结果采用每个训练实例的最终权重，另评估全部较早的 Mac 检查点，单列结果以免一个种子被重复加权。V10-A 独立 seed 42 的四份额外存档与对应的配对实验权重逐参数相同。

### 复现与演示

在仓库根目录运行。实验入口自动加载权重、执行 BFS、记录所有最终模型的逐步轨迹，并读取结果文件生成五张英文图。

```sh
uv sync --locked
uv run --locked test_wind.py
uv run --locked verify_robustness.py experiments/robustness/20261208T071618_812085Z
uv run --locked demo_v11.py --wind-controls --start -3 4 --seed 42
```

每次运行保存到独立的 `output/robustness/<UTC时间戳>/`。把验证命令的最后一个参数换成该目录即可核验新结果。单独重绘用 `uv run --locked robustness_plots.py <结果目录>`。Demo 在本机图形窗口中选择模型、风况和初始 vx，按 Start 从当前设置开始，Reset 回到起点；Q 表始终用 seed 42。原有双模型逐步演示仍可用 `uv run --locked demo_v11.py --step`。

### 实验口径

- A：无风，初始 vx 分别为 −2、−1、0、1、2。B：初始 vx=0，测试五种风况。两者均保持初始下降速度 2；共同基线分别保留在两份结果中。
- 20 个 V11 留出位置与原始起点分开统计。各策略使用相同的 30 步上限、有界 V11 判定及原始回报（成功 +100，失败 −50，继续飞行 −1）。触地时先检查是否落在平台外，再检查速度。
- 第 t 步先由模型依据当前四维状态贪心选动作，再施加风力：下一横向速度 = 当前横向速度 + 动作横向加速度 + w(t)。间歇风在 **3、6、9……步**施加 ±1，持续风从第 1 步开始每步施加 ±1。这是每步速度增量。模型只观察四维状态，风力、时间和 BFS 不参与选动作。
- BFS 穷举四种动作，用（物理状态，步数模风力周期）去重。首次到达同一状态及相位时剩余预算最多。只扩展继续飞行的状态。可行率的分母按可行起点 × 种子计算，分母为零时留空。图 1–4 使用全部留出起点。五种子的标准差采用样本标准差。
- 主比较共 2,310 次飞行（11 个最终策略 × 21 个位置 × 10 个实验条件）；中间检查点另有 6,930 次。种子标识训练好的权重。评估期间没有随机探索、权重更新或专家动作。

### 实测结果

| 风况 | 可行位置 / 20 | Q-learning | V10-A | V11 | V10-A 可行起点 | V11 可行起点 |
|---|---:|---:|---:|---:|---:|---:|
| 无风 | 20 | 0/20 | 30/100 | 85/100 | 30/100 | 85/100 |
| 间歇左 | 20 | 0/20 | 40/100 | 58/100 | 40/100 | 58/100 |
| 间歇右 | 20 | 0/20 | 28/100 | 68/100 | 28/100 | 68/100 |
| 持续左 | 11 | 0/20 | 11/100 | 0/100 | 11/55 | 0/55 |
| 持续右 | 10 | 0/20 | 3/100 | 1/100 | 3/50 | 1/50 |

在初速 −2、−1、0、+1、+2 下，全部 20 个留出位置均可行。V10-A 依次成功 20%、34%、30%、17%、8%；V11 为 66%、87%、85%、67%、44%；Q 表各为 0/20。原始起点且无风时，Q 表、V10-A、V11 分别成功 1/1、5/5、4/5。

在风力实验的留出位置上，Q 表 165 次查询全是未知状态（实验 A 也是 165/165），四个默认动作价值平局，实际全部选择动作 0（关闭推进器）。Q 表从原始起点无风时可以按已学状态安全着陆。网络可以对未见输入计算动作价值，但外推也会失败。持续左风时 V11 有 60/100 次飞出边界；即使只看可行位置，也有 0/55 次成功。V10-A 在此条件下成功 11/55 次。两种间歇风合并为 126/200，左右方向和种子差异见明细。

这些结果适用于既有模型、给定时间相位和有限测试网格。Q 表与 DQN 的训练预算、种子数、历史边界设置不同。各位置在多个种子间重复出现；本实验不能给出普遍的算法排名。

[归档结果](experiments/robustness/20261208T071618_812085Z/) 包含逐飞行 CSV、逐步日志、检查点哈希、BFS 可行标记、胜率/回报/步数/五种结局与查表统计（metrics.csv）、逐种子均值和标准差，以及五幅图。原始起点用 group=original，主比较用 group=held-out。[英文报告和答辩 PPT](deliverables/)

### 现场 Q&A 源码定位

| 问题 | 入口 |
|---|---|
| 从哪里加载归档权重？未知状态怎样打破平局？ | [checkpoint](robustness.py#L24)、[load_agent](robustness.py#L35)、[V7 原始查询](qlearning_v7.py#L21) |
| 风在哪一步施加？为什么 BFS 要保存相位？ | [advance](robustness.py#L58)、[feasible](robustness.py#L82) |
| 模型看到了什么？如何记录一次飞行？ | [flight](robustness.py#L68)、[evaluate](test_wind.py#L33) |
| 分母和失败原因如何统计？ | [summarize](test_wind.py#L55) |
| 如何选示例并绘制图表？ | [trajectory_cases](robustness_plots.py#L22)、[plot_results](robustness_plots.py#L43) |
| Demo 如何从头运行和刷新？ | [start](wind_demo.py#L49)、[next_tick](wind_demo.py#L57) |
| 如何从逐步日志核验分数？ | [verify](verify_robustness.py#L19) |
