# mecha-landing · 机甲软着陆

我们用四个离散动作训练机甲在平台上软着陆。第一次在线 Q 学习实验在 500 轮中软着陆 3 次，最终贪心策略落在平台外。[实验 01 记录、原始输出与对照计划](experiments/01-online-q-seed42/README.md)。

## 手动驾驶

在本目录打开终端，运行以下命令查看一条预设轨迹。

```sh
uv sync --locked
uv run main.py
```

要自己操控，运行 `uv run main.py --play`。输入 0 至 3 选择动作，输入 q 退出。初始状态为 (-2, 4, 0, 2)。依次输入 3、1、2 会在平台中心软着陆。再次运行，试试 3、1、0。

在 `environment.py` 的 `step` 中，速度先变，位置再变。向右的横向速度为正，向下的下降速度为正。下降速度可以为负，代表上升。每步为一个单位时间，触地时按该步结束的横向位置和速度判定。平台覆盖 x=-1 至 x=1，触地时横向速率与下降速度均至多为 1 才算成功。

## 复现第一次训练

在这个仓库的全新副本中运行以下命令。第一条命令创建本次输出目录。如果已有同名目录，先为下一次运行创建新的仓库副本。基线日志和原始权重单独保存在 `experiments/01-online-q-seed42/`。

```sh
mkdir output && uv run --locked dqn.py > output/experiment01.log
tail -n 8 output/experiment01.log
```

`environment.py` 定义物理规则和着陆判定，`dqn.py` 完成训练与自动驾驶评估。两个以 `_practice.py` 结尾的文件保留了学习过程，其中 `network_practice.py` 是未完成的草稿。

## 组员如何一起做实验

以 Git 标签 `baseline-exp01` 为起点。每人开一个实验分支，例如 `git switch -c exp02-lower-lr baseline-exp01`。运行前写下只改变哪一项、预计会看到什么。把配置、日志、最终贪心轨迹和结论放进新的实验目录，提交后发起 Pull Request，请另一位组员按同一口径复核。基线目录保留第一次运行的原始证据。
