# [V8-C] Reward Scaling
# Mecha Soft Landing — V7-DQN: Adam optimizer
# [V7-DQN] 继承 V6-A，独立训练；唯一学习配置变化是 SGD -> Adam。
# 版本标签：首次引入 [Vn]；后续修改 [Vn -> Vm]。
# 标签依据此前聊天中提供的各版代码，而非本地 Git 历史。

import torch                         # [V1] 张量、自动求导和神经网络训练
from torch import nn                 # [V1] 神经网络层和损失函数
import random                        # [V1] epsilon-greedy 随机探索
import copy                          # [V4] 独立复制目标网络
import logging                       # [V4] 同时写终端和 TXT 日志
from collections import deque        # [V3] 有容量的经验池；[V4] 近期统计
from datetime import datetime        # [V4] 生成独立实验时间戳
from pathlib import Path             # [V4] 创建输出目录
from environment import START, MAX_STEPS   # [V1] 环境起点和每轮最大步数
from environment import step, landing_result, ACTION_NAMES  # [V1] 物理转移、结果、动作名


# 1. 实验配置
# [V1] 固定随机种子，方便实验复现；单个种子不能证明普遍有效。
torch.manual_seed(42)
random.seed(42)
# [V3] 独立采样随机源，避免经验抽样直接改变动作探索的随机数序列。
replay_rng = random.Random(42)

EPISODES = 2000                      # [V1 -> V4] 500改为2000，增加学习机会
BATCH_SIZE = 32                      # [V3] 每次更新采样32条历史经验
GAMMA = 0.99                         # [V1 -> V4] 折扣因子不变，移至全局配置

EPSILON_DECAY = 0.998                # [V1 -> V5] 0.99改为0.998，延长探索阶段
EPSILON_MIN = 0.05                   # [V1 -> V5] 最低探索率不变，提取为常量

TARGET_UPDATE_FREQ = 100             # [V4] 每100次优化器更新同步目标网络
train_updates = 0                    # [V4] 记录真实参数更新次数（不是Episode）


# 2. [V1] Online Network：以神经网络近似 Q(s,a)，代替 Q-table。
network = nn.Sequential(
    nn.Linear(4, 24),                # [V1] 输入 x, height, vx, fall_speed，映射为24维
    nn.ReLU(),                       # [V1] 非线性激活，提升函数表达能力
    nn.Linear(24, 4)                 # [V1] 输出四个动作的 Q-value，不是概率
)
# [V4] Target Network：减少同一网络同时变化导致的移动学习目标问题。
target_network = copy.deepcopy(network)  # [V4] 独立副本，初始参数相同
target_network.requires_grad_(False)  # [V4] 目标网络不通过反向传播直接训练

loss_fn = nn.MSELoss()               # [V1] 最小化预测与 TD Target 的平方差
optimizer = torch.optim.Adam(        # [V1 -> V7-DQN] SGD改为Adam，自适应调整参数更新
    network.parameters(),            # [V1] 只传入主网络参数
    lr=0.001                         # [V1 -> V7-DQN] 名义学习率保持不变
)


# 3. [V3] Replay Buffer：重复利用历史转移，降低相邻训练样本的相关性。
# 满5000条时，新经验会自动挤掉最早的经验；不会优先保存成功经验。
replay_buffer = deque(maxlen=5000)


# 4. [V4] 自动保存实验日志：避免手工复制，保留可追溯的实验记录。
def setup_logging():
    Path("output").mkdir(exist_ok=True)  # [V4] 确保输出目录存在
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")  # [V4] 独立时间戳
    log_path = f"output/experiment08c_{run_id}.txt"  # [V4 -> V5 -> V6-A -> V7-DQN] 独立日志
    logging.basicConfig(             # [V4] 配置日志输出格式和两个输出目的地
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),  # [V4] 保存TXT
            logging.StreamHandler()  # [V4] 同时在终端显示
        ]
    )
    return run_id, log_path          # [V4] 返回模型和日志共用的实验编号


def log(*args):                      # [V4] 支持类似 print 的多个参数
    logging.info(" ".join(map(str, args)))  # [V4] 转字符串并连接，再写入日志


# 5. [V1] Epsilon-greedy：在探索与利用之间选择动作。
def choose_action(state, epsilon):
    # [V1 -> V4] 加入 epsilon > 0：纯贪婪Demo不消耗动作探索随机数。
    if epsilon > 0 and random.random() < epsilon:
        return random.randint(0, 3)  # [V1] 探索时均匀随机选择四个动作
    state = torch.tensor(state, dtype=torch.float32) / 10.0  # [V1] 输入张量与固定缩放
    with torch.no_grad():            # [V1] 选动作不需要计算梯度
        q_values = network(state)    # [V1] 主网络预测四个动作的价值
    return torch.argmax(q_values).item()  # [V1] 利用：最大Q对应的动作编号


# 6. [V1 -> V6-A] 奖励函数：重新定义学习反馈。
# [V6-A] 提高成功收益，统一失败惩罚，减少低代价失败策略。
SUCCESS_REWARD = 1.0  # [V6-A -> V8-C] 奖励除以100
FAILURE_REWARD = -0.5  # [V6-A -> V8-C] 奖励除以100
# [V6-A / V6-B] A=0（无过程奖励）；B=2（鼓励接近平台）。
PROGRESS_WEIGHT = 0


def get_reward(state, next_state, timed_out=False):  # [V1 -> V6-A] 同时接收前后状态
    result = landing_result(next_state)  # [V1] 物理判定规则不变
    if result == "软着陆":               # [V1 -> V6-A] 成功奖励20改为100
        return SUCCESS_REWARD, True
    elif result == "触地过快":           # [V1 -> V6-A] 保留-50
        return FAILURE_REWARD, True
    elif result == "落在平台外":         # [V1 -> V6-A] -20改为-50
        return FAILURE_REWARD, True
    elif timed_out:                     # [V1 -> V6-A] -20改为-50
        return FAILURE_REWARD, True

    # [V6-B] 只对非终止转移加入位置进步奖励；A的权重为0。
    progress = abs(state[0]) - abs(next_state[0])
    return -0.01 + PROGRESS_WEIGHT * progress, False  # [V1 -> V8-C] 每步成本也除以100


# 7. [V1 -> V3] 单条 TD 更新改为从经验池采样的批量训练。
def train_step():
    global train_updates            # [V4] 在函数内修改全局更新次数
    if len(replay_buffer) < BATCH_SIZE:  # [V3] 样本不足时先收集经验
        return None, None
    batch = replay_rng.sample(replay_buffer, BATCH_SIZE)  # [V3] 均匀、无放回采样32条
    states, actions, rewards, next_states, dones = zip(*batch)  # [V3] 按字段拆分经验

    # [V1 -> V3] 单状态转张量改为批量转张量，仍除以10。
    states = torch.tensor(states, dtype=torch.float32) / 10.0       # (32, 4)
    next_states = torch.tensor(next_states, dtype=torch.float32) / 10.0  # (32, 4)
    actions = torch.tensor(actions, dtype=torch.long)             # [V3] (32,) 整数索引
    rewards = torch.tensor(rewards, dtype=torch.float32)          # [V3] (32,) 即时奖励
    dones = torch.tensor(dones, dtype=torch.bool)                 # [V3] (32,) 结束标记

    # [V1 -> V3] Online Network 批量预测 Q(s,a)。
    q_values = network(states)      # [V3] (32,4)：每行一个状态，每列一个动作
    predictions = q_values.gather(  # [V3] 只取每条经验实际执行动作对应的价值
        1, actions.unsqueeze(1)     # [V3] (32,) -> (32,1)，沿动作维度取值
    ).squeeze(1)                    # [V3] (32,1) -> (32,)

    # [V1 -> V3 -> V4] TD Target 公式不变；V3改为批量；V4改用独立目标网络。
    with torch.no_grad():           # [V1] 不通过目标值反向传播
        next_q = target_network(next_states)  # [V4] 使用固定一段时间的目标网络
        max_next_q = next_q.max(dim=1).values  # [V3] 每条经验分别取最大下一状态Q
        targets = torch.where(      # [V3] 批量实现V1的终止状态判断
            dones,                  # [V3] 终止标记
            rewards,                # [V1 -> V3] 终止：y = r
            rewards + GAMMA * max_next_q  # [V1 -> V3 -> V4] 非终止：y = r + gamma*max Q'
        )

    loss = loss_fn(predictions, targets)  # [V1 -> V3] 单条平方误差改为批量MSE
    # [V2] 第一次训练出现Inf和NaN；主动检查，防止继续执行无效训练。
    if not torch.isfinite(loss).item():
        raise RuntimeError("Loss is NaN or Inf")
    optimizer.zero_grad()           # [V1] 清除旧梯度
    loss.backward()                 # [V1] 计算当前损失对主网络参数的梯度

    # [V2] Gradient Clipping：限制整体梯度范数，缓解过大的参数更新。
    # PyTorch返回的是裁剪前的范数；此函数原地修改梯度，不直接改Weight/Bias。
    grad_norm = nn.utils.clip_grad_norm_(  # [V2 -> V3] 缩短模块访问路径，功能不变
        network.parameters(),
        max_norm=10.0,               # [V2] L2梯度范数上限10
        error_if_nonfinite=True      # [V2] 梯度非有限则主动报错
    )
    optimizer.step()                # [V1] 使用裁剪后的梯度更新主网络
    train_updates += 1              # [V4] 只有实际优化器更新才累计
    if train_updates % TARGET_UPDATE_FREQ == 0:  # [V4] 每100次更新同步
        target_network.load_state_dict(network.state_dict())  # [V4] 拷贝主网络参数
    return loss.item(), grad_norm.item()  # [V1 -> V2] 返回Loss和裁剪前梯度的Python数字


# 8. [V1 -> V4] 自动驾驶：纯贪婪策略，V4增加奖励统计和日志。
def demo():
    state = START                   # [V1] 从固定起点开始
    total_reward = 0                # [V4] 记录Demo累计奖励（不折扣）
    log("\n自动驾驶开始")            # [V1 -> V4] print改为log
    log("初始状态:", state)           # [V1 -> V4] 输出初始状态
    for index in range(MAX_STEPS):  # [V1] 最多30步
        action = choose_action(state, epsilon=0)  # [V1 -> V4] 纯利用，不消耗探索随机数
        next_state = step(state, action)  # [V1 -> V6-A] 先保留当前状态
        reward, done = get_reward(state, next_state, timed_out=(index == MAX_STEPS - 1))  # [V4 -> V6-A] 前后状态参与奖励
        state = next_state  # [V1 -> V6-A] 算完奖励再更新状态
        total_reward += reward      # [V4] 累计即时奖励
        log("Step:", index + 1, "Action:", ACTION_NAMES[action], "State:", state)  # [V1 -> V4] 日志轨迹
        if done:                    # [V1 -> V4] 用统一done信号判断结束
            result = landing_result(state)  # [V1] 获取着陆结果
            if result == "飞行中":  # [V4] 超时仍在飞行，单独标注
                result = "超时"
            log("最终结果:", result)  # [V1 -> V4] 写入日志
            log("Demo Reward:", total_reward)  # [V4] 写入Demo累计奖励
            return result            # [V4] 返回结果


# 9. [V4] Checkpoint：保留中途模型，发现策略是否曾成功或后来退化。
def checkpoint(run_id, episode):
    model_path = f"output/dqn_v8c_{run_id}_ep{episode}.pt"  # [V4 -> V5 -> V6-A -> V7-DQN] 独立权重
    torch.save(network.state_dict(), model_path)  # [V1 -> V4] 单次保存改为阶段保存
    log("\n" + "=" * 50)            # [V4] 分隔检查点日志
    log("Checkpoint Episode:", episode)  # [V4] 记录检查点轮次
    log("Model Saved:", model_path)  # [V4] 记录权重文件路径
    demo()                          # [V1 -> V4] 最终Demo扩展为每500轮测试
    log("=" * 50 + "\n")            # [V4] 分隔检查点日志


# 10. [V1] 完整训练循环，后续版本逐步加入统计与新学习机制。
def train(run_id):                  # [V1 -> V4] 传入独立实验编号
    epsilon = 1.0                   # [V1] 初始探索率100%
    success_count = 0               # [V1] 累计成功轮数
    recent_rewards = deque(maxlen=100)  # [V4] 记录最近100轮回报
    recent_successes = deque(maxlen=100)  # [V4] 记录最近100轮成功标记
    for episode in range(EPISODES):  # [V1 -> V4] 训练轮数500改为2000
        state = START               # [V1] 每轮重置物理状态，不重置网络
        total_reward = 0            # [V1] 本轮未折扣累计奖励
        max_grad_norm = 0.0         # [V2] 本轮最大裁剪前梯度范数
        clip_count = 0              # [V2] 本轮超过阈值的次数
        loss = None                 # [V3] 经验池预热期间没有Loss
        for index in range(MAX_STEPS):  # [V1] 每轮最多执行MAX_STEPS步
            action = choose_action(state, epsilon)  # [V1] 探索或利用
            next_state = step(state, action)         # [V1] 环境转移
            is_timeout = (index == MAX_STEPS - 1)    # [V1] 检查步数上限
            reward, done = get_reward(state, next_state, is_timeout)  # [V1 -> V6-A] 即时奖励与终止
            replay_buffer.append(   # [V3] 保存历史转移，之后随机复习
                (state, action, reward, next_state, done)
            )
            loss, grad_norm = train_step()  # [V1 -> V2 -> V3] 单步更新改为批量回放
            if grad_norm is not None:       # [V3] 预热时跳过梯度统计
                max_grad_norm = max(max_grad_norm, grad_norm)  # [V2] 本轮最大原始梯度
                if grad_norm > 10.0:  # [V2] 判断是否超过裁剪阈值
                    clip_count += 1  # [V2] 记录裁剪次数
            state = next_state      # [V1] 进入下一状态
            total_reward += reward  # [V1] 累加奖励
            if done:                # [V1] 终止时结束当前Episode
                break
        result = landing_result(state)  # [V1] 取得本轮着陆结果
        success = result == "软着陆"   # [V1 -> V4] 独立布尔值供近期统计
        if success:                 # [V1] 成功次数统计
            success_count += 1
        if result == "飞行中":       # [V1] 飞行未完成视为超时
            result = "超时"
        recent_rewards.append(total_reward)    # [V4] 保存本轮奖励
        recent_successes.append(int(success))  # [V4] True/False转为1/0
        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)  # [V1 -> V5] 延长探索

        # [V1 -> V4] 保留每轮指标，统一写进带时间戳的TXT；打印的是下一轮epsilon。
        log(
            "Episode:", episode + 1,       # [V1] 当前轮次
            "Reward:", total_reward,       # [V1] 未折扣累计奖励
            "Result:", result,             # [V1] 着陆结果
            "Loss:", round(loss, 4) if loss is not None else "Warmup",  # [V1 -> V3] 末步Loss/预热
            "Max Gradient:", round(max_grad_norm, 4),  # [V2] 最大裁剪前梯度范数
            "Clip Count:", clip_count,      # [V2] 本轮裁剪次数
            "Buffer Size:", len(replay_buffer),  # [V3] 经验池当前容量
            "Updates:", train_updates,     # [V4] 累计实际参数更新次数
            "Epsilon:", round(epsilon, 3)  # [V1] 衰减后的探索率
        )
        # [V4] 每100轮统计近期表现，避免早期结果掩盖后期策略。
        if (episode + 1) % 100 == 0:
            avg_reward = (sum(recent_rewards) / len(recent_rewards))
            recent_rate = (sum(recent_successes) / len(recent_successes))
            log("\n--- Recent 100 Episodes ---")
            log("Average Reward:", round(avg_reward, 4))
            log("Success Rate:", round(recent_rate * 100, 2), "%")
            log("Total Successes:", success_count)
            log("Overall Success Rate:", round(success_count / (episode + 1) * 100, 2), "%")
            log("---------------------------\n")
        if (episode + 1) % 500 == 0:  # [V4] 每500轮保存权重并执行纯贪婪测试
            checkpoint(run_id, episode + 1)
    # [V1 -> V4] 训练结束总结，增加完整训练统计。
    log("\nTraining Finished")       # [V4]
    log("Total Episodes:", EPISODES)  # [V4]
    log("Total Successes:", success_count)  # [V4]
    log("Training Success Rate:", success_count / EPISODES)  # [V1 -> V4]
    log("Total Network Updates:", train_updates)  # [V4]


# 11. [V1 -> V4] 程序入口：先建立日志，再开始训练。
if __name__ == "__main__":
    run_id, log_path = setup_logging()  # [V4] 初始化独立日志
    log("Experiment 08C - Reward Scaling")  # [V7-DQN] 实验标题
    log("Optimizer:", "Adam")  # [V7-DQN] 记录本次唯一训练配置变化
    # [V6-A] 记录奖励参数，便于复现
    log("Success Reward:", SUCCESS_REWARD)
    log("Failure Reward:", FAILURE_REWARD)
    log("Progress Weight:", PROGRESS_WEIGHT)
    # [V4] 记录训练配置，支持实验复现。
    log("Episodes:", EPISODES)
    log("Batch Size:", BATCH_SIZE)
    log("Target Update Frequency:", TARGET_UPDATE_FREQ)
    log("Learning Rate:", 0.001)
    log("Input Divisor:", 10)  # [V8]
    log("Step Reward:", -0.01)  # [V8]
    log("Gamma:", GAMMA)
    log("Gradient Clipping:", 10.0)
    log("Initial Epsilon:", 1.0)      # [V5] 增加探索配置日志
    log("Epsilon Decay:", EPSILON_DECAY)  # [V5] 记录本次核心变量
    log("Minimum Epsilon:", EPSILON_MIN)  # [V5] 记录探索率下限
    log("Random Seed:", 42)           # [V4] 记录随机种子
    log("Log File:", log_path)       # [V4] 记录日志路径
    log("=" * 50)                    # [V4] 分隔配置与训练记录
    try:                            # [V4] 普通异常写入日志，避免丢失错误信息
        train(run_id)               # [V1 -> V4] 开始训练并传入实验编号
    except Exception:               # [V4] 记录异常堆栈后重新抛出
        logging.exception("Training failed")
        raise
    log("\nLog Saved:", log_path)     # [V4] 正常结束时显示日志文件位置
