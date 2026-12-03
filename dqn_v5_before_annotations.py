
import torch
from torch import nn
import random
import copy
import logging

from collections import deque
from datetime import datetime
from pathlib import Path
from environment import START, MAX_STEPS
from environment import step, landing_result, ACTION_NAMES


# 1. 实验配置
torch.manual_seed(42)
random.seed(42)
replay_rng = random.Random(42)

EPISODES = 2000
BATCH_SIZE = 32
GAMMA = 0.99

# NEW V5: 减慢探索率衰减
EPSILON_DECAY = 0.998
EPSILON_MIN = 0.05

TARGET_UPDATE_FREQ = 100
train_updates = 0


# 2. Online Network
network = nn.Sequential(
    nn.Linear(4, 24),
    nn.ReLU(),
    nn.Linear(24, 4)
)

# Target Network
target_network = copy.deepcopy(network)
target_network.requires_grad_(False)

loss_fn = nn.MSELoss()

optimizer = torch.optim.SGD(
    network.parameters(),
    lr=0.001
)


# 3. 经验池
replay_buffer = deque(maxlen=5000)


# 4. 自动保存 TXT 实验日志
def setup_logging():

    Path("output").mkdir(exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    # NEW V5: 独立的日志名称
    log_path = f"output/experiment05_{run_id}.txt"

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler()
        ]
    )

    return run_id, log_path


def log(*args):
    logging.info(" ".join(map(str, args)))


# 5. epsilon-greedy 动作选择
def choose_action(state, epsilon):

    if epsilon > 0 and random.random() < epsilon:
        return random.randint(0, 3)

    state = torch.tensor(
        state, dtype=torch.float32
    ) / 10.0

    with torch.no_grad():
        q_values = network(state)

    return torch.argmax(q_values).item()


# 6. 奖励函数（保持不变）
def get_reward(next_state, timed_out=False):

    result = landing_result(next_state)

    if result == "软着陆":
        return 20, True

    elif result == "触地过快":
        return -50, True

    elif result == "落在平台外":
        return -20, True

    elif timed_out:
        return -20, True

    else:
        return -1, False


# 7. 批量经验训练
def train_step():

    global train_updates

    if len(replay_buffer) < BATCH_SIZE:
        return None, None

    batch = replay_rng.sample(
        replay_buffer, BATCH_SIZE
    )

    states, actions, rewards, next_states, dones = zip(*batch)

    states = torch.tensor(
        states, dtype=torch.float32
    ) / 10.0

    next_states = torch.tensor(
        next_states, dtype=torch.float32
    ) / 10.0

    actions = torch.tensor(
        actions, dtype=torch.long
    )

    rewards = torch.tensor(
        rewards, dtype=torch.float32
    )

    dones = torch.tensor(
        dones, dtype=torch.bool
    )

    # Online Network 计算 Prediction
    q_values = network(states)

    predictions = q_values.gather(
        1, actions.unsqueeze(1)
    ).squeeze(1)

    # Target Network 计算 TD Target
    with torch.no_grad():

        next_q = target_network(next_states)

        max_next_q = next_q.max(dim=1).values

        targets = torch.where(
            dones,
            rewards,
            rewards + GAMMA * max_next_q
        )

    loss = loss_fn(predictions, targets)

    # 数值稳定性检测
    if not torch.isfinite(loss).item():
        raise RuntimeError("Loss is NaN or Inf")

    optimizer.zero_grad()

    loss.backward()

    # Gradient Clipping
    grad_norm = nn.utils.clip_grad_norm_(
        network.parameters(),
        max_norm=10.0,
        error_if_nonfinite=True
    )

    optimizer.step()

    train_updates += 1

    # 每100次参数更新同步目标网络
    if train_updates % TARGET_UPDATE_FREQ == 0:

        target_network.load_state_dict(
            network.state_dict()
        )

    return loss.item(), grad_norm.item()


# 8. 自动驾驶测试
def demo():

    state = START
    total_reward = 0

    log("\n自动驾驶开始")
    log("初始状态:", state)

    for index in range(MAX_STEPS):

        action = choose_action(state, epsilon=0)

        state = step(state, action)

        reward, done = get_reward(
            state,
            timed_out=(index == MAX_STEPS - 1)
        )

        total_reward += reward

        log(
            "Step:", index + 1,
            "Action:", ACTION_NAMES[action],
            "State:", state
        )

        if done:

            result = landing_result(state)

            if result == "飞行中":
                result = "超时"

            log("最终结果:", result)
            log("Demo Reward:", total_reward)

            return result


# 9. 保存阶段性模型
def checkpoint(run_id, episode):

    # NEW V5: 独立的模型名称
    model_path = (
        f"output/dqn_v5_{run_id}_ep{episode}.pt"
    )

    torch.save(
        network.state_dict(),
        model_path
    )

    log("\n" + "=" * 50)
    log("Checkpoint Episode:", episode)
    log("Model Saved:", model_path)

    demo()

    log("=" * 50 + "\n")


# 10. 完整训练循环
def train(run_id):

    epsilon = 1.0
    success_count = 0

    recent_rewards = deque(maxlen=100)
    recent_successes = deque(maxlen=100)

    for episode in range(EPISODES):

        state = START
        total_reward = 0

        max_grad_norm = 0.0
        clip_count = 0
        loss = None

        for index in range(MAX_STEPS):

            action = choose_action(state, epsilon)

            next_state = step(state, action)

            is_timeout = (index == MAX_STEPS - 1)

            reward, done = get_reward(
                next_state, is_timeout
            )

            # 保存经验
            replay_buffer.append(
                (state, action, reward, next_state, done)
            )

            # 经验回放训练
            loss, grad_norm = train_step()

            if grad_norm is not None:

                max_grad_norm = max(
                    max_grad_norm, grad_norm
                )

                if grad_norm > 10.0:
                    clip_count += 1

            state = next_state
            total_reward += reward

            if done:
                break

        result = landing_result(state)

        success = result == "软着陆"

        if success:
            success_count += 1

        if result == "飞行中":
            result = "超时"

        recent_rewards.append(total_reward)
        recent_successes.append(int(success))

        # NEW V5: 本次实验最核心的修改
        epsilon = max(
            EPSILON_MIN,
            epsilon * EPSILON_DECAY
        )

        log(
            "Episode:", episode + 1,
            "Reward:", total_reward,
            "Result:", result,
            "Loss:", round(loss, 4) if loss is not None else "Warmup",
            "Max Gradient:", round(max_grad_norm, 4),
            "Clip Count:", clip_count,
            "Buffer Size:", len(replay_buffer),
            "Updates:", train_updates,
            "Epsilon:", round(epsilon, 3)
        )

        # 每100轮输出统计结果
        if (episode + 1) % 100 == 0:

            avg_reward = (
                sum(recent_rewards) / len(recent_rewards)
            )

            recent_rate = (
                sum(recent_successes) / len(recent_successes)
            )

            log("\n--- Recent 100 Episodes ---")
            log("Average Reward:", round(avg_reward, 4))
            log("Success Rate:", round(recent_rate * 100, 2), "%")
            log("Total Successes:", success_count)
            log("Overall Success Rate:",
                round(success_count / (episode + 1) * 100, 2), "%")
            log("---------------------------\n")

        # 每500轮保存模型并测试
        if (episode + 1) % 500 == 0:

            checkpoint(run_id, episode + 1)

    log("\nTraining Finished")
    log("Total Episodes:", EPISODES)
    log("Total Successes:", success_count)
    log("Training Success Rate:", success_count / EPISODES)
    log("Total Network Updates:", train_updates)


# 11. 程序入口
if __name__ == "__main__":

    run_id, log_path = setup_logging()

    log("Experiment 05 - Extended Exploration")
    log("Episodes:", EPISODES)
    log("Batch Size:", BATCH_SIZE)
    log("Target Update Frequency:", TARGET_UPDATE_FREQ)
    log("Learning Rate:", 0.001)
    log("Gamma:", GAMMA)
    log("Gradient Clipping:", 10.0)

    # NEW V5: 记录探索率配置
    log("Initial Epsilon:", 1.0)
    log("Epsilon Decay:", EPSILON_DECAY)
    log("Minimum Epsilon:", EPSILON_MIN)

    log("Random Seed:", 42)
    log("Log File:", log_path)
    log("=" * 50)

    try:
        train(run_id)

    except Exception:
        logging.exception("Training failed")
        raise

    log("\nLog Saved:", log_path)
