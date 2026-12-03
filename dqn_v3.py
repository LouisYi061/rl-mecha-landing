
import torch
from torch import nn
import random

# NEW 1: 导入双端队列
from collections import deque

from environment import START, MAX_STEPS
from environment import step, landing_result, ACTION_NAMES


# 1. 固定随机种子
torch.manual_seed(42)
random.seed(42)

# NEW 2: 独立的经验采样随机数生成器
replay_rng = random.Random(42)


# 2. 创建神经网络
network = nn.Sequential(
    nn.Linear(4, 24),
    nn.ReLU(),
    nn.Linear(24, 4)
)

loss_fn = nn.MSELoss()

optimizer = torch.optim.SGD(
    network.parameters(),
    lr=0.001
)


# NEW 3: 创建经验池
replay_buffer = deque(maxlen=5000)

BATCH_SIZE = 32


# 3. epsilon-greedy 动作选择
def choose_action(state, epsilon):

    if random.random() < epsilon:
        return random.randint(0, 3)

    state = torch.tensor(
        state, dtype=torch.float32
    ) / 10.0

    with torch.no_grad():
        q_values = network(state)

    return torch.argmax(q_values).item()


# 4. 奖励函数（保持不变）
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


# 5. NEW: 批量经验训练
def train_step():

    # 经验不足32条，暂时不训练
    if len(replay_buffer) < BATCH_SIZE:
        return None, None

    # 随机抽取32条经验
    batch = replay_rng.sample(
        replay_buffer, BATCH_SIZE
    )

    # 将32条经验按照类别拆开
    states, actions, rewards, next_states, dones = zip(*batch)

    # 转换为 Tensor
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

    gamma = 0.99

    # 计算32个状态的所有Q-value
    q_values = network(states)

    # 取出每条经验实际执行动作的Q-value
    predictions = q_values.gather(
        1, actions.unsqueeze(1)
    ).squeeze(1)

    # 计算32条经验的Bellman Target
    with torch.no_grad():

        next_q = network(next_states)

        max_next_q = next_q.max(dim=1).values

        targets = torch.where(
            dones,
            rewards,
            rewards + gamma * max_next_q
        )

    # 计算32条经验的平均MSE Loss
    loss = loss_fn(predictions, targets)

    # 保留第二次实验的数值检测
    if not torch.isfinite(loss).item():
        raise RuntimeError("Loss is NaN or Inf")

    optimizer.zero_grad()
    loss.backward()

    # 保留第二次实验的梯度裁剪
    grad_norm = nn.utils.clip_grad_norm_(
        network.parameters(),
        max_norm=10.0,
        error_if_nonfinite=True
    )

    optimizer.step()

    return loss.item(), grad_norm.item()


# 6. 完整训练循环
def train():

    epsilon = 1.0
    success_count = 0

    for episode in range(500):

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

            # NEW 4: 保存这次经验
            replay_buffer.append(
                (state, action, reward, next_state, done)
            )

            # NEW 5: 从经验池中采样并训练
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

        if result == "软着陆":
            success_count += 1

        if result == "飞行中":
            result = "超时"

        epsilon = max(0.05, epsilon * 0.99)

        print(
            "Episode:", episode + 1,
            "Reward:", total_reward,
            "Result:", result,
            "Loss:", round(loss, 4) if loss is not None else "Warmup",
            "Max Gradient:", round(max_grad_norm, 4),
            "Clip Count:", clip_count,
            "Buffer Size:", len(replay_buffer),
            "Epsilon:", round(epsilon, 3)
        )

    print("Training Success Rate:", success_count / 500)


# 7. 自动驾驶测试
def demo():

    state = START

    print("\n自动驾驶开始")
    print("初始状态:", state)

    for index in range(MAX_STEPS):

        action = choose_action(state, epsilon=0)

        state = step(state, action)

        print(
            "Step:", index + 1,
            "Action:", ACTION_NAMES[action],
            "State:", state
        )

        result = landing_result(state)

        if result != "飞行中":
            print("最终结果:", result)
            return

    print("最终结果: 超时")


# 8. 程序入口
if __name__ == "__main__":

    train()

    torch.save(
        network.state_dict(),
        "output/online_q_replay_seed42.pt"
    )

    demo()
