
import torch
from torch import nn
import random

from environment import START, MAX_STEPS
from environment import step, landing_result, ACTION_NAMES


# 1. 固定随机种子
torch.manual_seed(42)
random.seed(42)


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


# 4. 奖励函数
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


# 5. 单步训练
def train_step(state, action, reward, next_state, done):

    state = torch.tensor(
        state, dtype=torch.float32
    ) / 10.0

    next_state = torch.tensor(
        next_state, dtype=torch.float32
    ) / 10.0

    gamma = 0.99

    prediction = network(state)[action]

    with torch.no_grad():

        if done:
            target = torch.tensor(
                reward, dtype=torch.float32
            )

        else:
            next_q = network(next_state)

            target = reward + gamma * torch.max(next_q)

    loss = loss_fn(prediction, target)

    # NEW 1: 检测 Loss 是否正常
    if not torch.isfinite(loss).item():
        raise RuntimeError("Loss is NaN or Inf")

    optimizer.zero_grad()
    loss.backward()

    # NEW 2: 梯度裁剪
    grad_norm = torch.nn.utils.clip_grad_norm_(
        network.parameters(),
        max_norm=10.0,
        error_if_nonfinite=True
    )

    optimizer.step()

    # NEW 3: 同时返回 Loss 和裁剪前的梯度范数
    return loss.item(), grad_norm.item()


# 6. 完整训练循环
def train():

    epsilon = 1.0
    success_count = 0

    for episode in range(500):

        state = START
        total_reward = 0

        # NEW 4: 记录本轮最大梯度范数
        max_grad_norm = 0.0
        clip_count = 0

        for index in range(MAX_STEPS):

            action = choose_action(state, epsilon)

            next_state = step(state, action)

            is_timeout = (index == MAX_STEPS - 1)

            reward, done = get_reward(
                next_state, is_timeout
            )

            # NEW 5: 接收 Loss 和梯度范数
            loss, grad_norm = train_step(
                state,
                action,
                reward,
                next_state,
                done
            )

            max_grad_norm = max(max_grad_norm, grad_norm)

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

        # NEW 6: 增加梯度监控数据
        print(
            "Episode:", episode + 1,
            "Reward:", total_reward,
            "Result:", result,
            "Loss:", round(loss, 4),
            "Max Gradient:", round(max_grad_norm, 4),
            "Clip Count:", clip_count,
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

    # NEW 7: 使用新的模型名称
    torch.save(
        network.state_dict(),
        "output/online_q_clipping_seed42.pt"
    )

    demo()
