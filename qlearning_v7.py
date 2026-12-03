# Mecha Soft Landing — V7-Q: Tabular Q-learning
# [V7-Q] 新的独立对照算法：只用Q表，不使用神经网络、经验回放或目标网络。
import random                       # [V1 -> V7-Q] 随机探索
import logging                      # [V4] 自动记录TXT
import json                         # [V7-Q] 保存Q表为可阅读的JSON
from collections import defaultdict # [V7-Q] 遇到新状态自动创建4个Q-value
from datetime import datetime       # [V4] 独立实验时间戳
from pathlib import Path            # [V4] 输出目录
from environment import START, MAX_STEPS, step, landing_result, ACTION_NAMES  # [V1]

random.seed(42)                     # [V1] 固定随机种子
EPISODES = 2000                     # [V4] 训练轮数
ALPHA = 0.1                         # [V7-Q] 表格学习率
GAMMA = 0.99                        # [V1] 折扣因子
EPSILON_DECAY = 0.998               # [V1 -> V5] 探索率缓慢衰减
EPSILON_MIN = 0.05                  # [V5] 最低探索率
Q = defaultdict(lambda: [0.0] * 4)  # [V7-Q] 每个新状态的四个动作初值为0


# [V1 -> V7-Q] epsilon-greedy，利用时直接查表；平局取编号最小的动作。
def choose_action(state, epsilon):
    if epsilon > 0 and random.random() < epsilon:
        return random.randint(0, 3)
    values = Q.get(state, [0.0] * 4)
    return max(range(4), key=lambda action: values[action])


# [V1 -> V6-A] 同样的终止奖励；不引入过程奖励。
def get_reward(next_state, timed_out=False):
    result = landing_result(next_state)
    if result == "软着陆":
        return 100, True
    if result != "飞行中" or timed_out:
        return -50, True
    return -1, False


# [V7-Q] 课堂Q-learning公式：直接更新当前状态、当前动作的一个数值。
def update(state, action, reward, next_state, done):
    target = reward if done else reward + GAMMA * max(Q[next_state])  # TD Target
    delta = target - Q[state][action]                                # TD Error
    Q[state][action] += ALPHA * delta                                 # Q更新


# [V1 -> V4] 关闭探索进行Demo，不更新Q表；[V7-Q] 保存表格而非网络权重。
def checkpoint(run_id, episode):
    model_path = f"output/qlearning_v7_{run_id}_ep{episode}.json"
    with open(model_path, "w", encoding="utf-8") as f:
        json.dump(list(Q.items()), f, ensure_ascii=False)  # [V7-Q] 元组状态序列化为列表
    logging.info(f"Checkpoint Episode: {episode} | Model Saved: {model_path}")
    state, total_reward = START, 0
    logging.info(f"初始状态: {state}")
    for index in range(MAX_STEPS):
        action = choose_action(state, 0)
        state = step(state, action)
        reward, done = get_reward(state, index == MAX_STEPS - 1)
        total_reward += reward
        logging.info(f"Step: {index + 1} Action: {ACTION_NAMES[action]} State: {state}")
        if done:
            result = landing_result(state)
            logging.info(f"最终结果: {'超时' if result == '飞行中' else result}")
            logging.info(f"Demo Reward: {total_reward}")
            break


# [V1 -> V7-Q] 训练流程与DQN相同，但每次直接更新Q表，无需保存经验。
def train(run_id):
    epsilon, successes, recent_successes = 1.0, 0, 0
    for episode in range(1, EPISODES + 1):
        state, total_reward = START, 0
        for index in range(MAX_STEPS):
            action = choose_action(state, epsilon)
            next_state = step(state, action)
            reward, done = get_reward(next_state, index == MAX_STEPS - 1)
            update(state, action, reward, next_state, done)  # [V7-Q] 单条TD更新
            state = next_state
            total_reward += reward
            if done:
                break
        result = landing_result(state)
        success = int(result == "软着陆")
        successes += success
        recent_successes += success
        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)  # [V5]
        result = "超时" if result == "飞行中" else result
        # [V4] 记录每轮表现；epsilon为下一轮的探索率。
        logging.info(f"Episode: {episode} Reward: {total_reward} Result: {result} "
                     f"Table Size: {len(Q)} Epsilon: {epsilon:.3f}")
        if episode % 100 == 0:
            logging.info(f"Recent 100 Success Rate: {recent_successes}%")
            recent_successes = 0
        if episode % 500 == 0:
            checkpoint(run_id, episode)  # [V4] 阶段性保存与贪婪测试
    logging.info(f"Total Successes: {successes}")
    logging.info(f"Training Success Rate: {successes / EPISODES}")


# [V4] 每次运行自动写新的TXT，同时在终端显示。
if __name__ == "__main__":
    Path("output").mkdir(exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = f"output/experiment07q_{run_id}.txt"
    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[
        logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()])
    logging.info("Experiment 07-Q - Tabular Q-learning")
    logging.info(f"Episodes: {EPISODES} Alpha: {ALPHA} Gamma: {GAMMA} Seed: 42")
    logging.info(f"Success Reward: 100 Failure Reward: -50 Step Reward: -1")
    logging.info(f"Epsilon Decay: {EPSILON_DECAY} Minimum Epsilon: {EPSILON_MIN}")
    try:
        train(run_id)
    except Exception:
        logging.exception("Training failed")
        raise
    logging.info(f"Log Saved: {log_path}")
