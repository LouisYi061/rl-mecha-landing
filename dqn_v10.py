"""V10: basic DQN, scaled learning rewards and optional success bonus."""
import argparse
import copy
import logging
import random
from collections import deque
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from environment import START, MAX_STEPS, step, landing_result, ACTION_NAMES

# [V1/V3/V4/V5 -> V9] Shorter experiment, same basic DQN.
EPISODES = 800
GAMMA = 0.99
BATCH_SIZE = 32
EPSILON_DECAY = 0.995
EPSILON_MIN = 0.05
TARGET_UPDATE = 100
LEARNING_RATE = 0.001

# [V1/V3] Reproducible, separate exploration and replay randomness.
random.seed(42)
torch.manual_seed(42)
replay_rng = random.Random(42)

# [V1] Predict four action values from four state features.
network = nn.Sequential(nn.Linear(4, 24), nn.ReLU(), nn.Linear(24, 4))
# [V4] Hold TD targets fixed between synchronizations.
target_network = copy.deepcopy(network)
target_network.requires_grad_(False)
# [V1 -> V7] MSE and Adam.
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
# [V3] Reuse past transitions.
buffer = deque(maxlen=5000)
updates = 0


# [V1] Epsilon-greedy; same input scale for acting and learning.
def choose_action(state, epsilon):
    if epsilon > 0 and random.random() < epsilon:
        return random.randrange(4)
    with torch.no_grad():
        return network(torch.tensor(state, dtype=torch.float32) / 10).argmax().item()


# [V6-A -> V9] Keep terminal rewards; end irrelevant flights early.
def get_reward(state, timed_out, bounded):
    result = landing_result(state)
    if result == "软着陆":
        return 100, result
    if result != "飞行中":
        return -50, result
    x, height, _, _ = state
    if bounded and (abs(x) > 10 or height > 10):  # [V9] Optional boundary.
        return -50, "飞出边界"
    if timed_out:
        return -50, "超时"
    return -1, "飞行中"


# [V3/V4] Sample a batch and compute the standard DQN target.
def train_step():
    global updates
    if len(buffer) < BATCH_SIZE:
        return None
    states, actions, rewards, next_states, dones = zip(*replay_rng.sample(buffer, BATCH_SIZE))
    states = torch.tensor(states, dtype=torch.float32) / 10
    next_states = torch.tensor(next_states, dtype=torch.float32) / 10
    actions = torch.tensor(actions, dtype=torch.long)
    rewards = torch.tensor(rewards, dtype=torch.float32)
    dones = torch.tensor(dones, dtype=torch.bool)

    predictions = network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        next_q = target_network(next_states).max(dim=1).values
        targets = torch.where(dones, rewards, rewards + GAMMA * next_q)

    # [V1/V2 -> V9] Basic gradient update; no clipping, keep finite-loss check.
    loss = loss_fn(predictions, targets)
    if not torch.isfinite(loss).item():
        raise RuntimeError("Loss is NaN or Inf")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # [V4] Hard target update every 100 optimizer steps.
    updates += 1
    if updates % TARGET_UPDATE == 0:
        target_network.load_state_dict(network.state_dict())
    return loss.item()


# [V4] Greedy evaluation; does not train or consume exploration randomness.
def demo(bounded):
    state = START
    total = 0
    logging.info("Demo START: %s", state)
    for i in range(MAX_STEPS):
        action = choose_action(state, 0)
        state = step(state, action)
        reward, result = get_reward(state, i == MAX_STEPS - 1, bounded)
        total += reward
        logging.info("Step: %d Action: %s State: %s", i + 1, ACTION_NAMES[action], state)
        if result != "飞行中":
            logging.info("Demo Result: %s | Demo Reward: %s", result, total)
            return result


# [V1/V3 -> V9] Train, report success, save independent checkpoints.
def train(bounded, run_id, success_bonus):
    epsilon = 1.0
    successes = 0
    recent = deque(maxlen=100)
    for episode in range(1, EPISODES + 1):
        state = START
        total = 0
        for i in range(MAX_STEPS):
            action = choose_action(state, epsilon)
            next_state = step(state, action)
            reward, result = get_reward(next_state, i == MAX_STEPS - 1, bounded)
            done = result != "飞行中"
            # [V9 -> V10] Scale learning targets; amplify successful landings only.
            # Report the original environment reward for fair comparisons.
            learning_reward = reward / 100.0
            if result == "软着陆":
                learning_reward *= success_bonus
            buffer.append((state, action, learning_reward, next_state, done))
            loss = train_step()
            state = next_state
            total += reward
            if done:
                break
        success = int(result == "软着陆")
        successes += success
        recent.append(success)
        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)
        logging.info("Episode: %d Reward: %s Result: %s Loss: %s Epsilon: %.3f",
                     episode, total, result, "Warmup" if loss is None else round(loss, 4), epsilon)
        if episode % 100 == 0:
            logging.info("Recent 100 Success Rate: %.2f%%", 100 * sum(recent) / len(recent))
        if episode % 200 == 0:
            if not all(torch.isfinite(p).all().item() for p in network.parameters()):
                raise RuntimeError("Model parameters are NaN or Inf")
            path = f"output/dqn_v10_{run_id}_ep{episode}.pt"
            torch.save(network.state_dict(), path)
            logging.info("Checkpoint Episode: %d | Model Saved: %s", episode, path)
            demo(bounded)
    logging.info("Training Finished | Total Successes: %d/%d | Success Rate: %.2f%%",
                 successes, EPISODES, 100 * successes / EPISODES)
    logging.info("Total Network Updates: %d", updates)


# [V4 -> V9] One source file, separate runs and timestamped outputs.
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--unbounded", action="store_true", help="Use original environment")
    # [V10] One optional parameter; A=1, B=2.
    parser.add_argument("--success-bonus", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    bounded = not args.unbounded
    mode = "bounded" if bounded else "original"
    run_id = f"{mode}_bonus{args.success_bonus}_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    Path("output").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[
        logging.FileHandler(f"output/experiment10_{run_id}.txt", encoding="utf-8"),
        logging.StreamHandler(),
    ])
    logging.info("V10 | Environment: %s | Seed: 42 | Episodes: %d | Max Steps: %d", mode, EPISODES, MAX_STEPS)
    logging.info("Adam: %s | Gamma: %s | Batch: %d | Target update: %d | Replay: 5000",
                 LEARNING_RATE, GAMMA, BATCH_SIZE, TARGET_UPDATE)
    logging.info("Rewards: +100/-50/-1 | Input divisor: 10 | Epsilon decay: %s | Min: %s | Clipping: off",
                 EPSILON_DECAY, EPSILON_MIN)
    logging.info("Learning rewards: +%s/-0.5/-0.01 | Original evaluation rewards unchanged", args.success_bonus)
    try:
        train(bounded, run_id, args.success_bonus)
    except Exception:
        logging.exception("Training failed")
        raise
