"""V11: compare fixed and diverse initial states, same V10-A DQN."""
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
def train(bounded, run_id, train_starts, start_rng):  # [V11] Only change reset distribution.
    epsilon = 1.0
    successes = 0
    recent = deque(maxlen=100)
    for episode in range(1, EPISODES + 1):
        state = start_rng.choice(train_starts)  # [V11] Independent RNG.
        total = 0
        for i in range(MAX_STEPS):
            action = choose_action(state, epsilon)
            next_state = step(state, action)
            reward, result = get_reward(next_state, i == MAX_STEPS - 1, bounded)
            done = result != "飞行中"
            # [V9 -> V10] Scale learning targets (V10-A, success bonus fixed to 1).
            # Report the original environment reward for fair comparisons.
            learning_reward = reward / 100.0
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
            path = f"output/dqn_v11_{run_id}_ep{episode}.pt"
            torch.save(network.state_dict(), path)
            logging.info("Checkpoint Episode: %d | Model Saved: %s", episode, path)
            demo(bounded)
    logging.info("Training Finished | Total Successes: %d/%d | Success Rate: %.2f%%",
                 successes, EPISODES, 100 * successes / EPISODES)
    logging.info("Total Network Updates: %d", updates)


# [V11] Experimental protocol; no changes to the DQN update.
SEEDS = (42, 1, 7, 21, 100)
TEST_STARTS = [(x, h, 0, 2) for x in range(-3, 4) for h in (3, 4, 5)
               if (x, h, 0, 2) != START]
TRAIN_CANDIDATES = [START] + [(x, h, 0, 2) for x in range(-3, 4) for h in (2, 6)]


def solvable(start):
    # [V10-test] Feasibility check only; no reference actions enter replay.
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        state, depth = queue.popleft()
        for action in range(4):
            ns = step(state, action)
            _, result = get_reward(ns, depth + 1 == MAX_STEPS, True)
            if result == "软着陆":
                return True
            if result == "飞行中" and ns not in seen:
                seen.add(ns)
                queue.append((ns, depth + 1))
    return False


def reset(seed):
    # [V10-test] Independent model, optimizer, replay and RNG for each run.
    global network, target_network, optimizer, replay_rng, updates
    random.seed(seed)
    torch.manual_seed(seed)
    replay_rng = random.Random(seed)
    network = nn.Sequential(nn.Linear(4, 24), nn.ReLU(), nn.Linear(24, 4))
    target_network = copy.deepcopy(network)
    target_network.requires_grad_(False)
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    buffer.clear()
    updates = 0


def evaluate(start):
    # [V10-test] Frozen greedy policy; no training or exploration.
    state = start
    for i in range(MAX_STEPS):
        state = step(state, choose_action(state, 0))
        _, result = get_reward(state, i == MAX_STEPS - 1, True)
        if result != "飞行中":
            return result


if __name__ == "__main__":
    # [V11] Paired fixed/diverse trials, same test cases for all seeds.
    Path("output").mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    diverse = [s for s in TRAIN_CANDIDATES if solvable(s)]
    tests = [s for s in TEST_STARTS if solvable(s)]
    assert START in diverse and not set(diverse) & set(tests)
    rows = [f"V11 | torch={torch.__version__} | Episodes={EPISODES} | bounded | bonus=1",
            f"Training starts: {diverse}", f"Test starts: {tests}",
            "Mode | Seed | Train successes | Last100 | Fixed demo | Train-set test | Held-out start test | Updates"]
    for mode, starts in (("fixed", [START]), ("diverse", diverse)):
        for seed in SEEDS:
            reset(seed)
            run_id = f"{mode}_seed{seed}_{stamp}"
            log_path = Path(f"output/experiment11_{run_id}.txt")
            logging.basicConfig(level=logging.INFO, format="%(message)s", force=True,
                                handlers=[logging.FileHandler(log_path, encoding="utf-8")])
            logging.info("V11 | %s | seed=%d | starts=%s", mode, seed, starts)
            train(True, run_id, starts, random.Random(seed))
            fixed = evaluate(START)
            seen_wins = sum(evaluate(s) == "软着陆" for s in starts)
            results = [(s, evaluate(s)) for s in tests]
            for s, result in results:
                logging.info("Test START: %s | Result: %s", s, result)
            wins = sum(r == "软着陆" for _, r in results)
            episodes = [line for line in log_path.read_text(encoding="utf-8").splitlines()
                        if line.startswith("Episode: ")]
            count = sum("Result: 软着陆" in line for line in episodes)
            last = sum("Result: 软着陆" in line for line in episodes[-100:])
            row = f"{mode} | {seed} | {count}/{len(episodes)} | {last}/100 | {fixed} | {seen_wins}/{len(starts)} | {wins}/{len(tests)} | {updates}"
            rows.append(row)
            print(row, flush=True)
            logging.shutdown()
    summary = Path(f"output/v11_summary_{stamp}.txt")
    summary.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("Summary:", summary)
