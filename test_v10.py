"""V10 test: repeat training with different seeds and evaluate new starts.
Run next to dqn_v10.py and environment.py. Neither source is modified.
"""
import logging
import random
from datetime import datetime
from pathlib import Path
from collections import deque
import torch
from torch import nn
import dqn_v10 as v10

# [V10-test] Fixed test plan. All models train for 800 episodes from START.
SEEDS = (42, 1, 7, 21, 100)
TEST_STARTS = [(x, h, 0, 2) for x in range(-3, 4) for h in (3, 4, 5)
               if (x, h, 0, 2) != v10.START]

def reset(seed):
    # [V10-test] Reset ALL training state; no trained weights are reused.
    random.seed(seed)
    torch.manual_seed(seed)
    v10.replay_rng = random.Random(seed)
    v10.network = nn.Sequential(nn.Linear(4, 24), nn.ReLU(), nn.Linear(24, 4))
    v10.target_network.load_state_dict(v10.network.state_dict())
    v10.optimizer = torch.optim.Adam(v10.network.parameters(), lr=v10.LEARNING_RATE)
    v10.buffer.clear()
    v10.updates = 0


def evaluate(start):
    # [V10-test] Greedy evaluation: no exploration, learning or replay writes.
    state = start
    for i in range(v10.MAX_STEPS):
        action = v10.choose_action(state, 0)
        state = v10.step(state, action)
        _, result = v10.get_reward(state, i == v10.MAX_STEPS - 1, True)
        if result != '飞行中':
            return result


def solvable(start):
    # [V10-test] BFS only checks test-state feasibility; never used in training.
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        state, depth = queue.popleft()
        for action in range(4):
            ns = v10.step(state, action)
            _, result = v10.get_reward(ns, depth + 1 == v10.MAX_STEPS, True)
            if result == '软着陆':
                return True
            if result == '飞行中' and ns not in seen:
                seen.add(ns)
                queue.append((ns, depth + 1))
    return False


if __name__ == '__main__':
    Path('output').mkdir(exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    feasible = [s for s in TEST_STARTS if solvable(s)]
    summary = Path(f'output/v10_seed_summary_{stamp}.txt')
    rows = [f'V10-A | 800 episodes | bonus=1 | bounded | torch={torch.__version__}',
            f'Feasible test starts: {len(feasible)}/{len(TEST_STARTS)}',
            'Seed | training successes | last100 successes | fixed-start demo | new-start success']
    for seed in SEEDS:
        reset(seed)
        run_id = f'bounded_bonus1_seed{seed}_{stamp}'
        log_path = Path(f'output/experiment10_{run_id}.txt')
        logging.basicConfig(level=logging.INFO, format='%(message)s', force=True,
                            handlers=[logging.FileHandler(log_path, encoding='utf-8')])
        logging.info('V10-A | Seed: %d | Episodes: %d | bounded | bonus=1', seed, v10.EPISODES)
        v10.train(True, run_id, 1)
        fixed = evaluate(v10.START)
        results = [(s, evaluate(s)) for s in feasible]
        for s, result in results:
            logging.info('New START: %s | Result: %s', s, result)
        wins = sum(r == '软着陆' for _, r in results)
        episodes = [line for line in log_path.read_text(encoding='utf-8').splitlines()
                    if line.startswith('Episode: ')]
        count = sum('Result: 软着陆' in line for line in episodes)
        last = sum('Result: 软着陆' in line for line in episodes[-100:])
        row = f'{seed} | {count}/{len(episodes)} | {last}/100 | {fixed} | {wins}/{len(feasible)}'
        rows.append(row)
        print(row, flush=True)
        logging.shutdown()
    summary.write_text('\n'.join(rows) + '\n', encoding='utf-8')
    print('Summary:', summary)
