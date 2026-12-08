"""Frozen policies and deterministic flights shared by evaluation and the live demo."""
import json
from collections import deque
from pathlib import Path

import torch
from torch import nn

from dqn_v11 import SEEDS, TEST_STARTS, get_reward
from environment import MAX_STEPS, START, step

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "experiments/mac/output"
WINDS = {"No Wind": (0, 1), "Intermittent Left": (-1, 3),
         "Intermittent Right": (1, 3), "Constant Left": (-1, 1), "Constant Right": (1, 1)}
VELOCITIES = (-2, -1, 0, 1, 2)
ACTIONS = ("Engines off", "Up", "Left-up", "Right-up")
OUTCOMES = {"软着陆": "Soft Landing", "落在平台外": "Outside Platform",
            "触地过快": "High-speed Landing", "飞出边界": "Out of Bounds", "超时": "Timeout",
            "飞行中": "In flight"}
MODELS = ("Q-learning", "V10-A", "V11")


def checkpoint(model, seed, episode=None):
    if model == "Q-learning":
        if seed != 42:
            raise ValueError("The archived table uses seed 42")
        stem = "qlearning_v7_20261203_122042_514111"
        return ARCHIVE / f"{stem}_ep{episode or 2000}.json"
    stems = {"V10-A": f"dqn_v10_bounded_bonus1_seed{seed}_20261203_140819_784529",
             "V11": f"dqn_v11_diverse_seed{seed}_20261203_142940_304710"}
    return ARCHIVE / f"{stems[model]}_ep{episode or 800}.pt"


def load_agent(path):
    """Return greedy action and Q-table membership (None for a network)."""
    if path.suffix == ".json":
        table = {tuple(s): values for s, values in json.loads(path.read_text())}

        def choose(state):
            values = table.get(state, [0.0] * 4)
            return max(range(4), key=values.__getitem__), state in table
        return choose

    network = nn.Sequential(nn.Linear(4, 24), nn.ReLU(), nn.Linear(24, 4))
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    network.eval()
    if not all(torch.isfinite(p).all() for p in network.parameters()):
        raise ValueError(f"Non-finite weights in {path.name}")

    @torch.inference_mode()
    def choose(state):
        values = network(torch.tensor(state, dtype=torch.float32) / 10)
        return values.argmax().item(), None
    return choose


def advance(state, action, condition, tick):
    # [Robustness Test] Pre-add the impulse to vx so the original step integrates it once.
    strength, period = WINDS[condition]
    wind = strength if tick % period == 0 else 0
    x, h, vx, vy = state
    next_state = step((x, h, vx + wind, vy), action)
    reward, result = get_reward(next_state, tick == MAX_STEPS, bounded=True)
    return next_state, wind, reward, OUTCOMES[result]


def flight(choose, start, condition):
    state = start
    total = 0
    for tick in range(1, MAX_STEPS + 1):
        action, known = choose(state)
        next_state, wind, reward, result = advance(state, action, condition, tick)
        total += reward
        yield dict(tick=tick, state=state, action=action, known=known, wind=wind,
                   next_state=next_state, reward=reward, total=total, result=result)
        if result != "In flight":
            return
        state = next_state


def feasible(start, condition):
    """BFS visits each state/phase at its earliest depth (largest remaining budget)."""
    period = WINDS[condition][1]
    queue = deque([(start, 0)])
    seen = {(start, 0)}
    while queue:
        state, depth = queue.popleft()
        tick = depth + 1
        for action in range(4):
            target, _, _, result = advance(state, action, condition, tick)
            if result == "Soft Landing":
                return True
            key = (target, tick % period)
            if result == "In flight" and key not in seen:
                seen.add(key)
                queue.append((target, tick))
    return False
