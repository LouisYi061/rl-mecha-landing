"""Compare two frozen V11 policies. Run with --step to pause before each tick."""
import argparse
from copy import deepcopy
from pathlib import Path

import torch

import dqn_v11 as v
from environment import ACTION_NAMES, MAX_STEPS, step


def load_policy(mode):
    archive = Path(__file__).resolve().parent / "experiments" / "mac" / "output"
    filename = f"dqn_v11_{mode}_seed42_20261203_142940_304710_ep800.pt"
    net = deepcopy(v.network)
    weights = torch.load(archive / filename, map_location="cpu", weights_only=True)
    net.load_state_dict(weights)
    return net.eval()


@torch.inference_mode()
def replay(start, pause=False):
    policies = {mode: load_policy(mode) for mode in ("fixed", "diverse")}
    active = dict.fromkeys(policies, start)
    totals = dict.fromkeys(policies, 0)
    print(f"V11 | seed 42 | episode 800 | start {start}")
    for tick in range(1, MAX_STEPS + 1):
        if pause:
            input(f"Press Enter for step {tick} ")
        for mode, state in list(active.items()):
            q = policies[mode](torch.tensor(state, dtype=torch.float32) / 10)
            action = q.argmax().item()
            next_state = step(state, action)
            reward, result = v.get_reward(next_state, tick == MAX_STEPS, True)
            totals[mode] += reward
            values = ", ".join(f"{value:.3f}" for value in q.tolist())
            print(f"{tick} {mode:7} Q=[{values}] {ACTION_NAMES[action]} -> {next_state}"
                  f"  r={reward}  return={totals[mode]}  {result}")
            if result == "飞行中":
                active[mode] = next_state
            else:
                del active[mode]
        if not active:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, nargs=2, metavar=("X", "HEIGHT"), default=(3, 3))
    parser.add_argument("--step", action="store_true", help="wait for Enter before each tick")
    parser.add_argument("--wind-controls", action="store_true", help="open the live robustness demo")
    parser.add_argument("--seed", type=int, choices=v.SEEDS, default=42, help="DQN seed for wind controls")
    args = parser.parse_args()
    start = (*args.start, 0, 2)
    if start not in v.TEST_STARTS and not (args.wind_controls and start == v.START):
        parser.error("Use a held-out start: x=-3..3, height=3..5, excluding (-2,4).")
    if args.wind_controls:
        from wind_demo import run
        run(args.start, args.seed)
    else:
        replay(start, args.step)
