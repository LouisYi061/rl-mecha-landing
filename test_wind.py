"""Evaluate archived policies without training. Run with uv run test_wind.py."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import cache
from statistics import mean

from robustness import (ARCHIVE, MODELS, OUTCOMES, ROOT, SEEDS, START, TEST_STARTS,
                        VELOCITIES, WINDS, checkpoint, feasible, flight, load_agent)

is_feasible = cache(feasible)


def cases():
    for group, starts in (("held-out", TEST_STARTS), ("original", [START])):
        for x, h, _, vy in starts:
            for vx in VELOCITIES:
                yield "velocity", group, (x, h, vx, vy), "No Wind"
            for wind in WINDS:
                yield "wind", group, (x, h, 0, vy), wind


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(path, model, seed, trace=None):
    choose = load_agent(path)
    rows = []
    for experiment, group, start, wind in cases():
        ticks = list(flight(choose, start, wind))
        last = ticks[-1]
        unknown = [t["action"] for t in ticks if t["known"] is False]
        row = dict(experiment=experiment, group=group, model=model, seed=seed, x=start[0],
                   height=start[1], vx=start[2], vy=start[3], wind=wind,
                   feasible=int(is_feasible(start, wind)), outcome=last["result"],
                   total_reward=last["total"], steps=last["tick"],
                   known=sum(t["known"] is True for t in ticks), unknown=len(unknown))
        for a in range(4):
            row[f"unknown_action_{a}"] = unknown.count(a)
        if last["result"] == "Soft Landing" and not row["feasible"]:
            raise RuntimeError("Successful rollout contradicts BFS")
        rows.append(row)
        if trace:
            trace.write(json.dumps(dict(**row, ticks=ticks), separators=(",", ":")) + "\n")
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        condition = r["wind"] if r["experiment"] == "wind" else r["vx"]
        key = (r["experiment"], r["group"], r["model"], condition)
        groups[key].append(r)
    summary = []
    for (experiment, group, model, condition), sample in groups.items():
        counts = Counter(r["outcome"] for r in sample)
        wins = counts["Soft Landing"]
        possible = sum(r["feasible"] for r in sample)
        known = sum(r["known"] for r in sample)
        unknown = sum(r["unknown"] for r in sample)
        summary.append(dict(experiment=experiment, group=group, model=model, condition=condition,
                            trials=len(sample), wins=wins, feasible=possible,
                            success_pct=100*wins/len(sample),
                            feasible_success_pct=100*wins/possible if possible else "",
                            mean_return=mean(r["total_reward"] for r in sample),
                            mean_steps=mean(r["steps"] for r in sample), known=known, unknown=unknown,
                            unknown_pct=100*unknown/(known+unknown) if known+unknown else "",
                            **{s: counts[s] for s in list(OUTCOMES.values())[:-1]},
                            **{f"unknown_action_{a}": sum(r[f"unknown_action_{a}"] for r in sample)
                               for a in range(4)}))
    return summary


def main():
    from robustness_plots import plot_results
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory = ROOT / "output" / "robustness" / stamp
    directory.mkdir(parents=True)
    (directory / "trajectories").mkdir()
    rows, other, manifest = [], [], []
    with gzip.open(directory / "trajectories/flights.jsonl.gz", "wt", encoding="utf8") as trace:
        for model in MODELS:
            seeds = (42,) if model == "Q-learning" else SEEDS
            episodes = (500, 1000, 1500, 2000) if model == "Q-learning" else (200, 400, 600, 800)
            for seed in seeds:
                for episode in episodes:
                    path = checkpoint(model, seed, episode)
                    primary = episode == episodes[-1]
                    manifest.append(dict(path=path.relative_to(ROOT), model=model, seed=seed,
                                         episode=episode, primary=primary,
                                         sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                    flights = evaluate(path, model, seed, trace if primary else None)
                    if primary:
                        rows.extend(flights)
                    else:
                        other.extend(dict(episode=episode, **r) for r in flights)
    # V10-A's separately saved single-seed run uses the same seed as its paired batch run.
    # Verify that these extra four files are exact parameter duplicates before excluding them.
    import torch
    for path in sorted(ARCHIVE.glob("dqn_v10_bounded_bonus1_20*_ep*.pt")):
        episode = int(path.stem.split("_ep")[-1])
        ref = checkpoint("V10-A", 42, episode)
        actual = torch.load(path, weights_only=True)
        expected = torch.load(ref, weights_only=True)
        if not all(torch.equal(actual[k], v) for k, v in expected.items()):
            raise ValueError(f"Unexpected distinct duplicate: {path}")
        manifest.append(dict(path=path.relative_to(ROOT), model="V10-A", seed=42, episode=episode,
                             primary="duplicate", sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    write_csv(directory / "checkpoints.csv", manifest)
    write_csv(directory / "intermediate_results.csv", other)
    for name in ("wind", "velocity"):
        write_csv(directory / f"{name}_results.csv", [r for r in rows if r["experiment"] == name])
    summary = summarize(rows)
    write_csv(directory / "metrics.csv", summary)
    lines = ["Frozen final checkpoints. Rates below use model-start trials.",
             "experiment / start set / model / condition: wins/all, wins/feasible, mean return, mean steps"]
    for r in summary:
        feasible_score = f"{r['wins']}/{r['feasible']}" if r["feasible"] else "N/A (0 feasible)"
        lines.append("{experiment} / {group} / {model} / {condition}: {wins}/{trials}, "
                     "{feasible_score}, {mean_return:.2f}, {mean_steps:.2f}".format(feasible_score=feasible_score, **r))
    (directory / "robustness_summary.txt").write_text("\n".join(lines)+"\n", encoding="utf8")
    plot_results(directory)
    print(directory.relative_to(ROOT))


if __name__ == "__main__":
    main()
