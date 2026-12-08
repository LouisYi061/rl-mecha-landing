"""Cross-check final flight CSVs, aggregate metrics, weights and historical calm scores."""
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

from environment import ACCELERATION, MAX_STEPS
from robustness import ARCHIVE, ROOT, SEEDS
from test_wind import summarize


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def verify(directory):
    rows = []
    with gzip.open(directory / "trajectories/flights.jsonl.gz", "rt") as f:
        for line in f:
            row = json.loads(line)
            ticks = row.pop("ticks")
            state = [row[k] for k in ("x","height","vx","vy")]
            total = 0
            for i, tick in enumerate(ticks, 1):
                assert tick["state"] == state and tick["tick"] == i
                x,h,vx,vy = state
                ax,ay = ACCELERATION[tick["action"]]
                condition = row["wind"]
                gust = int(condition.endswith("Right")) - int(condition.endswith("Left"))
                if condition.startswith("Intermittent") and i % 3:
                    gust = 0
                vx += ax + gust
                vy += ay
                x, h = x+vx, max(0,h-vy)
                state = [x,h,vx,vy]
                if h == 0:
                    if abs(x)>1:
                        result = "Outside Platform"
                    elif abs(vx)>1 or vy>1:
                        result = "High-speed Landing"
                    else:
                        result = "Soft Landing"
                elif abs(x)>10 or h>10:
                    result = "Out of Bounds"
                elif i == MAX_STEPS:
                    result = "Timeout"
                else:
                    result = "In flight"
                reward = {"Soft Landing":100,"In flight":-1}.get(result,-50)
                total += reward
                assert (tick["next_state"],tick["wind"],tick["reward"],tick["result"],tick["total"]) == (state,gust,reward,result,total)
                assert (i == len(ticks)) == (result != "In flight")
            unknown = [t["action"] for t in ticks if t["known"] is False]
            assert row["known"] == sum(t["known"] is True for t in ticks)
            assert row["unknown"] == len(unknown) and all(a == 0 for a in unknown)
            assert all(row[f"unknown_action_{a}"] == unknown.count(a) for a in range(4))
            assert (row["steps"],row["total_reward"],row["outcome"]) == (len(ticks),total,result)
            rows.append(row)
    def text_row(r):
        return {k:str(v) for k,v in r.items()}
    assert len(rows) == 2310
    for e in ("wind","velocity"):
        assert read(directory/f"{e}_results.csv") == [text_row(r) for r in rows if r["experiment"]==e]
    assert read(directory/"metrics.csv") == [text_row(r) for r in summarize(rows)]
    for r in read(directory/"checkpoints.csv"):
        assert hashlib.sha256((ROOT/r["path"]).read_bytes()).hexdigest()==r["sha256"]
    history = next(ARCHIVE.glob("v11_summary_*.txt")).read_text().splitlines()
    for model,mode in (("V10-A","fixed"),("V11","diverse")):
        for seed in SEEDS:
            part=[r for r in rows if r["model"]==model and r["seed"]==seed and r["group"]=="held-out" and
                  r["experiment"]=="wind" and r["wind"]=="No Wind"]
            expected=next(line for line in history if line.startswith(f"{mode} | {seed} |")).split(" | ")[6]
            assert f"{sum(r['outcome']=='Soft Landing' for r in part)}/{len(part)}"==expected
    print(f"Verified {len(rows)} final flights, per-step physics and rewards, aggregates, hashes and ten historical calm scores.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
