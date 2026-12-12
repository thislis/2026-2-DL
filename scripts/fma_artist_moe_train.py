"""Run matched v2.5 source schedules. Refuse to replace previous experiment directories."""
import argparse
from pathlib import Path
import tomllib

import pandas as pd
import torch

from music_popularity.fma.artist_moe_training import train
from music_popularity.fma.common import load_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/fma-artist-moe/training.toml"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume-from", type=Path, help="Read one condition's last.pt and protocol, continue in a new folder")
    parser.add_argument("--schedules", nargs="+", choices=["D0", "D1", "D2"], default=["D0", "D1", "D2"])
    parser.add_argument("--heads", nargs="+", choices=["single", "aux", "moe"], default=["single"])
    parser.add_argument("--history", type=Path)
    parser.add_argument("--history-mode", choices=["none", "counts", "mask", "full"], default="none")
    parser.add_argument("--objective", choices=["log_mse", "l1", "poisson", "tweedie"], default="log_mse")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    for key in ("epochs", "batch-size", "draws-per-epoch"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    if args.resume_from:
        previous = load_json(args.resume_from / "protocol.json")
        cfg = previous["config"]
        device = torch.device(previous["device"])
        train(cfg, args.output / (cfg["schedule"] + "-" + cfg["head"]), device,
              resume_from=args.resume_from)
        return
    with args.config.open("rb") as stream:
        cfg = tomllib.load(stream)
    for key in ("epochs", "draws_per_epoch", "batch_size", "augment", "history_mode", "objective"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    if args.history_mode != "none" and args.history is None:
        parser.error("Supply --history for the requested history mode")
    cfg["history"] = str(args.history) if args.history else None
    device = torch.device(args.device)
    args.output.mkdir(exist_ok=False, parents=True)
    metrics = []
    for schedule in dict.fromkeys(args.schedules):
        for head in dict.fromkeys(args.heads):
            result = train(dict(cfg, schedule=schedule, head=head), args.output / f"{schedule}-{head}", device)
            metrics.append(result)
            pd.concat(metrics).to_csv(args.output / "metrics.csv", index=False)
    summary = pd.concat(metrics)
    print(summary.loc[(summary.source == "Medium") & (summary.group == "all"),
                      ["condition", "n", "mae", "rmse_log", "bias"]].to_string(index=False))


if __name__ == "__main__":
    main()
