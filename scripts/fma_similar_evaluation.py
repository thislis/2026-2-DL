"""Compare the FMA similar-track and relative-loss arms on identical official splits."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from music_popularity.artifacts import write_json
from music_popularity.fma.common import file_hash
from music_popularity.fma.performance import count_metrics


STUDY = Path("runs/fma-similar-tracks")
BASELINE = Path("runs/fma-performance-v2-loss")
MANIFEST = Path("data/processed/fma-medium-v1/manifest.parquet")
ARMS = {
    "A": "frozen CNN + FT, count-MAE head",
    "B": "neighbor trimmed mean",
    "C": "neighbor statistics + frozen CNN and FT, MAPE residual head",
    "D": "neighbor statistics only, MAPE residual head",
    "E": "frozen CNN + FT, direct MAPE head",
}


def align(frame, track_ids, source):
    if not frame.index.is_unique or frame.index.hasnans:
        raise ValueError(f"Missing or duplicate track ID in {source}")
    if len(frame) != len(track_ids) or not track_ids.isin(frame.index).all():
        raise ValueError(f"Track IDs differ from the official manifest in {source}")
    return frame.loc[track_ids]


def read_predictions(path, reference):
    frame = pd.read_csv(path, usecols=["track_id", "artist_id", "listens", "predicted_count"])
    frame = align(frame.set_index("track_id"), reference.index, path)
    for column in ("artist_id", "listens"):
        if not np.array_equal(frame[column].to_numpy(), reference[column].to_numpy()):
            raise ValueError(f"{column} differs from the official manifest in {path}")
    return frame.predicted_count.to_numpy(dtype=np.float64)


def metrics(track_ids, actual, predicted):
    scores = count_metrics(track_ids, actual, predicted)
    positive_actual = actual > 0
    scores["n_zero"] = int((~positive_actual).sum())
    scores["mape_pct"] = (
        float(100 * np.mean(np.abs(1 - predicted[positive_actual] / actual[positive_actual])))
        if positive_actual.any() else None
    )
    hits = np.lexsort((track_ids, -actual))[:scores["top_k"]]
    for name, group in (("all", np.arange(len(actual))), ("top", hits)):
        positive = group[actual[group] > 0]
        scores[f"{name}_ratio_n"] = len(positive)
        scores[f"{name}_median_pred_over_actual"] = (
            float(np.median(predicted[positive] / actual[positive])) if len(positive) else None
        )
    return scores


def artist_intervals(artist_ids, changes, weights):
    """Resample artists with all their tracks and use common draws for every contrast."""
    totals = changes.assign(weight=weights).groupby(artist_ids).sum()
    if artist_ids.isna().any():
        raise ValueError("Artist-paired intervals require known artist IDs")
    rng = np.random.default_rng(42)
    picks = rng.integers(len(totals), size=(1000, len(totals)))
    weight = totals.weight.to_numpy()
    denominators = weight[picks].sum(axis=1)
    valid = denominators > 0
    result = {}
    for pair in changes:
        delta = totals[pair].to_numpy()
        replicates = 100 * delta[picks[valid]].sum(axis=1) / denominators[valid]
        result[pair] = {
            "difference_pp": float(100 * delta.sum() / weight.sum()) if weight.sum() else None,
            "ci95_pp": np.quantile(replicates, [0.025, 0.975]).tolist() if valid.any() else None,
        }
    return {
        "bootstrap_seed": 42, "resamples": len(picks), "valid_resamples": int(valid.sum()),
        "n_artists": len(totals), "comparisons": result,
    }


def paired_metrics(reference, errors):
    seed_means = {arm: np.mean(values, axis=0) for arm, values in errors.items()}
    pairs = [("C", "A"), ("C", "B"), ("C", "D"), ("C", "E"), ("E", "A")]
    changes = pd.DataFrame({
        f"{model}-{baseline}": seed_means[model] - seed_means[baseline] for model, baseline in pairs
    }, index=reference.index)
    positive = reference.listens > 0
    relative = changes.div(reference.listens.where(positive), axis="index").fillna(0)
    return {
        "paired_mape": artist_intervals(reference.artist_id, relative, positive),
        "paired_wape": artist_intervals(reference.artist_id, changes, reference.listens),
    }


def evaluate_split(study, baseline, reference, neighbor_counts, seeds, split):
    ids = reference.index.to_numpy()
    actual = reference.listens.to_numpy(dtype=np.float64)
    errors = {arm: [] for arm in ARMS}
    rows = []
    for seed in seeds:
        filename = f"predictions-{split}.csv"
        predictions = {
            "A": read_predictions(baseline / f"s{seed}-count_mae" / filename, reference),
            "B": neighbor_counts.loc[reference.index].to_numpy(dtype=np.float64),
            "C": read_predictions(study / f"s{seed}-audio" / filename, reference),
            "D": read_predictions(study / f"s{seed}-stats" / filename, reference),
            "E": read_predictions(study / f"s{seed}-direct" / filename, reference),
        }
        for arm, predicted in predictions.items():
            rows.append({"seed": seed, "arm": arm, **metrics(ids, actual, predicted)})
            errors[arm].append(np.abs(predicted - actual))
    means = pd.DataFrame(rows).drop(columns="seed").groupby("arm").mean()
    # Retain JSON null for ratios with no positive actual counts.
    means = means.astype(object).where(means.notna(), None)
    return {
        "by_seed": rows, "seed_mean": means.to_dict(orient="index"),
        **paired_metrics(reference, errors),
    }


def evaluate(study, baseline, manifest_path, seeds):
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Provide one or more distinct training seeds")
    manifest = pd.read_parquet(manifest_path, columns=["track_id", "split", "listens", "artist_id"])
    manifest = manifest.set_index("track_id", verify_integrity=True).sort_index()
    if manifest.index.hasnans:
        raise ValueError("Missing track ID in the official manifest")
    neighbors = study / "neighbors" / "features.parquet"
    features = pd.read_parquet(neighbors, columns=["track_id", "trimmed_mean"]).set_index("track_id")
    neighbor_counts = align(features, manifest.index, neighbors).trimmed_mean
    return {
        "arms": ARMS, "training_seeds": seeds, "manifest_sha256": file_hash(manifest_path),
        "deterministic_arm": "B", "primary_metric": "mape_pct",
        "splits": {
            split: evaluate_split(study, baseline, manifest[manifest.split == split], neighbor_counts, seeds, split)
            for split in ("validation", "test")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2026, 3407])
    args = parser.parse_args()
    report = evaluate(args.study, args.baseline, args.manifest, args.seeds)
    destination = args.study / "evaluation.json"
    with TemporaryDirectory(dir=args.study) as staging:
        tmp = Path(staging) / destination.name
        write_json(tmp, report)
        tmp.replace(destination)
    print(destination)


if __name__ == "__main__":
    main()
