"""Compare three fixed LightGBM regressors on the original FMA validation tracks."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


METADATA = ["track_id", "split", "genre", "listens", "log_listens"]
SPLITS = [("split", "in", ["training", "validation"])]


def model_inputs(frame, names):
    train = frame.loc[frame.split == "training"]
    valid = frame.loc[frame.split == "validation"]
    categories = sorted(train.genre.unique())

    def encode(rows):
        genre = pd.Series(pd.Categorical(rows.genre, categories=categories), index=rows.index)
        one_hot = pd.get_dummies(genre, prefix="genre", dtype=np.float32)
        return pd.concat([rows[names].astype(np.float32), one_hot], axis=1)

    return train, valid, encode(train), encode(valid)


def evaluate(name, inputs, weighted=False):
    train, valid, x_train, x_valid = inputs
    weights = train["train_weight"].to_numpy() if weighted else None
    if weighted and (not np.isfinite(weights).all() or (weights <= 0).any()):
        raise ValueError("Training weights must be finite and positive")
    model = LGBMRegressor(
        n_estimators=96, learning_rate=0.05, num_leaves=31, min_child_samples=30,
        random_state=42, n_jobs=4, verbosity=-1, force_col_wise=True,
    )
    model.fit(x_train, np.log1p(train.listens.astype(np.float64)), sample_weight=weights)
    prediction = model.predict(x_valid)
    squared_error = (prediction - np.log1p(valid.listens.astype(np.float64))) ** 2
    genre_mse = squared_error.groupby(valid.genre, observed=True).mean()
    predicted_counts = np.maximum(0, np.expm1(prediction))
    return {
        "condition": name, "n_training": len(train), "n_validation": len(valid),
        "rmse_log": np.sqrt(squared_error.mean()),
        "macro_genre_rmse_log": np.sqrt(genre_mse).mean(),
        "mae_count": np.mean(np.abs(predicted_counts - valid.listens)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/processed/fma-medium-large-resplit-v2"))
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/fma-normalized-v1"))
    args = parser.parse_args()
    names = json.loads((args.source / "feature_schema.json").read_text(encoding="utf-8"))["names"]
    if len(names) != 148 or len(set(names)) != 148:
        raise ValueError("Expected 148 ordered, unique acoustic feature names")
    source = pd.read_parquet(args.source / "manifest.parquet", columns=METADATA, filters=SPLITS)
    acoustic = pd.read_parquet(args.source / "acoustic.parquet")
    if "track_id" in acoustic:
        acoustic = acoustic.set_index("track_id")
    source = source.set_index("track_id", verify_integrity=True)
    source = source.join(acoustic.loc[source.index, names], validate="one_to_one")
    derivative = pd.read_parquet(
        args.dataset / "manifest.parquet", columns=METADATA + names + ["train_weight"], filters=SPLITS,
    ).set_index("track_id", verify_integrity=True)
    baseline = model_inputs(source, names)
    normalized = model_inputs(derivative, names)
    original_valid, current_valid = baseline[1], normalized[1]
    if not original_valid.index.equals(current_valid.index):
        raise ValueError("Validation track IDs or their order differ")
    for column in ("genre", "listens", "log_listens"):
        if not np.array_equal(original_valid[column], current_valid[column]):
            raise ValueError(f"Validation tracks differ in {column}")
    results = [
        evaluate("source", baseline),
        evaluate("normalized", normalized),
        evaluate("normalized_weighted", normalized, weighted=True),
    ]
    print(pd.DataFrame(results).to_csv(index=False, float_format="%.6f"), end="")


if __name__ == "__main__":
    main()
