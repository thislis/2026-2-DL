"""Run the predeclared FMA explanation study on the fitted full-data models."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pandas as pd

from music_popularity.fma.common import file_hash, load_json, write_json, new_directory
from music_popularity.fma.models.trees import tree_input
from music_popularity.fma.preprocessing.mel import log_mel, normalize_mel
from music_popularity.fma.training import ProcessedDataset, load_run
from music_popularity.fma.xai import explain


POLICY = Path("configs/fma/full-xai-policy.json")


def rank_key(seed, value):
    return hashlib.sha256(f"{seed}|{value}".encode("utf-8")).digest()


def select_population(manifest, predictions, split, policy):
    limits = manifest.loc[manifest.split == "training", "log_listens"].quantile(policy["listen_quantiles"]).to_numpy()
    frame = manifest.loc[manifest.split == split, ["track_id", "genre", "log_listens", "artist_id", "audio_hash"]].copy()
    if set(frame.track_id) != set(predictions.track_id):
        raise ValueError("Reference predictions must cover the official evaluation split.")
    frame = frame.merge(predictions[["track_id", "actual_log_listens", "predicted_log_listens"]], validate="one_to_one")
    if not np.allclose(frame.log_listens, frame.actual_log_listens, rtol=0, atol=1e-5):
        raise ValueError("Reference prediction labels differ from the manifest.")
    frame["listen_bin"] = np.searchsorted(limits, frame.log_listens, side="right") + 1
    frame["abs_error_log"] = (frame.log_listens - frame.predicted_log_listens).abs()
    seed = policy["selection_seed"]
    frame["ordering"] = frame.track_id.map(lambda tid: rank_key(seed, tid))
    frame = frame.sort_values(["ordering", "track_id"])
    groups = frame.groupby(["genre", "listen_bin"], sort=False)
    frame["round"] = groups.cumcount()
    frame["stratum_order"] = [rank_key(seed, f"{genre}|{q}") for genre, q in zip(frame.genre, frame.listen_bin)]
    frame = frame.sort_values(["round", "stratum_order", "track_id"]).head(policy["population_size"]).copy()
    extremes = frame.sort_values(["abs_error_log", "track_id"], ascending=[False, True]).head(policy["large_error_cases"])
    typical = frame[~frame.track_id.isin(extremes.track_id)].head(policy["stratified_cases"])
    frame["case"] = ""
    frame.loc[extremes.index, "case"] = "large_absolute_error"
    frame.loc[typical.index, "case"] = "stratified"
    return frame.drop(columns=["ordering", "stratum_order", "actual_log_listens"]), limits


def run_id(prefix, kind, seed):
    return f"{prefix}-{kind}-s{seed}"


def context(args, policy):
    base = Path("data/processed") / args.dataset
    manifest = pd.read_parquet(base / "manifest.parquet")
    ref = policy["reference_seed"]
    fusion = Path("runs") / run_id(args.prefix, "fusion", ref)
    pred_path = fusion / f"predictions-{args.split}.csv"
    frame, limits = select_population(manifest, pd.read_csv(pred_path), args.split, policy)
    families = ["lightgbm", "rf"]
    scores = {kind: load_json(Path("runs") / run_id(args.prefix, kind, ref) / "metrics-validation.json")["rmse_log"]
              for kind in families}
    family = min(families, key=scores.get)
    spec = {"split": args.split, "dataset": args.dataset, "run_prefix": args.prefix,
            "policy_sha256": file_hash(POLICY), "manifest_sha256": file_hash(base / "manifest.parquet"),
            "reference_predictions_sha256": file_hash(pred_path), "train_quantiles": limits.tolist(),
            "tree_validation_rmse_log": scores, "tree_family": family}
    out = Path(args.output) / args.split
    out.mkdir(parents=True, exist_ok=True)
    if (out / "selection.json").exists() and load_json(out / "selection.json") != spec:
        raise ValueError("Existing output belongs to different models, policy or data.")
    frame.to_csv(out / "population.csv", index=False)
    write_json(out / "selection.json", spec)
    return base, frame, spec, out


def get_background(data, policy):
    train = data.indices("training")
    rng = np.random.default_rng(policy["background_seed"])
    ix = rng.choice(train, size=min(len(train), policy["tree_background"]), replace=False)
    return {"x_num": data.numeric[ix], "genre_id": data.genres[ix], "n_genres": data.n_genres,
            "track_id": data.manifest.iloc[ix].track_id.to_numpy(), "feature_names": data.names,
            "feature_groups": data.schema["groups"]}


def model_for(args, kind, seed, data, device):
    name = run_id(args.prefix, kind, seed)
    model, config, metadata = load_run(name, device)
    if metadata["dataset_sha256"] != file_hash(data.path / "manifest.parquet") or metadata["seed"] != seed:
        raise ValueError(f"Incompatible checkpoint {name}")
    for resource, digest in metadata["resource_hashes"].items():
        if file_hash(data.path / resource) != digest:
            raise ValueError(f"Training input differs for {name}: {resource}")
    model_file = "model.joblib" if kind in ("rf", "lightgbm") else "model.pt"
    return model, config, file_hash(Path("runs") / name / model_file)


def tree_scores(args, data, tracks, bg, policy, kind, seed, out):
    import shap

    model, config, checksum = model_for(args, kind, seed, data, "cpu")
    dest = out / f"tree-s{seed}"
    if dest.exists():
        if load_json(dest / "summary.json")["model_sha256"] != checksum:
            raise ValueError("Cached tree explanations reference a different model.")
        return
    indices = data.manifest.reset_index().set_index("track_id").loc[tracks.track_id, "index"].to_numpy()
    x = tree_input(data.numeric[indices], data.genres[indices], data.n_genres, config["include_genre"])
    b = tree_input(bg["x_num"], bg["genre_id"], data.n_genres, config["include_genre"])
    masker = shap.maskers.Independent(b, max_samples=len(b))
    explainer = shap.TreeExplainer(model, data=masker, feature_perturbation="interventional", model_output="raw")
    result = explainer(x, check_additivity=False)
    raw = np.asarray(result.values, dtype=np.float64)
    # Preserve failed numerical checks per track when SHAP's batch check would raise.
    predicted = model.predict(x)
    base = np.broadcast_to(np.asarray(result.base_values).ravel(), (len(x),))
    deltas = raw.sum(axis=1) + base - predicted
    converged = np.isfinite(deltas) & (np.abs(deltas) <= np.maximum(1e-5, np.abs(predicted)*1e-5))
    values = np.column_stack([raw[:, :148], raw[:, 148:].sum(axis=1)])
    with new_directory(dest) as tmp:
        np.savez_compressed(tmp / "attributions.npz", track_id=tracks.track_id, values=values,
                            raw_values=raw, base_value=base, predicted=predicted, delta=deltas, converged=converged)
        labels = [*data.names, "genre"]
        signed = pd.DataFrame(values, columns=labels)
        signed.index = tracks.track_id.to_list()
        signed.index.name = "track_id"
        grouping = pd.Series(tracks.genre.to_numpy(), index=signed.index)
        accepted = signed.loc[converged]
        def importance(table, names):
            parts = [table.abs().mean().rename("all")]
            parts.extend(group.abs().mean().rename(genre) for genre, group in table.groupby(grouping))
            return pd.concat(parts, axis=1).rename_axis(names)
        importance(accepted, "feature").to_csv(tmp / "feature-importance.csv")
        signed_groups = pd.DataFrame({name: accepted.iloc[:, ix].sum(axis=1) for name,ix in bg["feature_groups"].items()})
        signed_groups["genre"] = accepted["genre"]
        importance(signed_groups, "group").to_csv(tmp / "group-importance.csv")
        pd.DataFrame({"track_id":tracks.track_id, "genre":tracks.genre, "delta":deltas,
                      "converged":converged}).to_csv(tmp / "diagnostics.csv", index=False)
        write_json(tmp / "summary.json", {"model":kind, "model_sha256":checksum, "seed":seed,
                   "background_ids":bg["track_id"].tolist(), "feature_names":labels,
                   "n":len(x), "converged":int(converged.sum()), "scope":"interventional raw log output"})
    print(f"TreeSHAP {kind} s{seed}: {int(converged.sum())}/{len(x)}", flush=True)


def neural_scores(args, data, tracks, bg, policy, seed, out):
    model, _, checksum = model_for(args, "fusion", seed, data, args.device)
    reference = seed == policy["reference_seed"]
    options = dict(seed=policy["permutation_seed"], max_background=policy["group_background"],
                   permutations=policy["permutations"], internal_batch_size=policy["internal_batch_size"],
                   mask_fractions=policy["mask_fractions"], random_repeats=policy["random_repeats"])
    silence = np.zeros(661500, dtype=np.float32)
    silence_mel = normalize_mel(log_mel(silence, data.preprocess), data.stats)
    positions = data.manifest.reset_index().set_index("track_id")["index"]
    for row in tracks.itertuples(index=False):
        dest = out / f"fusion-s{seed}" / str(row.track_id)
        if dest.exists():
            previous = load_json(dest / "explanations.json")
            if previous["model_sha256"] != checksum:
                raise ValueError("Cached explanations reference a different fusion model.")
            had_error = any(
                result["status"] != "completed"
                or any(check["status"] != "completed" for check in result.get("validation", {}).values())
                or bool(result.get("validation", {}).get("deletion", {}).get("baseline_errors"))
                for result in previous["results"].values()
            )
            if not had_error:
                continue
            dest.rename(dest.with_name(f"{dest.name}-failed-{time.time_ns()}"))
        ix = positions.loc[row.track_id]
        mel, mask = data.mel(ix)
        clip = SimpleNamespace(mel=mel, x_num=data.numeric[ix], genre_id=data.genres[ix],
                               valid_frame_mask=mask, baseline_mel=silence_mel)
        results = explain(model, "fusion", clip, bg, ["group-shap", "gradcam"], options)
        first_steps, next_steps = policy["ig_steps"]
        variants = [(base, steps) for base in policy["ig_baselines"] for steps in policy["ig_steps"]] if reference else [("silence",first_steps)]
        for baseline, steps in variants:
            key = f"ig-{baseline}-{steps}"
            results[key] = explain(model, "fusion", clip, bg, ["ig"],
                                   dict(options, baseline=baseline, ig_steps=steps, ig_max_steps=steps))["ig"]
        primary = results[f"ig-silence-{first_steps}"]
        if not primary.get("converged") and primary.get("status") == "completed":
            for steps in [next_steps, policy["ig_rescue_steps"]]:
                key = f"ig-silence-{steps}"
                if key not in results:
                    results[key] = explain(model, "fusion", clip, bg, ["ig"],
                                           dict(options, baseline="silence", ig_steps=steps, ig_max_steps=steps))["ig"]
                primary = results[key]
                if primary.get("converged"):
                    break
        primary_key = next(key for key, value in results.items() if value is primary)
        if reference:
            from music_popularity.fma.xai.validation import validate_audio
            for method, key in [("ig", primary_key), ("gradcam","gradcam")]:
                if results[key]["status"] == "completed":
                    params = dict(options, baseline="silence", ig_steps=primary.get("steps",64), ig_max_steps=policy["ig_rescue_steps"])
                    results[key]["validation"] = validate_audio(model, "fusion", clip, method, results[key], params)
        with new_directory(dest) as tmp:
            arrays = {"mask": mask}
            metadata = {}
            for key, result in results.items():
                metadata[key] = {k:v for k,v in result.items() if not isinstance(v,np.ndarray)}
                arrays.update({f"{key}_{k}":v for k,v in result.items()
                               if isinstance(v,np.ndarray) and k in ("values","raw_values","standard_error")})
            np.savez_compressed(tmp / "arrays.npz", **arrays)
            write_json(tmp / "explanations.json", {"model_sha256":checksum, "seed":seed, "track_id":row.track_id,
                       "pcm_sha256":row.audio_hash, "genre":row.genre, "case":row.case, "options":options,
                       "background_ids":bg["track_id"][:policy["group_background"]].tolist(),
                       "primary_ig":primary_key, "results":metadata})
        print(f"Fusion explanations s{seed} track {row.track_id}: {primary_key}, converged={primary.get('converged')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="fma-medium-v1")
    parser.add_argument("--prefix", default="fma-full-v1")
    parser.add_argument("--split", choices=["validation","test"], required=True)
    parser.add_argument("--output", default="runs/fma-full-v1/xai")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage", choices=["selection","tree","fusion","aggregate","all"], default="all")
    args = parser.parse_args()
    policy = load_json(POLICY)
    base, sample, spec, out = context(args, policy)
    if args.stage == "selection":
        return
    cases = sample[sample.case != ""]
    seeds = policy["model_seeds"]
    if args.split == "validation":
        cases = cases.head(policy["validation_cases"])
        sample = cases
        seeds = [policy["reference_seed"]]
    if args.stage in ("all", "tree", "fusion"):
        data = ProcessedDataset(base)
        bg = get_background(data, policy)
        if args.stage in ("all","tree"):
            for seed in seeds:
                tree_scores(args, data, sample if seed == policy["reference_seed"] else cases,
                            bg, policy, spec["tree_family"], seed, out)
        if args.stage in ("all","fusion"):
            for seed in seeds:
                neural_scores(args, data, cases, bg, policy, seed, out)
    if args.stage in ("all","aggregate"):
        from fma_full_xai_summary import aggregate
        summary = aggregate(out, cases, seeds, policy)
        if summary["status"] != "complete":
            raise RuntimeError(f"Explanation computation has exceptions. See {out / 'summary.json'}.")


if __name__ == "__main__":
    main()
