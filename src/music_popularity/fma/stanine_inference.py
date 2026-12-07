"""Portable inference for the FMA Rankit/stanine ordinal models."""

from dataclasses import dataclass, replace
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch

from music_popularity.artifacts import new_directory
from .common import file_hash, load_json, object_hash, write_json
from .inference.bundle import Bundle, json_value
from .inference.service import explanation_key, prepare_clip
from .preprocessing.schema import feature_schema
from .similar_model import STAT_COLUMNS
from .similar_tracks import SimilarTrackIndex, catalogue_identity, retrieval_settings, verify_neighbor_protocol
from .stanine import decode_logits, load_stanine
from .xai import explain, supported_methods
from .xai.common import tensors


STUDY = Path("runs/fma-stanine-rankit")
DEFAULT_BUNDLE = Path("models/fma/stanine-s42-audio")
DATA = Path("data/processed/fma-medium-v1")
NEIGHBORS = Path("runs/fma-similar-tracks/neighbors")
PREPROCESSING = ("preprocess.json", "stats.npz", "feature_schema.json", "genre_vocab.json")
METHODS = supported_methods("fusion")


@dataclass
class StanineBundle(Bundle):
    catalogue: SimilarTrackIndex | None = None
    identities: pd.DataFrame | None = None


def _arrays(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def _save_catalogue(path, data):
    rows = data.manifest.split.eq("training") & data.manifest.artist_id.gt(0)
    refs = data.manifest.loc[rows]
    np.savez_compressed(
        path, track_id=refs.track_id.to_numpy(dtype=np.int64),
        artist_id=refs.artist_id.to_numpy(dtype=np.int64), listens=refs.listens.to_numpy(),
        source_hash=refs.source_hash.to_numpy(dtype="S64"), audio_hash=refs.audio_hash.to_numpy(dtype="S64"),
        genre_id=data.genres[rows], numeric=data.numeric[rows],
    )


def _load_catalogue(path):
    arrays = _arrays(path)
    meta = pd.DataFrame({name: arrays[name] for name in ("track_id", "artist_id", "listens")})
    for name in ("source_hash", "audio_hash"):
        meta[name] = arrays[name].astype(str)
    index = SimilarTrackIndex(meta.assign(split="training"), arrays["numeric"], arrays["genre_id"])
    return index, meta[["track_id", "artist_id", "source_hash", "audio_hash"]]


def export_bundle(run, output, data_dir=DATA, neighbor_dir=NEIGHBORS):
    """Package weights, training preprocessing and (for B) the training-only reference catalogue."""
    from .training import ProcessedDataset

    run, output, data_dir = Path(run), Path(output), Path(data_dir)
    config = load_json(run / "config.json")
    labels = load_json(run.parent / "label-spec.json")
    if config["dataset_sha256"] != file_hash(data_dir / "manifest.parquet"):
        raise ValueError("Training and export datasets differ")
    if (labels["dataset_sha256"] != config["dataset_sha256"] or labels["cutoffs"] != config["cutoffs"]
            or config["label_spec_sha256"] != object_hash(labels)
            or labels["equal_at_cutoff"] != "upper"):
        raise ValueError("The model and training label specification differ")
    for name in PREPROCESSING:
        if file_hash(data_dir / name) != config["preprocessing_sha256"][name]:
            raise ValueError(f"Training preprocessing changed: {name}")
    if output.exists():
        existing = load_bundle(output)
        sources = {"model.pt": run / "model.pt", "config.json": run / "config.json",
                   "label-spec.json": run.parent / "label-spec.json"}
        if (existing.model_id != run.name
                or any(existing.manifest["files"][name] != file_hash(path) for name, path in sources.items())
                or any(existing.manifest["files"][name] != config["preprocessing_sha256"][name]
                       for name in PREPROCESSING)):
            raise FileExistsError(f"다른 모델을 담은 번들이 이미 있습니다: {output}")
        return output

    data = ProcessedDataset(data_dir)
    train = data.indices("training")
    rng = np.random.default_rng(config["seed"])
    rows = rng.choice(train, size=min(200, len(train)), replace=False)
    background = {"track_id": data.manifest.iloc[rows].track_id.to_numpy(),
                  "x_num": data.numeric[rows], "genre_id": data.genres[rows]}
    with new_directory(output) as out:
        for name in PREPROCESSING:
            shutil.copy2(data_dir / name, out / name)
        for name in ("model.pt", "config.json"):
            shutil.copy2(run / name, out / name)
        shutil.copy2(run.parent / "label-spec.json", out / "label-spec.json")
        if config["variant"] == "neighbors":
            protocol = verify_neighbor_protocol(data_dir, neighbor_dir)
            if (protocol["protocol_hash"] != config["reference_protocol_hash"]
                    or protocol["feature_hash"] != config["neighbor_features_sha256"]):
                raise ValueError("Neighbor catalogue and training run differ")
            features = pd.read_parquet(Path(neighbor_dir) / "features.parquet").set_index("track_id")
            samples = features.loc[background["track_id"], list(STAT_COLUMNS)]
            background["x_num"] = np.column_stack((background["x_num"], samples)).astype(np.float32)
            _save_catalogue(out / "catalogue.npz", data)
            write_json(out / "neighbor-protocol.json", protocol)
        np.savez_compressed(out / "background.npz", **background)
        hashes = {p.name: file_hash(p) for p in out.iterdir()}
        write_json(out / "bundle.json", {"schema_version": 1, "kind": "stanine",
                   "target": "stanine_grade", "variant": config["variant"], "model_id": run.name,
                   "weights": "model.pt", "supported_methods": METHODS, "files": hashes})
        load_bundle(out)
    return output


def load_bundle(path, device="cpu"):
    path = Path(path)
    manifest = load_json(path / "bundle.json")
    if (manifest.get("schema_version") != 1 or manifest.get("kind") != "stanine"
            or manifest.get("target") != "stanine_grade" or manifest.get("weights") != "model.pt"
            or manifest.get("variant") not in ("audio", "neighbors") or manifest.get("supported_methods") != METHODS):
        raise ValueError("지원하지 않는 스테나인 번들입니다.")
    required = {*PREPROCESSING, "model.pt", "config.json", "label-spec.json", "background.npz"}
    with_neighbors = manifest["variant"] == "neighbors"
    if with_neighbors:
        required.update(("catalogue.npz", "neighbor-protocol.json"))
    files = manifest["files"]
    if set(files) != required:
        raise ValueError("스테나인 번들의 파일 구성이 올바르지 않습니다.")
    for name in required:
        if file_hash(path / name) != files[name]:
            raise ValueError(f"번들 체크섬 불일치: {name}")

    model, config = load_stanine(path, device)
    labels = load_json(path / "label-spec.json")
    cutoffs = np.asarray(labels["cutoffs"])
    if (config["variant"] != manifest["variant"] or config["cutoffs"] != labels["cutoffs"]
            or config["label_spec_sha256"] != object_hash(labels)
            or config["dataset_sha256"] != labels["dataset_sha256"] or labels["equal_at_cutoff"] != "upper"
            or cutoffs.shape != (8,) or not np.issubdtype(cutoffs.dtype, np.integer)
            or not np.all(np.diff(cutoffs) > 0) or cutoffs[0] <= 0):
        raise ValueError("번들의 모델과 등급 명세가 일치하지 않습니다.")
    vocab = load_json(path / "genre_vocab.json")
    preprocess = load_json(path / "preprocess.json")
    schema = load_json(path / "feature_schema.json")
    if (schema != feature_schema(preprocess) or len(vocab) != config["n_genres"]
            or vocab.get("UNK") != 0 or sorted(vocab.values()) != list(range(len(vocab)))):
        raise ValueError("번들의 T148 전처리 또는 장르 사전이 모델과 일치하지 않습니다.")
    background = _arrays(path / "background.npz")
    groups = dict(schema["groups"])
    if with_neighbors:
        protocol = load_json(path / "neighbor-protocol.json")
        if (protocol["settings"] != retrieval_settings()
                or protocol["protocol_hash"] != config["reference_protocol_hash"]
                or protocol["feature_hash"] != config["neighbor_features_sha256"]):
            raise ValueError("이웃 검색 규칙이 학습 시점과 다릅니다.")
        groups["similar_tracks"] = list(range(148, 148 + len(STAT_COLUMNS)))
    width = sum(len(indices) for indices in groups.values())
    if (background["x_num"].shape != (len(background["genre_id"]), width)
            or not len(background["genre_id"]) or not np.isfinite(background["x_num"]).all()):
        raise ValueError("잘못된 스테나인 설명 배경 표본입니다.")
    background["feature_groups"] = groups
    index, identities = _load_catalogue(path / "catalogue.npz") if with_neighbors else (None, None)
    return StanineBundle(path=path, model=model.eval(), kind="stanine", metadata=labels,
                         preprocess=preprocess, stats=_arrays(path / "stats.npz"), genre_vocab=vocab,
                         schema=schema, background=background, device=device, config=config, manifest=manifest,
                         catalogue=index, identities=identities)


def _references(bundle, clip, artist_id):
    if artist_id is not None and (isinstance(artist_id, bool) or int(artist_id) != artist_id or artist_id <= 0):
        raise ValueError("FMA 아티스트 ID는 양의 정수여야 합니다.")
    if bundle.catalogue is None:
        return None
    track_id, artist_id = catalogue_identity(bundle.identities, clip, artist_id)
    row = bundle.catalogue.query(clip.x_num, clip.genre_id, artist_id, track_id).iloc[0]
    return {"catalogue_track_id": track_id, "excluded_artist_id": artist_id, "trimmed_mean": float(row.trimmed_mean),
            "p90": float(row.p90), "n_neighbors": int(row.n_neighbors), "fallback": bool(row.fallback),
            "neighbor_ids": row.neighbor_ids}


def predict_clip(bundle, clip, artist_id=None):
    neighbors = _references(bundle, clip, artist_id)
    with bundle.lock, torch.inference_mode():
        mel, numeric, genre, mask = tensors(bundle.model, clip)
        stats = None if neighbors is None else numeric.new_tensor([[neighbors[key] for key in STAT_COLUMNS]])
        score = bundle.model.score(mel, numeric, genre, mask, stats)
        logits = bundle.model.logits_from_score(score)
        grades, probabilities = decode_logits(logits)
        if not torch.isfinite(logits).all():
            raise ValueError("모델이 유한하지 않은 등급 로짓을 반환했습니다.")
        grade = int(grades.item())
        expected = float(1 + logits.sigmoid().sum())
    cutoffs = bundle.config["cutoffs"]
    return {"target": "stanine_grade", "model_id": bundle.model_id, "model_hash": bundle.model_hash,
            "variant": bundle.config["variant"], "predicted_grade": grade, "score": float(score.item()),
            "expected_grade": expected, "probabilities": probabilities[0].cpu().tolist(),
            "grade_count_min": int(cutoffs[grade - 2]) if grade > 1 else 0,
            "grade_count_max": int(cutoffs[grade - 1] - 1) if grade < 9 else None,
            "neighbors": neighbors, "genre": clip.genre, "genre_id": int(clip.genre_id),
            "source_hash": clip.source_hash, "clip_hash": clip.clip_hash, "segment_start_sec": clip.segment_start_sec,
            "qa": json_value(clip.qa)}


class _ExpectedGrade(torch.nn.Module):
    """Present the same ordinal forward as a scalar for the existing fusion explainers."""

    def __init__(self, model):
        super().__init__()
        self.ordinal = model

    @property
    def audio_encoder(self):
        return self.ordinal.audio_encoder

    @property
    def gradcam_layer(self):
        return self.audio_encoder.gradcam_layer

    def forward_from_embeddings(self, embedding, numeric, genre):
        neighbors = numeric[:, 148:] if numeric.shape[1] > 148 else None
        score = self.ordinal.score_from_embeddings(embedding, numeric[:, :148], genre, neighbors)
        return 1 + self.ordinal.logits_from_score(score).sigmoid().sum(dim=-1)

    def forward(self, mel, numeric, genre, mask):
        return self.forward_from_embeddings(self.audio_encoder(mel, mask), numeric, genre)


def explain_clip(bundle, clip, methods, options=None, artist_id=None):
    options = dict(options or {})
    methods = [methods] if isinstance(methods, str) else list(dict.fromkeys(methods))
    if set(methods) - set(bundle.methods):
        raise ValueError(f"지원하는 설명 기법: {bundle.methods}")
    neighbors = _references(bundle, clip, artist_id)
    if neighbors is not None:
        numeric = np.append(clip.x_num, [neighbors[name] for name in STAT_COLUMNS]).astype(np.float32)
        clip = replace(clip, x_num=numeric)
    with bundle.lock:
        results = explain(_ExpectedGrade(bundle.model).eval(), "fusion", clip, bundle.background, methods, options)
    for method, result in results.items():
        result["target"] = "expected_grade"
        if result["status"] == "completed":
            if method == "gradcam":
                result["target_unit"] = "expected_grade"
            else:
                result["unit"] = "expected_grade"
            if "validation" in result and "unit" in result["validation"].get("deletion", {}):
                result["validation"]["deletion"]["unit"] = "expected_grade"
    count = sum(r["status"] == "completed" for r in results.values())
    return {"model_id": bundle.model_id, "model_hash": bundle.model_hash, "model_kind": "stanine",
            "status": "completed" if count == len(results) else "partial" if count else "failed",
            "clip_hash": clip.clip_hash, "target": "expected_grade", "methods": results, "options": options,
            "cache_key": explanation_key(bundle, clip, methods, {**options, "neighbors": neighbors}),
            "scope": "Mel 설명은 음향 통계·장르·유사곡 입력 고정, 그룹 SHAP은 오디오와 유사곡 검색 결과 고정"}
