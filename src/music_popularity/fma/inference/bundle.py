"""Export and verify self-contained, locally trusted model bundles.

Checksums detect accidental corruption; they do not authenticate an untrusted model.
Only configured local bundles are loaded. Never accept uploaded joblib/checkpoint files.
"""

from dataclasses import dataclass, field
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path, PurePosixPath
import platform
import shutil
from threading import RLock
from types import SimpleNamespace

import numpy as np

from music_popularity.artifacts import artifact_path, new_directory

SCHEMA_VERSION = 1
NEURAL_KINDS = {"ft", "cnn", "fusion"}
MODEL_KINDS = NEURAL_KINDS | {"rf", "lightgbm", "mean", "genre-mean"}
RESOURCE_FILES = ("model_config.json", "metadata.json", "preprocess.json", "stats.npz",
                  "feature_schema.json", "genre_vocab.json", "xai/background.npz",
                  "smoke_input.npz", "smoke_expected.json")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    with Path(path).open("rb") as source:
        return sha256(source.read()).hexdigest()


def json_value(value):
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(json_value(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


@dataclass
class Bundle:
    path: Path
    model: object
    kind: str
    metadata: dict
    preprocess: dict
    stats: dict
    genre_vocab: dict
    schema: dict
    background: dict
    device: str
    config: dict
    manifest: dict
    lock: object = field(default_factory=RLock, repr=False)

    @property
    def model_id(self):
        return self.manifest["model_id"]

    @property
    def model_hash(self):
        return self.manifest["files"][self.manifest["weights"]]

    @property
    def methods(self):
        return self.manifest["supported_methods"]


def _safe_resource(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
        raise ValueError(f"잘못된 bundle 파일 경로: {name}")
    candidate = (root / name).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise ValueError(f"bundle 밖의 파일은 읽을 수 없습니다: {name}")
    return candidate


def _verify(path):
    from ..xai import supported_methods
    root = Path(path)
    manifest = read_json(root / "bundle.json")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("지원하지 않는 bundle schema_version입니다.")
    if manifest.get("kind") not in MODEL_KINDS:
        raise ValueError("지원하지 않는 모델 종류입니다.")
    if (manifest.get("target") != "log1p_listens" or manifest.get("input_features") != 148
            or manifest.get("supported_methods") != supported_methods(manifest["kind"])):
        raise ValueError("bundle 타깃·특성 수·지원 설명 계약이 올바르지 않습니다.")
    expected_weights = "model.pt" if manifest["kind"] in NEURAL_KINDS else "model.joblib"
    if manifest.get("weights") != expected_weights:
        raise ValueError("모델 종류와 weights 파일이 일치하지 않습니다.")
    files = manifest.get("files", {})
    required = set(RESOURCE_FILES) | {expected_weights, "environment.json", "model_card.md"}
    missing = required - set(files)
    if missing:
        raise ValueError(f"bundle 필수 자원 누락: {sorted(missing)}")
    for name, expected in files.items():
        resource = _safe_resource(root, name)
        if not resource.is_file() or file_hash(resource) != expected:
            raise ValueError(f"bundle checksum 불일치: {name}")
    return manifest


def load_bundle(path, device="cpu"):
    """Validate every declared resource before deserializing a local model."""
    root = Path(path)
    manifest = _verify(root)
    config = read_json(root / "model_config.json")
    if config.get("kind") != manifest["kind"]:
        raise ValueError("model_config와 bundle 모델 종류가 다릅니다.")
    schema = read_json(root / "feature_schema.json")
    preprocess = read_json(root / "preprocess.json")
    from ..preprocessing.schema import feature_schema
    canonical_schema = feature_schema(preprocess)
    if (schema != canonical_schema
            or preprocess.get("feature_hash") != canonical_schema["hash"]
            or preprocess.get("schema_version") != 1):
        raise ValueError("bundle 특성 schema·순서·전처리 hash가 현재 T148 추출 규약과 다릅니다.")
    names = schema.get("names", [])
    if len(names) != 148 or len(set(names)) != 148:
        raise ValueError("이 bundle은 중복 없는 T148 특성 이름 148개가 필요합니다.")
    vocab = read_json(root / "genre_vocab.json")
    if (not vocab or vocab.get("UNK") != 0
            or any(type(value) is not int for value in vocab.values())
            or sorted(vocab.values()) != list(range(len(vocab)))):
        raise ValueError("장르 vocabulary ID는 0부터 연속이어야 합니다.")
    if int(config.get("n_genres", len(vocab))) != len(vocab):
        raise ValueError("모델 장르 수와 vocabulary가 다릅니다.")
    with np.load(root / "stats.npz", allow_pickle=False) as source:
        stats = {key: source[key].copy() for key in source.files}
    for key in ("numeric_median", "numeric_mean", "numeric_std"):
        if key not in stats or stats[key].shape != (148,) or not np.isfinite(stats[key]).all():
            raise ValueError(f"잘못된 전처리 통계: {key}")
    for key in ("mel_mean", "mel_std"):
        if key not in stats or stats[key].shape != (128,) or not np.isfinite(stats[key]).all():
            raise ValueError(f"잘못된 전처리 통계: {key}")
    if np.any(stats["numeric_std"] <= 0) or np.any(stats["mel_std"] <= 0):
        raise ValueError("표준편차는 양수여야 합니다.")
    with np.load(root / "xai/background.npz", allow_pickle=False) as source:
        background = {key: source[key].copy() for key in source.files}
    if (background.get("x_num", np.empty((0, 0))).ndim != 2
            or background["x_num"].shape[1] != 148 or not len(background["x_num"])):
        raise ValueError("설명 background의 T148 shape가 올바르지 않습니다.")
    if (background.get("genre_id", np.empty(0)).shape != (len(background["x_num"]),)
            or not np.issubdtype(background["genre_id"].dtype, np.integer)
            or not np.isfinite(background["x_num"]).all()
            or np.any(background["genre_id"] < 0) or np.any(background["genre_id"] >= len(vocab))):
        raise ValueError("설명 background의 값 또는 장르가 올바르지 않습니다.")
    background.update(n_genres=len(vocab), feature_names=names,
                      feature_groups=schema.get("groups", {}),
                      include_genre=config.get("include_genre", config.get("use_genre", True)))
    kind = manifest["kind"]
    if kind in NEURAL_KINDS:
        import torch
        from ..models import build_model
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA를 사용할 수 없습니다. device='cpu'로 다시 실행하세요.")
        model = build_model(config, len(vocab))
        state = torch.load(root / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(device).float().eval()
    else:
        import joblib
        model = joblib.load(root / "model.joblib")
        device = "cpu"
    return Bundle(root, model, kind, read_json(root / "metadata.json"),
                  preprocess, stats, vocab, schema,
                  background, device, config, manifest)


def validate_bundle(path, device="cpu"):
    from .service import predict_clip
    bundle = load_bundle(path, device)
    with np.load(bundle.path / "smoke_input.npz", allow_pickle=False) as source:
        clip = SimpleNamespace(**{key: source[key].copy() for key in source.files})
    clip.genre_id = int(clip.genre_id)
    clip.source_hash = clip.clip_hash = "bundle-smoke"
    clip.segment_start_sec = 0.0
    clip.valid_samples = int(bundle.preprocess.get("sample_rate", 22050) * 30)
    clip.genre = "bundle-smoke"
    clip.qa = {}
    result = predict_clip(bundle, clip)
    expected = read_json(bundle.path / "smoke_expected.json")["predicted_log_listens"]
    if not np.isclose(result["predicted_log_listens"], expected, atol=1e-5, rtol=1e-5):
        raise ValueError("bundle 재로딩 예측이 저장된 smoke 예측과 다릅니다.")
    return {"status": "passed", "model_id": bundle.model_id,
            "files_checked": len(bundle.manifest["files"]), "device": bundle.device,
            "smoke_predicted_log_listens": result["predicted_log_listens"]}


def export_bundle(run, output):
    """Copy a completed run; exported inference never reads the dataset directory."""
    from ..xai import supported_methods
    source = Path(run)
    if not source.is_dir():
        source = artifact_path("runs", str(run))
    metadata = read_json(source / "metadata.json")
    config = read_json(source / "model_config.json")
    kind = config["kind"]
    if kind not in MODEL_KINDS:
        raise ValueError(f"지원하지 않는 모델 종류: {kind}")
    weights = "model.pt" if kind in NEURAL_KINDS else "model.joblib"
    destination = Path(output)
    dataset_path = Path(metadata.get("dataset_path", "data/processed/" + metadata.get("dataset", "")))
    with new_directory(destination) as out:
        for name in (*RESOURCE_FILES, weights):
            original = source / name
            if not original.is_file() and name in {"preprocess.json", "stats.npz", "feature_schema.json", "genre_vocab.json"}:
                original = dataset_path / name
            if not original.is_file():
                raise ValueError(f"완료된 학습 산출물이 필요합니다: {original}")
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, target)
        environment = {"python": platform.python_version(), "platform": platform.platform(), "packages": {}}
        for package in ("numpy", "pandas", "scikit-learn", "torch", "librosa", "soundfile", "shap", "captum"):
            try:
                environment["packages"][package] = version(package)
            except PackageNotFoundError:
                pass
        if Path("uv.lock").exists():
            environment["uv_lock_sha256"] = file_hash("uv.lock")
        write_json(out / "environment.json", environment)
        card = ("# FMA 음악 청취 횟수 모델\n\n"
                f"모델: {source.name} ({kind})\n\n"
                "입력: 동일 30초 클립의 log-Mel, T148 음향 통계, 선택한 장르.\n\n"
                "출력은 수집 시점 FMA 관측 청취 횟수의 log1p 예측입니다. "
                "역변환값은 미래 재생수나 Spotify 인기 점수가 아닙니다. "
                "설명은 모델의 입력 반응이며 음악 수정의 인과 효과가 아닙니다.\n\n"
                "학습·평가 조건은 metadata.json을 확인하세요. 이 파일의 존재만으로 성능 검증을 뜻하지 않습니다.\n")
        if metadata.get("data_provenance", {}).get("source") == "synthetic":
            card = "# 합성 음원 개발 데모 — FMA 성능 결과가 아닙니다\n\n" + card
        (out / "model_card.md").write_text(card, encoding="utf-8")
        xai_config = source / "xai/config.json"
        if xai_config.is_file():
            shutil.copy2(xai_config, out / "xai/config.json")
        else:
            write_json(out / "xai/config.json", {"target": "predicted_log_listens", "ig_baseline": "silence"})
        hashes = {p.relative_to(out).as_posix(): file_hash(p) for p in out.rglob("*") if p.is_file()}
        write_json(out / "bundle.json", {"schema_version": SCHEMA_VERSION, "model_id": source.name,
                   "kind": kind, "weights": weights, "target": "log1p_listens", "input_features": 148,
                   "supported_methods": supported_methods(kind), "upload_supported": True, "files": hashes})
        validate_bundle(out)
    return destination
