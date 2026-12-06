"""Small artifact helpers shared by FMA components."""

import hashlib
import json
from pathlib import Path

from music_popularity.artifacts import artifact_path, load_config, new_directory


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"JSON으로 저장할 수 없는 값: {type(value)}")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False, default=json_default) + "\n", encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def object_hash(value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, default=json_default)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_keys(settings, allowed, context):
    unknown = set(settings) - set(allowed)
    if unknown:
        raise ValueError(f"{context}: 알 수 없는 설정 {sorted(unknown)}")
