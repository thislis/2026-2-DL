"""An explicitly synthetic integration fixture, never a popularity benchmark."""

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from .common import artifact_path, new_directory


def create_fixture(destination, count=12):
    destination = Path(destination)
    with new_directory(destination) as out:
        (out / "metadata").mkdir()
        (out / "audio/000").mkdir(parents=True)
        columns = pd.MultiIndex.from_tuples([("set", "subset"), ("set", "split"), ("track", "listens"),
                                            ("track", "genre_top"), ("artist", "id"), ("album", "id"), ("track", "license")])
        rows = []
        t = np.arange(661500, dtype=np.float64) / 22050
        for i in range(count):
            frequency = 110 + 37 * i
            amplitude = 0.04 + 0.008 * i
            rng = np.random.default_rng(i)
            wave = amplitude * (np.sin(2 * np.pi * frequency * t) + 0.3 * np.sin(2 * np.pi * frequency * 2 * t))
            wave *= 0.8 + 0.2 * np.sin(2 * np.pi * (0.8 + i / 10) * t)
            wave += rng.normal(0, 0.0001, len(t))
            sf.write(out / "audio/000" / f"{i+1:06d}.wav", wave.astype(np.float32), 22050, subtype="FLOAT")
            split = "training" if i < count - 4 else ("validation" if i < count - 2 else "test")
            rows.append(["small" if i % 2 == 0 else "medium", split, (i + 1) * 100,
                         "SyntheticA" if i % 2 == 0 else "SyntheticB", i + 1, i + 1, "synthetic-generated"])
        pd.DataFrame(rows, index=pd.Index(range(1, count + 1), name="track_id"), columns=columns).to_csv(out / "metadata/tracks.csv")
    return destination


def demo(dataset="fma-demo-v1", run="fma-demo-rf"):
    from .data.manifest import prepare
    from .data.extract import extract
    from .training import train
    from .inference.bundle import export_bundle
    if artifact_path("data/processed", dataset).exists() or artifact_path("runs", run).exists():
        raise FileExistsError("데모 데이터셋 또는 run이 이미 있습니다. 새로운 --dataset/--run ID를 지정하세요.")
    raw = artifact_path("data/raw", dataset)
    create_fixture(raw)
    data_config = raw / "data.toml"
    data_config.write_text(f'metadata_dir = "{(raw / "metadata").as_posix()}"\naudio_dir = "{(raw / "audio").as_posix()}"\nrequire_official_features = false\nsource = "synthetic"\n', encoding="utf-8")
    feature_config = raw / "features.toml"
    feature_config.write_text("", encoding="utf-8")
    print("합성 음원 통합 검증용 데모입니다. 실제 FMA 인기도 성능을 측정하지 않습니다.")
    prepare(data_config, dataset)
    extract(dataset, feature_config)
    train({"kind": "rf", "n_estimators": 32, "max_depth": 4, "min_samples_leaf": 1,
           "training": {"background_size": 8}}, dataset, run)
    destination = export_bundle(run, artifact_path("runs", run) / "bundle")
    print(f"검증용 bundle: {destination}\nGUI registry에 이 경로를 추가하세요.")
