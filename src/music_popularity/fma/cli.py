"""Lazy CLI: --help and the existing PoC do not require torch or Streamlit."""

import argparse
import json
from pathlib import Path


def _parser():
    parser = argparse.ArgumentParser(prog="music_popularity fma", description="FMA 음악 예측·설명")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("download", help="공식 FMA 배포본 다운로드·체크섬 검증·압축 해제")
    p.add_argument("--destination", type=Path, default=Path("data/raw/fma"))
    p.add_argument("--archives", nargs="+", choices=["metadata", "medium"], default=["metadata", "medium"])
    p.add_argument("--no-extract", action="store_true")
    p = sub.add_parser("download-status", help="현재 로컬 다운로드·압축 해제 상태 확인")
    p.add_argument("--destination", type=Path, default=Path("data/raw/fma"))
    for name in ("prepare", "extract"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--dataset", required=True)
        if name == "extract":
            p.add_argument("--workers", type=int, default=1, help="특성 추출 thread 수 (기본 1)")
    p = sub.add_parser("train")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--init-ft-run")
    p.add_argument("--init-cnn-run")
    p = sub.add_parser("blend", help="validation으로 FT/CNN 예측 결합 가중치 선택")
    p.add_argument("--ft-run", required=True)
    p.add_argument("--cnn-run", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--device", default="cpu")
    p = sub.add_parser("evaluate")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--run")
    group.add_argument("--runs", nargs="+")
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--device", default="cpu")
    p.add_argument("--bootstrap-repeats", type=int, default=1000)
    p.add_argument("--output", type=Path)
    p = sub.add_parser("export")
    p.add_argument("--run", required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("validate-bundle")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p = sub.add_parser("predict")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--genre", default="unknown")
    p.add_argument("--segment-start", type=float)
    p.add_argument("--device", default="cpu")
    p.add_argument("--methods", nargs="+", choices=["tree-shap", "group-shap", "gradcam", "ig"], default=[])
    p.add_argument("--xai-config", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("explain")
    p.add_argument("--run", required=True)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--methods", nargs="+", required=True, choices=["tree-shap", "group-shap", "gradcam", "ig"])
    p.add_argument("--validate", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path)
    p = sub.add_parser("demo", help="생성한 합성 음원으로 검증용 RF bundle 만들기 (실제 FMA 성능 아님)")
    p.add_argument("--dataset", default="fma-demo-v1")
    p.add_argument("--run", default="fma-demo-rf")
    return parser


def _predict(args):
    from .common import load_config, new_directory, write_json
    from .inference.bundle import load_bundle
    from .inference.service import prepare_clip, predict_clip, explain_clip
    from .inference.export import export_report
    bundle = load_bundle(args["bundle"], args["device"])
    if set(args["methods"]) - set(bundle.methods):
        raise ValueError(f"지원하지 않는 설명입니다. 지원 목록: {bundle.methods}")
    if args["output"].exists():
        raise FileExistsError("결과 경로가 이미 있습니다. 새로운 --output 경로를 지정하세요.")
    options = load_config(args["xai_config"]) if args["xai_config"] else {}
    clip = prepare_clip(args["audio"], bundle, args["segment_start"], args["genre"])
    prediction = predict_clip(bundle, clip)
    explanations = explain_clip(bundle, clip, args["methods"], options) if args["methods"] else None
    export_report(prediction, explanations, output=args["output"])
    write_json(args["output"] / "request.json", {"audio": str(args["audio"]), "genre": args["genre"], "segment_start": args["segment_start"], "methods": args["methods"]})
    print(f"예측 log-listens: {prediction['predicted_log_listens']:.6f} · {args['output']}")


def _explain(args):
    import numpy as np
    import pandas as pd
    from .common import artifact_path, file_hash, load_config, load_json, new_directory, write_json
    from .inference.bundle import export_bundle, load_bundle
    from .inference.service import prepare_clip, predict_clip, explain_clip
    from .inference.export import export_report
    options = load_config(args["config"])
    options["validate"] = args["validate"]
    limit = int(options.pop("max_tracks", 12))
    if limit < 1:
        raise ValueError("max_tracks는 양수여야 합니다.")
    run_path = artifact_path("runs", args["run"])
    bundle_path = run_path / "bundle"
    if not bundle_path.exists():
        export_bundle(args["run"], bundle_path)
    bundle = load_bundle(bundle_path, args["device"])
    dataset_path = Path(bundle.metadata["dataset_path"])
    if file_hash(dataset_path / "manifest.parquet") != bundle.metadata["dataset_sha256"]:
        raise ValueError("학습 후 manifest가 변경되어 설명을 생성할 수 없습니다.")
    for name, checksum in bundle.metadata.get("resource_hashes", {}).items():
        if file_hash(dataset_path / name) != checksum:
            raise ValueError(f"학습 후 전처리 자원이 변경되었습니다: {name}")
    frame = pd.read_parquet(dataset_path / "manifest.parquet")
    selected = frame[frame.split == args["split"]].copy()
    if selected.empty:
        raise ValueError("설명할 분할에 곡이 없습니다.")
    # Seeded round-robin sampling covers genres without selecting attractive maps.
    seed = int(options.get("seed", 42))
    selected = selected.sample(frac=1, random_state=seed)
    selected["genre_rank"] = selected.groupby("genre").cumcount()
    selected = selected.sort_values(["genre_rank", "genre"]).head(limit)
    destination = args["output"] or run_path / f"explanations-{args['split']}"
    records = []
    aggregate_inputs = []
    with new_directory(destination) as out:
        for row in selected.itertuples(index=False):
            clip = prepare_clip(row.audio_path, bundle, 0, row.genre)
            if clip.clip_hash != row.audio_hash or clip.source_hash != row.source_hash:
                raise ValueError(f"학습 데이터와 설명 음원 hash가 다릅니다: {row.track_id}")
            prediction = predict_clip(bundle, clip)
            result = explain_clip(bundle, clip, args["methods"], options)
            aggregate_inputs.append({"track_id": int(row.track_id), "genre": row.genre, "result": result})
            report = out / str(row.track_id)
            export_report(prediction, result, output=report)
            records.append({"track_id": int(row.track_id), "clip_hash": clip.clip_hash,
                            "methods": {m: r["status"] for m, r in result["methods"].items()}})
        write_json(out / "explanation_manifest.json", {"split": args["split"], "seed": seed,
                   "selection": "seeded_genre_round_robin", "model_hash": bundle.model_hash,
                   "options": options, "tracks": records})
        from .xai.aggregate import aggregate
        summary = aggregate(aggregate_inputs, bundle.schema)
        for name, table in summary["tables"].items():
            table.to_csv(out / f"{name}.csv", index=False)
        write_json(out / "aggregation.json", summary["metadata"])
    print(destination)


def main(argv=None):
    parser = _parser()
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "download":
            from .data.download import download
            result = download(destination=args["destination"], archives=args["archives"], extract=not args["no_extract"])
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif command == "download-status":
            from .common import load_json
            from .data.download import ARCHIVES
            result = {}
            for name, spec in ARCHIVES.items():
                directory = args["destination"]
                marker = directory / (spec["filename"] + ".complete.json")
                state_path = directory / (spec["filename"] + ".download.json")
                partial = directory / (spec["filename"] + ".part")
                archive = directory / spec["filename"]
                state = load_json(state_path) if state_path.exists() else {}
                done = load_json(marker) if marker.exists() else None
                size = partial.stat().st_size if partial.exists() else (archive.stat().st_size if archive.exists() else 0)
                total = state.get("total_bytes")
                result[name] = {"status": "complete" if done else ("partial_or_extracting" if size else "not_started"),
                                "downloaded_bytes": size, "total_bytes": total,
                                "percent": round(100 * size / total, 2) if total else None,
                                "sha256": done.get("sha256") if done else None}
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif command == "prepare":
            from .data.manifest import prepare
            prepare(**args)
        elif command == "extract":
            from .data.extract import extract
            extract(**args)
        elif command == "train":
            from .common import artifact_path
            if not (artifact_path("data/processed", args["dataset"]) / "features-complete.json").exists():
                raise ValueError("extract 단계가 완료되지 않았습니다.")
            from .training import train
            train(**args)
        elif command == "evaluate":
            from .evaluation import evaluate
            evaluate(**args)
        elif command == "blend":
            from .training import blend
            blend(**args)
        elif command == "export":
            from .inference.bundle import export_bundle
            print(export_bundle(**args))
        elif command == "validate-bundle":
            from .inference.bundle import validate_bundle
            print(json.dumps(validate_bundle(args["bundle"], args["device"]), ensure_ascii=False))
        elif command == "predict":
            _predict(args)
        elif command == "explain":
            _explain(args)
        elif command == "demo":
            from .demo import demo
            demo(**args)
    except ImportError as exc:
        parser.exit(1, f"선택 의존성이 필요합니다: uv sync --extra fma --extra gui\n{exc}\n")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"오류: {exc}\n")
