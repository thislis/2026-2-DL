"""Export the validation-selected ordinal model, or a specific completed run."""

import argparse
from pathlib import Path

from music_popularity.fma.common import file_hash, load_json
from music_popularity.fma.stanine_inference import DATA, NEIGHBORS, STUDY, export_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--run", type=Path, help="Explicit trained run (default: selection.json)")
    parser.add_argument("--output", type=Path, help="New bundle directory (default: STUDY/bundle)")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--neighbors", type=Path, default=NEIGHBORS)
    args = parser.parse_args()
    run = args.run
    if run is None:
        selected = load_json(args.study / "selection.json")
        if (selected["variant"] not in ("audio", "neighbors") or selected["seed"] != 42
                or selected["run"] != f"s42-{selected['variant']}"):
            parser.error("Invalid representative run in selection.json")
        run = args.study / selected["run"]
        if (file_hash(run / "model.pt") != selected["model_sha256"][run.name]
                or file_hash(args.study / "label-spec.json") != selected["label_spec_sha256"]):
            parser.error("학습 가중치 또는 등급 명세가 대표 모델 선택 시점과 다릅니다.")
    print(export_bundle(run, args.output or args.study / "bundle", args.data, args.neighbors))


if __name__ == "__main__":
    main()
