"""Recreate an exported FMA comparison for the editor or blind listening app."""

import argparse
import json
from pathlib import Path

from music_popularity.fma.common import new_directory, write_json
from music_popularity.fma.editing.replay import replay
from music_popularity.fma.editing.stems import PART_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New folder for one song")
    parser.add_argument("--stem", action="append", default=[], metavar="NAME=PATH")
    args = parser.parse_args()
    try:
        files = {}
        for pair in args.stem:
            name, path = pair.split("=", 1)
            if name not in PART_NAMES or name == "mix" or name in files:
                raise ValueError("스템 이름이나 중복을 확인하세요.")
            files[name] = Path(path).read_bytes()
        report = json.loads(args.report.read_text(encoding="utf-8-sig"))
        raw, matched = replay(args.source, report, files=files)
        with new_directory(args.output) as out:
            write_json(out / "comparison.json", report)
            for name, native, adjusted in zip(("original", "A", "B"), raw, matched):
                (out / f"{name}.wav").write_bytes(adjusted.wav())
                (out / f"native-{name}.wav").write_bytes(native.wav())
        print(f"Verified {len(raw)} versions in {args.output}")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, ZeroDivisionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
