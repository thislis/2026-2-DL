"""Predict one audio file with a portable FMA stanine bundle."""

import argparse
import json
from pathlib import Path

from music_popularity.fma.inference.export import export_report
from music_popularity.fma.stanine_inference import (
    DEFAULT_BUNDLE, METHODS, explain_clip, load_bundle, predict_clip, prepare_clip,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--genre", default="unknown")
    parser.add_argument("--segment-start", type=float, help="Clip start in seconds (default: centered)")
    parser.add_argument("--artist-id", type=int, help="Known FMA artist to exclude from similar tracks")
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--output", type=Path, help="New directory for results and explanation arrays")
    args = parser.parse_args()
    if args.methods and args.output is None:
        parser.error("--methods needs --output for the explanation arrays")
    bundle = load_bundle(args.bundle, args.device)
    if args.genre != "unknown" and args.genre not in bundle.genre_vocab:
        parser.error(f"Choose a known genre or unknown: {', '.join(bundle.genre_vocab)}")
    clip = prepare_clip(args.audio, bundle, args.segment_start, args.genre)
    prediction = predict_clip(bundle, clip, artist_id=args.artist_id)
    explanations = explain_clip(bundle, clip, args.methods, artist_id=args.artist_id) if args.methods else None
    if args.output:
        export_report(prediction, explanations, args.output)
    print(json.dumps(prediction, ensure_ascii=False, indent=2, allow_nan=False))
    if explanations is not None and explanations["status"] != "completed":
        raise SystemExit(f"Explanation status: {explanations['status']}. See {args.output}")


if __name__ == "__main__":
    main()
