"""Isolated inference entry point. The GUI never installs or downloads models."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request


STEMS = ("vocals", "bass", "drums", "other")
RATE = 44100
MODEL_DIR = Path("runs/editing-models")

# Verify the exact checkpoints before passing them to upstream torch loaders.
MODELS = {
    "htdemucs": (
        "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th",
        "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4",
    ),
    "scnet": (
        "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/"
        "v1.0.17/model_scnet_masked_ep_111_sdr_9.8286.ckpt",
        "b4675b0269809de27172a050e8767a857077635eda1738db0874d63a79f2b6dd",
    ),
    "stemfx": (
        "https://huggingface.co/barry-mir/stemfx-bsfilm/resolve/"
        "89d0125497871e7fbf83b26ab266a81ab43b94b3/best_checkpoint.pt",
        "4a1a9879f8e4605679431733af92eb921090afc6ac7d6bffce51cdd6cb69e40f",
    ),
}


def model_path(name):
    return MODEL_DIR / MODELS[name][0].rsplit("/", 1)[1]


def verify(name, path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != MODELS[name][1]:
        raise ValueError(f"{name} 모델 파일의 SHA-256이 맞지 않습니다.")


def download(name):
    """Explicit setup only. Publish a fully verified model in a single rename."""
    destination = model_path(name)
    if destination.exists():
        verify(name, destination)
    else:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=MODEL_DIR) as folder:
            part = Path(folder) / destination.name
            with urllib.request.urlopen(MODELS[name][0], timeout=90) as response, part.open("wb") as output:
                shutil.copyfileobj(response, output)
            verify(name, part)
            part.replace(destination)
    print(f"{name} SHA-256 {MODELS[name][1]}")


def separate(name, path, mix, device):
    import torch

    if name == "scnet":
        from stemfx.separator import SCNetSeparator

        separator = SCNetSeparator(model_path=str(path), device=device)
        separator.config.inference.batch_size = 1
        return separator.separate(mix)

    from demucs.apply import apply_model
    from demucs.states import load_model

    package = torch.load(path, map_location="cpu", weights_only=False)
    model = load_model(package).eval()
    if model.samplerate != RATE or model.audio_channels != 2:
        raise ValueError("지원하지 않는 HTDemucs 입력 규격입니다.")
    mono = mix.mean(0)
    offset, scale = mono.mean(), mono.std()
    normalized = (mix - offset) / scale
    # Match the upstream normalization without per-file peak scaling on save.
    estimates = apply_model(model, normalized[None], device=device, shifts=0, split=True)[0]
    return dict(zip(model.sources, estimates * scale + offset, strict=True))


def run(name, device, folder):
    import numpy as np
    import torch

    path = model_path(name)
    verify(name, path)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("악기 분리 작업자의 CUDA를 사용할 수 없습니다. CPU를 선택하세요.")
    with np.load(folder / "input.npz", allow_pickle=False) as data, torch.no_grad():
        if name == "stemfx":
            import stemfx

            model = stemfx.load(checkpoint=str(path), device=device)
            source = {key: torch.from_numpy(data[key]) for key in STEMS}
            reference = {key: torch.from_numpy(data["ref_" + key]) for key in STEMS}
            chain = model.transfer(model.embed(source), model.embed(reference))
            (folder / "chain.json").write_text(json.dumps(chain, allow_nan=False), encoding="utf-8")
        else:
            result = separate(name, path, torch.from_numpy(data["mix"]), device)
            output = {key: result[key].detach().cpu().numpy() for key in STEMS}
            np.savez(folder / "stems.npz", **output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--download", action="store_true")
    action.add_argument("--job", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.download:
        download(args.model)
    else:
        run(args.model, args.device, args.job)


if __name__ == "__main__":
    main()
