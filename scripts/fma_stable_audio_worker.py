"""Run Stable Audio 3 Small-Music in its own Python environment, with local files only."""

import json
import math
import os
from pathlib import Path
import sys


def block_network(event, args):
    if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo"}:
        raise PermissionError("Stable Audio 워커에서는 네트워크를 사용하지 않습니다.")


def generate(job):
    import numpy as np
    import torch
    from stable_audio_3 import StableAudioModel
    from stable_audio_3.loading_utils import load_diffusion_cond

    root = Path(job["root"])
    config = json.loads((root / "model_config.json").read_text(encoding="utf-8"))
    if config["sample_rate"] != 44100:
        raise ValueError("44.1 kHz Small-Music 모델을 지정하세요.")
    # The upstream registry resolves via Hugging Face. Load both components by path.
    encoders = [item["config"] for item in config["model"]["conditioning"]["configs"]
                if item["type"] == "t5gemma"]
    if len(encoders) != 1:
        raise ValueError("Small-Music의 T5Gemma 설정을 확인하세요.")
    encoders[0].update(model_path=str(root / "t5gemma"), repo_id=None, subfolder=None)
    device = job["device"]
    model = load_diffusion_cond(config, str(root / "model.safetensors"),
                                device=device, model_half=False)
    model.use_lora = False
    model.lora_names = []
    engine = StableAudioModel(model, config, device, model_half=False)
    drums = np.load("drums.npy", allow_pickle=False)
    # The upstream duration crop uses int(seconds * rate), which can lose one frame.
    duration = math.nextafter(len(drums) / 44100, math.inf)
    with torch.inference_mode():
        result = engine.generate(
            prompt=job["prompt"], seed=job["seed"], steps=job["steps"], duration=duration,
            inpaint_audio=(44100, torch.from_numpy(drums.T.copy())),
            inpaint_mask_start_seconds=job["start"], inpaint_mask_end_seconds=job["end"],
        )
    if result.shape != (1, 2, len(drums)):
        raise ValueError("생성한 드럼의 길이 또는 채널 수가 일치하지 않습니다.")
    np.save("generated.npy", result[0].float().cpu().numpy().T, allow_pickle=False)


if __name__ == "__main__":
    sys.addaudithook(block_network)
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(name, None)
    os.environ.update(HF_HOME=str(Path.cwd() / "hf"), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_HUB_DISABLE_TELEMETRY="1")
    generate(json.load(sys.stdin.buffer))
