"""Run one ACE-Step 1.5 Turbo Cover in the user's separate, local environment."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import threading
import time


def _offline(event, _args):
    if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo"}:
        raise PermissionError("ACE-Step 워커에서 네트워크 연결을 사용할 수 없습니다.")


def _watch_cancel():
    while True:
        if Path("cancel").exists():
            os._exit(2)
        time.sleep(.1)


def _run(job):
    import numpy as np

    root = Path(job["root"])
    sys.path.insert(0, str(root))
    from acestep.constants import TASK_INSTRUCTIONS
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music

    class LocalHandler(AceStepHandler):
        # Upstream otherwise downloads a default LM that cover never uses, and
        # may overwrite Python files inside a user-supplied checkpoint.
        def _ensure_models_present(self, *, checkpoint_path, config_path, **kwargs):
            if Path(checkpoint_path) != root / "checkpoints" or config_path != job["model"]:
                raise ValueError("모델 경로를 확인하세요.")
            return None

        def _sync_model_code_if_needed(self, config_path, checkpoint_path):
            pass

    handler = LocalHandler()
    _, initialized = handler.initialize_service(
        project_root=str(root), config_path=job["model"], device=job["device"],
        use_flash_attention=False, compile_model=False, offload_to_cpu=job["device"] != "cpu",
    )
    if not initialized:
        raise RuntimeError("모델 초기화 실패")
    if job["device"] == "cuda" and not str(handler.device).startswith("cuda"):
        raise RuntimeError("CUDA 사용 불가")

    params = GenerationParams(
        task_type="cover", instruction=TASK_INSTRUCTIONS["cover"],
        src_audio=str(Path("source.wav").resolve()),
        reference_audio=str(Path("reference.wav").resolve()) if job["reference"] else None,
        caption=job["prompt"], instrumental=job["instrumental"],
        lyrics="[Instrumental]" if job["instrumental"] else "",
        audio_cover_strength=job["audio_cover_strength"], bpm=job["bpm"], keyscale=job["keyscale"],
        seed=job["seed"], inference_steps=job["steps"], thinking=False,
        use_cot_caption=False, use_cot_language=False, use_cot_metas=False, enable_normalization=False,
    )
    config = GenerationConfig(batch_size=1, seeds=[job["seed"]], use_random_seed=False, audio_format="wav")
    result = generate_music(handler, None, params, config, save_dir=None)
    if not result.success or len(result.audios) != 1:
        raise RuntimeError("커버 생성 실패")
    output = result.audios[0]
    pcm = output["tensor"].detach().float().cpu().numpy().T
    np.save("result.npy", pcm, allow_pickle=False)
    return dict(sample_rate=int(output["sample_rate"]), actual_device=str(handler.device),
                api_sha256=sha256((root / "acestep" / "inference.py").read_bytes()).hexdigest())


if __name__ == "__main__":
    sys.addaudithook(_offline)
    threading.Thread(target=_watch_cancel, daemon=True).start()
    try:
        status = _run(json.loads(Path("job.json").read_text(encoding="utf-8")))
    except Exception as exc:
        # Library exceptions can contain paths, prompts or private metadata.
        status = {"error": f"{type(exc).__name__} · 설치 파일과 장치 메모리를 확인하세요."}
    Path("status.json").write_text(json.dumps(status), encoding="utf-8")
    sys.exit(int("error" in status))
