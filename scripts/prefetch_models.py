"""Download Whisper weights at BUILD time so the runtime image needs no network.

Mirrors uni-voices' prefetch step: a failure here fails the docker build, which
guarantees the published image is fully offline-capable. Intentionally does NOT
import config.py — it reads the model id/revision straight from the env (same
defaults) so that editing config/app code does not invalidate this layer's cache
(no re-download on every code change).

WHISPER_BACKEND=transformers (default) caches the pinned revision for the pipeline.
WHISPER_BACKEND=ctranslate2 converts that same revision to FP16 CTranslate2 weights
and discards the source cache, so the image holds exactly one model.
"""
import os
import shutil

MODEL_ID = os.environ.get("WHISPER_MODEL_ID", "openai/whisper-large-v3-turbo")
REVISION = os.environ.get("WHISPER_MODEL_REVISION", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9")
BACKEND = os.environ.get("WHISPER_BACKEND", "transformers")
CT2_DIR = os.environ.get("WHISPER_CT2_MODEL_DIR", "/opt/models/ct2-whisper-large-v3-turbo")


def prefetch_transformers() -> None:
    import torch
    from transformers import pipeline

    pipeline("automatic-speech-recognition", model=MODEL_ID, revision=REVISION, torch_dtype=torch.float16)


def prefetch_ctranslate2() -> None:
    import ct2_convert

    ct2_convert.convert(MODEL_ID, REVISION, CT2_DIR)
    hub_cache = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    shutil.rmtree(hub_cache, ignore_errors=True)


if __name__ == "__main__":
    if BACKEND == "ctranslate2":
        prefetch_ctranslate2()
    elif BACKEND == "transformers":
        prefetch_transformers()
    else:
        raise SystemExit(f"unknown WHISPER_BACKEND {BACKEND!r}")
    print(f"prefetched {MODEL_ID}@{REVISION} for {BACKEND}")