"""Build-time conversion of the pinned Whisper checkpoint for the optional CTranslate2 backend.

Same checkpoint (openai/whisper-large-v3-turbo at a full commit hash), FP16 weights only:
no smaller model and no INT8. Runs during the image build so the runtime image is offline.

The converter is handed the LOCAL snapshot of the pinned commit, never a hub id: given a hub
id, ct2-transformers-converter resolves config/tokenizer at `main` (its --revision does not
reach AutoConfig), which both drifts from the pin and fails offline. The converter process
also runs with HF_HUB_OFFLINE=1 so any stray hub lookup fails loudly instead of using `main`.

Self-contained (no project imports) so the prefetch layer's cache does not depend on app code;
tests assert the metadata it writes is accepted by backend.validate_ct2_metadata.
"""
import json
import os
import re
import subprocess

ALLOWED_MODEL = "openai/whisper-large-v3-turbo"
COMPUTE_TYPE = "float16"
METADATA_FILE = "cortex-ct2.json"
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
# One weight format (safetensors) plus every config/tokenizer text file; no .bin/.h5/.msgpack/.onnx.
SNAPSHOT_PATTERNS = ["*.json", "*.txt", "model.safetensors"]


def _validate(model_id: str, revision: str) -> None:
    if model_id != ALLOWED_MODEL:
        raise ValueError(f"only {ALLOWED_MODEL} may be converted, got {model_id!r}")
    if not _COMMIT.match(revision):
        raise ValueError("revision must be a full 40-character commit hash")


def _hub_offline(environ) -> bool:
    return environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}


def resolve_snapshot(model_id: str, revision: str, download=None, environ=os.environ) -> str:
    """Local directory of exactly the pinned commit (downloaded, or found in the offline cache).

    snapshot_download lists the repo tree over the network unless local_files_only is passed
    explicitly, so HF_HUB_OFFLINE is honoured here with the same truthy values as huggingface_hub.
    """
    _validate(model_id, revision)
    if download is None:
        from huggingface_hub import snapshot_download as download
    path = download(
        repo_id=model_id, revision=revision, allow_patterns=SNAPSHOT_PATTERNS,
        local_files_only=_hub_offline(environ),
    )
    if os.path.basename(os.path.normpath(path)) != revision:
        raise ValueError(f"snapshot {path!r} is not the pinned commit {revision}")
    return path


def build_command(model_dir: str, output_dir: str) -> list[str]:
    return [
        "ct2-transformers-converter",
        "--model", model_dir,
        "--output_dir", output_dir,
        "--quantization", COMPUTE_TYPE,
        "--copy_files", "tokenizer.json", "preprocessor_config.json",
    ]


def write_metadata(output_dir: str, model_id: str, revision: str, ct2_version: str) -> None:
    meta = {
        "format": 1,
        "backend": "ctranslate2",
        "modelId": model_id,
        "revision": revision,
        "computeType": COMPUTE_TYPE,
        "ctranslate2Version": ct2_version,
    }
    with open(os.path.join(output_dir, METADATA_FILE), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)


def convert(model_id, revision, output_dir, run=subprocess.check_call, version=None, download=None) -> None:
    snapshot = resolve_snapshot(model_id, revision, download)
    run(build_command(snapshot, output_dir), env={**os.environ, "HF_HUB_OFFLINE": "1"})
    if version is None:
        import ctranslate2

        version = ctranslate2.__version__
    write_metadata(output_dir, model_id, revision, version)