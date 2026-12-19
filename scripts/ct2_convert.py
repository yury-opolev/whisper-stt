"""Build-time conversion of the pinned Whisper checkpoint for the optional CTranslate2 backend.

Same checkpoint (openai/whisper-large-v3-turbo at a full commit hash), FP16 weights only:
no smaller model and no INT8. Runs during the image build so the runtime image is offline.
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


def build_command(model_id: str, revision: str, output_dir: str) -> list[str]:
    if model_id != ALLOWED_MODEL:
        raise ValueError(f"only {ALLOWED_MODEL} may be converted, got {model_id!r}")
    if not _COMMIT.match(revision):
        raise ValueError("revision must be a full 40-character commit hash")
    return [
        "ct2-transformers-converter",
        "--model", model_id,
        "--revision", revision,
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


def convert(model_id, revision, output_dir, run=subprocess.check_call, version=None) -> None:
    command = build_command(model_id, revision, output_dir)
    run(command)
    if version is None:
        import ctranslate2

        version = ctranslate2.__version__
    write_metadata(output_dir, model_id, revision, version)