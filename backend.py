"""Backend selection and converted-weight validation. Torch-free so CI covers it.

Transformers is the default. CTranslate2 is an explicit opt-in that must never degrade
silently: an unknown backend, a missing/mismatched conversion or an unsupported
precision is a startup error, not a fallback to another model.
"""
import json
import os

METADATA_FILE = "cortex-ct2.json"
BACKENDS = ("transformers", "ctranslate2")
CT2_COMPUTE_TYPE = "float16"


class BackendConfigError(ValueError):
    """The requested backend or its converted weights are not usable."""


def resolve_engine_kind(environ=os.environ) -> str:
    if environ.get("WHISPER_ENGINE") == "echo":
        return "echo"
    value = environ.get("WHISPER_BACKEND", "transformers")
    if value not in BACKENDS:
        raise BackendConfigError(f"WHISPER_BACKEND must be one of {BACKENDS}, got {value!r}")
    return value


def load_ct2_metadata(model_dir: str) -> dict:
    path = os.path.join(model_dir, METADATA_FILE)
    try:
        with open(path, encoding="utf-8") as handle:
            meta = json.load(handle)
    except (OSError, ValueError) as exc:
        raise BackendConfigError(f"CTranslate2 conversion metadata unreadable at {path}: {exc}") from exc
    if not isinstance(meta, dict):
        raise BackendConfigError(f"CTranslate2 conversion metadata at {path} is not an object")
    return meta


def validate_ct2_metadata(meta: dict, model_id: str, revision: str) -> None:
    expected = {
        "format": 1,
        "backend": "ctranslate2",
        "modelId": model_id,
        "revision": revision,
        "computeType": CT2_COMPUTE_TYPE,
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise BackendConfigError(
                f"CTranslate2 conversion metadata mismatch for {key}: expected {value!r}, got {meta.get(key)!r}"
            )
