import json
import sys
import types

import pytest

import backend
import config

REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
MODEL = "openai/whisper-large-v3-turbo"


def _meta(**overrides):
    meta = {
        "format": 1,
        "backend": "ctranslate2",
        "modelId": MODEL,
        "revision": REVISION,
        "computeType": "float16",
        "ctranslate2Version": "4.9.4",
    }
    meta.update(overrides)
    return meta


def test_default_backend_is_transformers():
    assert backend.resolve_engine_kind({}) == "transformers"


def test_echo_engine_wins_for_gpu_free_tests():
    assert backend.resolve_engine_kind({"WHISPER_ENGINE": "echo", "WHISPER_BACKEND": "ctranslate2"}) == "echo"


def test_ctranslate2_is_explicit_opt_in():
    assert backend.resolve_engine_kind({"WHISPER_BACKEND": "ctranslate2"}) == "ctranslate2"


@pytest.mark.parametrize("value", ["faster-whisper", "int8", "CTRANSLATE2 ", "both", ""])
def test_unknown_backend_is_rejected_not_defaulted(value):
    with pytest.raises(backend.BackendConfigError):
        backend.resolve_engine_kind({"WHISPER_BACKEND": value})


def test_matching_metadata_is_accepted():
    backend.validate_ct2_metadata(_meta(), MODEL, REVISION)


@pytest.mark.parametrize(
    "override",
    [
        {"computeType": "int8_float16"},
        {"computeType": "int8"},
        {"revision": "0" * 40},
        {"modelId": "openai/whisper-small"},
        {"backend": "transformers"},
        {"format": 2},
    ],
)
def test_metadata_that_does_not_match_the_requested_model_is_rejected(override):
    with pytest.raises(backend.BackendConfigError):
        backend.validate_ct2_metadata(_meta(**override), MODEL, REVISION)


def test_missing_metadata_file_is_rejected(tmp_path):
    with pytest.raises(backend.BackendConfigError, match="metadata"):
        backend.load_ct2_metadata(str(tmp_path))


def test_metadata_is_read_from_the_model_directory(tmp_path):
    (tmp_path / backend.METADATA_FILE).write_text(json.dumps(_meta()))
    assert backend.load_ct2_metadata(str(tmp_path))["revision"] == REVISION


def test_corrupt_metadata_is_rejected(tmp_path):
    (tmp_path / backend.METADATA_FILE).write_text("{not json")
    with pytest.raises(backend.BackendConfigError):
        backend.load_ct2_metadata(str(tmp_path))


def test_default_model_revision_is_the_verified_public_revision():
    assert config.MODEL_REVISION == REVISION


def test_app_builds_the_ct2_engine_only_when_requested(monkeypatch):
    import app

    built = []
    fake = types.ModuleType("ct2_engine")
    fake.build_ct2_engine = lambda: built.append("ct2") or "ct2-engine"
    monkeypatch.setitem(sys.modules, "ct2_engine", fake)
    monkeypatch.delenv("WHISPER_ENGINE", raising=False)
    monkeypatch.setenv("WHISPER_BACKEND", "ctranslate2")
    assert app._build_engine() == "ct2-engine"
    assert built == ["ct2"]


def test_app_default_builds_the_transformers_engine(monkeypatch):
    import app

    seen = {}

    class Fake:
        def __init__(self, model_id, idle_unload_seconds=0, revision=None):
            seen.update(model_id=model_id, revision=revision)

    fake = types.ModuleType("whisper_engine")
    fake.WhisperEngine = Fake
    monkeypatch.setitem(sys.modules, "whisper_engine", fake)
    monkeypatch.delenv("WHISPER_ENGINE", raising=False)
    monkeypatch.delenv("WHISPER_BACKEND", raising=False)
    app._build_engine()
    assert seen == {"model_id": config.MODEL_ID, "revision": config.MODEL_REVISION}


def test_info_reports_the_real_backend_and_revision_of_the_engine():
    import app as app_module
    from fastapi.testclient import TestClient

    class Ct2Like:
        device = "cuda"
        backend = "ctranslate2"
        model_revision = REVISION
        compute_type = "float16"
        decoding_settings = {"beam_size": 1, "temperature": 0.0}
        model_loaded = True
        load_error = None
        fatal_error = None
        healthy = True

    with TestClient(app_module.app) as client:
        original, app_module.engine = app_module.engine, Ct2Like()
        try:
            body = client.get("/info").json()
        finally:
            app_module.engine = original
    assert (body["backend"], body["modelRevision"], body["computeType"]) == ("ctranslate2", REVISION, "float16")
    assert body["device"] == "cuda"
    assert body["decoding"] == {"beam_size": 1, "temperature": 0.0}


def test_echo_engine_never_claims_a_real_backend_or_revision():
    import os

    os.environ["WHISPER_ENGINE"] = "echo"
    import app as app_module
    from fastapi.testclient import TestClient

    with TestClient(app_module.app) as client:
        body = client.get("/info").json()
    assert body["backend"] == "echo" and body["modelRevision"] is None and body["decoding"] is None
