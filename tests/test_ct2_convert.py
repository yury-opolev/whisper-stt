import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import ct2_convert  # noqa: E402

REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
MODEL = "openai/whisper-large-v3-turbo"


SNAPSHOT = f"/hub/models--openai--whisper-large-v3-turbo/snapshots/{REVISION}"


def test_converter_is_given_the_local_snapshot_path_and_never_a_hub_id_or_revision():
    cmd = ct2_convert.build_command(SNAPSHOT, "/out")
    assert cmd[0] == "ct2-transformers-converter"
    assert cmd[cmd.index("--model") + 1] == SNAPSHOT
    assert "--revision" not in cmd and MODEL not in cmd and "main" not in cmd
    assert cmd[cmd.index("--quantization") + 1] == "float16"
    assert cmd[cmd.index("--output_dir") + 1] == "/out"
    assert "--force" not in cmd


def test_converter_copies_tokenizer_and_preprocessor_for_offline_runtime():
    cmd = ct2_convert.build_command(SNAPSHOT, "/out")
    copied = cmd[cmd.index("--copy_files") + 1 :]
    assert {"tokenizer.json", "preprocessor_config.json"} <= set(copied)


def test_no_int8_or_smaller_model_can_be_requested(tmp_path):
    with pytest.raises(ValueError):
        ct2_convert.resolve_snapshot("openai/whisper-small", REVISION, download=lambda **kw: SNAPSHOT)
    for bad in ("main", "41f01f3", ""):
        with pytest.raises(ValueError):
            ct2_convert.resolve_snapshot(MODEL, bad, download=lambda **kw: SNAPSHOT)


def test_snapshot_is_resolved_by_the_pinned_commit_with_a_single_weight_format():
    seen = {}

    def download(**kwargs):
        seen.update(kwargs)
        return SNAPSHOT

    assert ct2_convert.resolve_snapshot(MODEL, REVISION, download=download) == SNAPSHOT
    assert seen["repo_id"] == MODEL and seen["revision"] == REVISION
    patterns = seen["allow_patterns"]
    assert "model.safetensors" in patterns and "*.json" in patterns
    assert not any(p in patterns for p in ("*.bin", "*.h5", "*.msgpack", "*.onnx"))


def test_snapshot_that_is_not_the_pinned_commit_is_rejected_as_drift():
    drifted = "/hub/models--openai--whisper-large-v3-turbo/snapshots/" + "0" * 40
    with pytest.raises(ValueError, match="pinned"):
        ct2_convert.resolve_snapshot(MODEL, REVISION, download=lambda **kw: drifted)


def test_convert_runs_the_converter_on_the_local_snapshot_and_makes_no_hub_lookup_itself(tmp_path):
    ran = []
    ct2_convert.convert(
        MODEL, REVISION, str(tmp_path), run=lambda cmd, env=None: ran.append(cmd), version="4.6.0", download=lambda **kw: SNAPSHOT
    )
    (cmd,) = ran
    assert cmd[cmd.index("--model") + 1] == SNAPSHOT
    assert "--revision" not in cmd and MODEL not in cmd and "main" not in " ".join(cmd).split()


def test_the_converter_subprocess_is_told_to_stay_offline(tmp_path):
    envs = []
    ct2_convert.convert(
        MODEL, REVISION, str(tmp_path), run=lambda cmd, env=None: envs.append(env),
        version="4.6.0", download=lambda **kw: SNAPSHOT,
    )
    assert envs[0]["HF_HUB_OFFLINE"] == "1"


def test_download_failure_runs_no_converter_and_leaves_no_metadata(tmp_path):
    def offline(**kw):
        raise OSError("cannot reach hub")

    ran = []
    with pytest.raises(OSError):
        ct2_convert.convert(MODEL, REVISION, str(tmp_path), run=lambda cmd, env=None: ran.append(cmd), version="4.6.0", download=offline)
    assert ran == [] and not (tmp_path / "cortex-ct2.json").exists()

def test_metadata_records_the_revision_and_runtime_versions(tmp_path):
    ct2_convert.write_metadata(str(tmp_path), MODEL, REVISION, "4.9.4")
    meta = json.loads((tmp_path / "cortex-ct2.json").read_text())
    assert meta == {
        "format": 1,
        "backend": "ctranslate2",
        "modelId": MODEL,
        "revision": REVISION,
        "computeType": "float16",
        "ctranslate2Version": "4.9.4",
    }


def test_written_metadata_passes_the_runtime_validator(tmp_path):
    import backend

    ct2_convert.write_metadata(str(tmp_path), MODEL, REVISION, "4.9.4")
    backend.validate_ct2_metadata(backend.load_ct2_metadata(str(tmp_path)), MODEL, REVISION)


def test_convert_runs_the_converter_then_writes_metadata(tmp_path):
    ran = []
    ct2_convert.convert(MODEL, REVISION, str(tmp_path), run=lambda cmd, env=None: ran.append(cmd), version="4.9.4", download=lambda **kw: SNAPSHOT)
    assert len(ran) == 1 and ran[0][0] == "ct2-transformers-converter"
    assert (tmp_path / "cortex-ct2.json").exists()


def test_failed_conversion_leaves_no_metadata(tmp_path):
    def boom(cmd, env=None):
        raise RuntimeError("converter failed")

    with pytest.raises(RuntimeError):
        ct2_convert.convert(MODEL, REVISION, str(tmp_path), run=boom, version="4.9.4", download=lambda **kw: SNAPSHOT)
    assert not (tmp_path / "cortex-ct2.json").exists()


def _prefetch(monkeypatch, tmp_path, convert):
    import prefetch_models

    hub = tmp_path / "hf" / "hub"
    (hub / "models--openai--whisper-large-v3-turbo").mkdir(parents=True)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setattr(ct2_convert, "convert", convert)
    monkeypatch.setattr(prefetch_models, "CT2_DIR", str(tmp_path / "out"))
    return prefetch_models, hub


def test_prefetch_converts_the_pinned_revision_then_discards_the_source_cache(monkeypatch, tmp_path):
    calls = []
    prefetch_models, hub = _prefetch(monkeypatch, tmp_path, lambda *a, **k: calls.append(a))
    prefetch_models.prefetch_ctranslate2()
    assert calls == [(prefetch_models.MODEL_ID, prefetch_models.REVISION, str(tmp_path / "out"))]
    assert prefetch_models.REVISION == REVISION and not hub.exists()


def test_prefetch_keeps_the_cache_and_fails_when_conversion_fails(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise RuntimeError("converter failed")

    prefetch_models, hub = _prefetch(monkeypatch, tmp_path, boom)
    with pytest.raises(RuntimeError):
        prefetch_models.prefetch_ctranslate2()
    assert hub.exists()


def _local_only(env):
    seen = {}

    def download(**kwargs):
        seen.update(kwargs)
        return SNAPSHOT

    ct2_convert.resolve_snapshot(MODEL, REVISION, download=download, environ=env)
    return seen["local_files_only"]


@pytest.mark.parametrize("value", ["1", "ON", "yes", "TRUE", "true"])
def test_offline_environment_makes_the_snapshot_lookup_cache_only(value):
    assert _local_only({"HF_HUB_OFFLINE": value}) is True


@pytest.mark.parametrize("env", [{}, {"HF_HUB_OFFLINE": "0"}, {"HF_HUB_OFFLINE": ""}, {"HF_HUB_OFFLINE": "off"}])
def test_online_environment_may_download_the_pinned_snapshot(env):
    assert _local_only(env) is False


def test_offline_cache_miss_surfaces_instead_of_falling_back(tmp_path):
    def cache_only(**kwargs):
        assert kwargs["local_files_only"] is True
        raise FileNotFoundError("not in the offline cache")

    with pytest.raises(FileNotFoundError):
        ct2_convert.resolve_snapshot(MODEL, REVISION, download=cache_only, environ={"HF_HUB_OFFLINE": "1"})
