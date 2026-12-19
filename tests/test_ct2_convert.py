import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import ct2_convert  # noqa: E402

REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
MODEL = "openai/whisper-large-v3-turbo"


def test_converter_command_pins_checkpoint_revision_and_fp16():
    cmd = ct2_convert.build_command(MODEL, REVISION, "/out")
    assert cmd[0] == "ct2-transformers-converter"
    assert cmd[cmd.index("--model") + 1] == MODEL
    assert cmd[cmd.index("--revision") + 1] == REVISION
    assert cmd[cmd.index("--quantization") + 1] == "float16"
    assert cmd[cmd.index("--output_dir") + 1] == "/out"
    assert "--force" not in cmd


def test_converter_copies_tokenizer_and_preprocessor_for_offline_runtime():
    cmd = ct2_convert.build_command(MODEL, REVISION, "/out")
    copied = cmd[cmd.index("--copy_files") + 1 :]
    assert {"tokenizer.json", "preprocessor_config.json"} <= set(copied)


def test_no_int8_or_smaller_model_can_be_requested():
    with pytest.raises(ValueError):
        ct2_convert.build_command("openai/whisper-small", REVISION, "/out")
    with pytest.raises(ValueError):
        ct2_convert.build_command(MODEL, "main", "/out")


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
    ct2_convert.convert(MODEL, REVISION, str(tmp_path), run=ran.append, version="4.9.4")
    assert len(ran) == 1 and ran[0][0] == "ct2-transformers-converter"
    assert (tmp_path / "cortex-ct2.json").exists()


def test_failed_conversion_leaves_no_metadata(tmp_path):
    def boom(cmd):
        raise RuntimeError("converter failed")

    with pytest.raises(RuntimeError):
        ct2_convert.convert(MODEL, REVISION, str(tmp_path), run=boom, version="4.9.4")
    assert not (tmp_path / "cortex-ct2.json").exists()
