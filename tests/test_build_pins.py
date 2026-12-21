import re
from pathlib import Path

import config

ROOT = Path(__file__).resolve().parent.parent
FROZEN = {
    "fastapi": "0.141.1",
    "uvicorn[standard]": "0.52.4",
    "pydantic": "2.13.4",
    "numpy": "2.2.6",
    "torch": "2.6.0",
    "transformers": "5.15.1",
    "huggingface-hub": "1.28.0",
}


def _pins(name):
    lines = (ROOT / name).read_text().splitlines()
    return dict(l.split("==") for l in lines if l.strip() and not l.startswith("#"))


def test_serving_dependencies_are_frozen_to_the_validated_versions():
    pins = _pins("requirements.txt")
    assert {k: pins[k] for k in FROZEN} == FROZEN
    assert "accelerate" in pins


def test_every_runtime_requirement_is_an_exact_pin():
    for name in ("requirements.txt", "requirements-ct2.txt"):
        lines = [l for l in (ROOT / name).read_text().splitlines() if l.strip() and not l.startswith("#")]
        assert lines and all("==" in l for l in lines), name


def test_optional_ct2_dependencies_stay_out_of_the_default_requirements():
    default = (ROOT / "requirements.txt").read_text()
    assert "faster-whisper" not in default and "ctranslate2" not in default
    assert set(_pins("requirements-ct2.txt")) == {"faster-whisper", "ctranslate2"}


def test_dockerfile_defaults_to_transformers_and_installs_ct2_only_on_opt_in():
    docker = (ROOT / "Dockerfile").read_text()
    assert "ARG WHISPER_BACKEND=transformers" in docker
    assert re.search(r'if \[ "\$WHISPER_BACKEND" = "ctranslate2" \]; then pip install -r requirements-ct2.txt', docker)
    assert "requirements-ct2.txt" not in docker.split("RUN pip install")[1].split("\n")[0]


def test_dockerfile_and_prefetch_revisions_match_the_runtime_default():
    docker = (ROOT / "Dockerfile").read_text()
    prefetch = (ROOT / "scripts" / "prefetch_models.py").read_text()
    assert f"ARG WHISPER_MODEL_REVISION={config.MODEL_REVISION}" in docker
    assert config.MODEL_REVISION in prefetch


def test_no_int8_anywhere_in_the_optional_backend_build():
    for name in ("Dockerfile", "requirements-ct2.txt", "ct2_engine.py"):
        assert "int8" not in (ROOT / name).read_text().lower(), name


def test_ct2_is_pinned_to_the_cuda_12_4_compatible_release_not_the_newest():
    pins = _pins("requirements-ct2.txt")
    assert pins["ctranslate2"] == "4.6.0" and pins["faster-whisper"] == "1.2.1"


def test_ct2_candidate_image_is_documented_as_unverified_until_a_gpu_smoke_test():
    readme = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    assert "unverified" in readme and "smoke" in readme


def test_image_packages_the_evaluation_harness_for_the_documented_in_container_workflow():
    text = (Path(__file__).resolve().parents[1] / "Dockerfile").read_text()
    assert "COPY evaluation/ ./evaluation/" in text


def test_release_publishes_the_ct2_backend_as_a_separately_tagged_image():
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "backend: transformers" in release and "backend: ctranslate2" in release
    assert 'suffix: "-ct2"' in release and "suffix=${{ matrix.suffix }},onlatest=true" in release
    assert "build-args: WHISPER_BACKEND=${{ matrix.backend }}" in release
