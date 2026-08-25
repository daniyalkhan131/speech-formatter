"""Config loading and validation. No models, no audio."""

from __future__ import annotations

import copy

import pytest

from speech_formatter.config import (
    ConfigError,
    PipelineConfig,
    load_pipeline_config,
    resolve_asr_device,
    resolve_compute_type,
)


def test_shipped_config_loads():
    config = load_pipeline_config()
    assert isinstance(config, PipelineConfig)
    # The checkpoint is the user's to change; only that one is named is fixed here.
    assert config.asr.model_size
    assert config.vad.max_speech_duration_s == 30
    assert config.correction.enabled is True


def test_overrides_are_deep_merged():
    config = load_pipeline_config({"asr": {"model_size": "medium"}})
    assert config.asr.model_size == "medium"
    # Sibling keys in the same section survive the merge.
    assert config.asr.beam_size == load_pipeline_config().asr.beam_size


@pytest.mark.parametrize(
    "overrides, expected_fragment",
    [
        ({"vad": {"max_speech_duration_s": 45}}, "max_speech_duration_s"),
        ({"vad": {"max_speech_duration_s": 0}}, "max_speech_duration_s"),
        ({"vad": {"threshold": 1.5}}, "vad.threshold"),
        ({"audio": {"target_sample_rate": 44100}}, "target_sample_rate"),
        ({"asr": {"device": "mps"}}, "asr.device"),
        ({"asr": {"beam_size": 0}}, "asr.beam_size"),
        ({"correction": {"user_template": "no placeholder"}}, "{text}"),
        ({"correction": {"max_new_tokens": 0}}, "max_new_tokens"),
    ],
)
def test_invalid_values_are_rejected(overrides, expected_fragment):
    with pytest.raises(ConfigError) as excinfo:
        load_pipeline_config(overrides)
    assert expected_fragment in str(excinfo.value)


def test_unknown_key_is_rejected_by_name():
    with pytest.raises(ConfigError) as excinfo:
        load_pipeline_config({"vad": {"treshold": 0.5}})
    assert "treshold" in str(excinfo.value)


def test_correction_render_substitutes_transcript():
    cfg = load_pipeline_config().correction
    rendered = cfg.render("bonjour tout le monde")
    assert "bonjour tout le monde" in rendered
    assert "{text}" not in rendered


def test_asr_device_never_resolves_to_mps():
    # CTranslate2 has no Apple-Silicon backend; auto must stay on cpu/cuda.
    assert resolve_asr_device("auto") in ("cpu", "cuda")
    assert resolve_asr_device("cpu") == "cpu"


def test_compute_type_defaults_per_device():
    assert resolve_compute_type("auto", "cpu") == "int8"
    assert resolve_compute_type("auto", "cuda") == "float16"
    assert resolve_compute_type("float32", "cpu") == "float32"


def test_config_is_immutable():
    config = load_pipeline_config()
    with pytest.raises(Exception):
        config.vad.threshold = 0.9  # frozen dataclass


def test_yaml_file_can_be_replaced(tmp_path):
    import yaml

    from speech_formatter.config import PIPELINE_CONFIG_PATH, _read_yaml

    data = copy.deepcopy(_read_yaml(PIPELINE_CONFIG_PATH))
    data["asr"]["model_size"] = "tiny"
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    assert load_pipeline_config(path=path).asr.model_size == "tiny"
