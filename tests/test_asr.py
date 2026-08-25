"""Mapping Whisper's flat batched output back onto our VAD segments.

The batched pipeline timestamps everything against the whole recording and does
not promise one output per input clip, so this reassembly is the part that has
to be right. No models are loaded.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from speech_formatter.asr import (
    AUTO_DETECT,
    LanguageError,
    assign_parts_to_segments,
    resolve_language,
)
from speech_formatter.config import ConfigError, load_pipeline_config
from speech_formatter.types import segments_from_timestamps

SAMPLE_RATE = 16000


@dataclass
class Part:
    """Stands in for faster_whisper.transcribe.Segment."""

    start: float
    end: float
    text: str


def _segments(spans):
    waveform = np.zeros(int(max(e for _, e in spans) * SAMPLE_RATE) + 1, dtype=np.float32)
    return segments_from_timestamps(
        [{"start": int(s * SAMPLE_RATE), "end": int(e * SAMPLE_RATE)} for s, e in spans],
        waveform,
        SAMPLE_RATE,
    )


def test_one_part_per_segment_maps_in_order():
    segments = _segments([(0.0, 5.0), (6.0, 10.0), (12.0, 15.0)])
    parts = [Part(0.0, 5.0, "one"), Part(6.0, 10.0, "two"), Part(12.0, 15.0, "three")]

    assert assign_parts_to_segments(parts, segments) == ["one", "two", "three"]


def test_several_parts_in_one_segment_are_joined():
    segments = _segments([(0.0, 20.0), (25.0, 30.0)])
    parts = [Part(0.0, 8.0, "first half"), Part(8.0, 20.0, "second half"), Part(25.0, 30.0, "next")]

    assert assign_parts_to_segments(parts, segments) == ["first half second half", "next"]


def test_a_segment_whisper_produced_nothing_for_is_empty_not_missing():
    segments = _segments([(0.0, 5.0), (6.0, 10.0), (12.0, 15.0)])
    parts = [Part(0.0, 5.0, "one"), Part(12.0, 15.0, "three")]

    # One result per input segment, always, so zip() with segments stays aligned.
    assert assign_parts_to_segments(parts, segments) == ["one", "", "three"]


def test_drifting_timestamps_still_land_in_the_right_segment():
    """Whisper's chunk-edge timestamps wobble; max-overlap tolerates that."""
    segments = _segments([(0.0, 5.0), (6.0, 10.0)])
    parts = [Part(-0.3, 5.2, "one"), Part(5.8, 10.4, "two")]

    assert assign_parts_to_segments(parts, segments) == ["one", "two"]


def test_a_part_overlapping_two_segments_goes_to_the_bigger_overlap():
    segments = _segments([(0.0, 5.0), (5.0, 12.0)])
    parts = [Part(4.0, 11.0, "mostly the second")]

    assert assign_parts_to_segments(parts, segments) == ["", "mostly the second"]


def test_a_part_overlapping_nothing_falls_back_to_the_nearest_segment():
    """Text is never silently dropped, even if the timestamp is nonsense."""
    segments = _segments([(0.0, 5.0), (20.0, 25.0)])
    parts = [Part(19.0, 19.5, "orphan")]

    assert assign_parts_to_segments(parts, segments) == ["", "orphan"]


def test_blank_parts_are_ignored():
    segments = _segments([(0.0, 5.0)])
    parts = [Part(0.0, 2.0, "   "), Part(2.0, 5.0, "real text")]

    assert assign_parts_to_segments(parts, segments) == ["real text"]


def test_no_parts_gives_empty_strings_not_a_crash():
    segments = _segments([(0.0, 5.0), (6.0, 10.0)])
    assert assign_parts_to_segments([], segments) == ["", ""]


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


def test_batching_is_on_by_default():
    cfg = load_pipeline_config().asr
    assert cfg.batch_size > 1
    assert cfg.batched is True


def test_batch_size_one_means_sequential():
    cfg = load_pipeline_config({"asr": {"batch_size": 1}}).asr
    assert cfg.batched is False


def test_batch_size_must_be_positive():
    with pytest.raises(ConfigError, match="asr.batch_size"):
        load_pipeline_config({"asr": {"batch_size": 0}})


# --------------------------------------------------------------------------- #
# Language selection
# --------------------------------------------------------------------------- #


def test_no_argument_defers_to_the_config():
    assert resolve_language(None, "ur") == "ur"
    assert resolve_language(None, None) is None  # config detects too


def test_an_explicit_code_overrides_the_config():
    assert resolve_language("hi", "ur") == "hi"
    assert resolve_language("hi", None) == "hi"


def test_auto_forces_detection_even_when_the_config_names_a_language():
    """The reason this is three-state: None can't mean both 'default' and 'detect'."""
    assert resolve_language(AUTO_DETECT, "ur") is None
    assert resolve_language("AUTO", "ur") is None


def test_config_auto_also_means_detect():
    assert resolve_language(None, "auto") is None


@pytest.mark.parametrize("code, expected", [("UR", "ur"), ("  hi  ", "hi"), ("En", "en")])
def test_codes_are_normalised(code, expected):
    assert resolve_language(code, None) == expected


@pytest.mark.parametrize("bad", ["urdu", "xx", "zz", "english"])
def test_an_unknown_code_is_rejected_with_guidance(bad):
    with pytest.raises(LanguageError) as excinfo:
        resolve_language(bad, None)

    message = str(excinfo.value)
    assert bad in message
    assert AUTO_DETECT in message  # tells you how to ask for detection


def test_a_bad_configured_code_is_caught_too():
    with pytest.raises(LanguageError):
        resolve_language(None, "urdu")


def test_clip_timestamps_are_built_in_seconds():
    """faster-whisper multiplies clip_timestamps by the sample rate itself, so
    passing Silero's sample indices would overshoot by a factor of 16000."""
    segments = _segments([(1.5, 9.25)])
    clips = [{"start": s.start_s, "end": s.end_s} for s in segments]

    assert clips == [{"start": 1.5, "end": 9.25}]
