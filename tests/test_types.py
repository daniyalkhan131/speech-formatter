"""Segment construction and transcript assembly. No models, no audio."""

from __future__ import annotations

import json

import numpy as np

from speech_formatter.types import (
    SegmentResult,
    Transcript,
    format_summary,
    segments_from_timestamps,
)

SAMPLE_RATE = 16000


def _waveform(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def test_timestamps_become_segments_with_seconds_and_slices():
    waveform = _waveform(10)
    timestamps = [{"start": 0, "end": 16000}, {"start": 32000, "end": 80000}]

    segments = segments_from_timestamps(timestamps, waveform, SAMPLE_RATE)

    assert [s.index for s in segments] == [0, 1]
    assert segments[0].start_s == 0.0 and segments[0].end_s == 1.0
    assert segments[1].start_s == 2.0 and segments[1].end_s == 5.0
    assert len(segments[1].waveform) == 3 * SAMPLE_RATE
    assert segments[1].duration_s == 3.0


def test_end_index_past_the_waveform_is_clamped():
    waveform = _waveform(2)
    # Silero's speech_pad_ms can push the final index past the array end.
    segments = segments_from_timestamps(
        [{"start": 16000, "end": 40000}], waveform, SAMPLE_RATE
    )
    assert len(segments) == 1
    assert segments[0].end_s == 2.0
    assert len(segments[0].waveform) == SAMPLE_RATE


def test_empty_and_inverted_spans_are_dropped_and_reindexed():
    waveform = _waveform(5)
    segments = segments_from_timestamps(
        [{"start": 0, "end": 0}, {"start": 8000, "end": 4000}, {"start": 0, "end": 16000}],
        waveform,
        SAMPLE_RATE,
    )
    assert len(segments) == 1
    assert segments[0].index == 0  # indices stay contiguous after dropping


def test_repr_does_not_dump_the_waveform():
    segment = segments_from_timestamps(
        [{"start": 0, "end": 16000}], _waveform(1), SAMPLE_RATE
    )[0]
    assert "array" not in repr(segment)
    assert "0.00s->1.00s" in repr(segment)


def _result(index: int, raw: str, corrected: str, **kwargs) -> SegmentResult:
    return SegmentResult(
        index=index,
        start_s=float(index),
        end_s=float(index) + 1.0,
        raw_text=raw,
        corrected_text=corrected,
        **kwargs,
    )


def test_segment_text_prefers_correction_and_falls_back_to_raw():
    assert _result(0, "hola", "hello").text == "hello"
    assert _result(0, "hola", "").text == "hola"


def test_transcript_joins_corrected_and_raw_separately():
    transcript = Transcript(
        source="clip.wav",
        segments=[_result(0, "hola", "hello"), _result(1, "adios", "goodbye")],
        audio_duration_s=5.0,
    )
    assert transcript.text == "hello\ngoodbye"
    assert transcript.raw_text == "hola\nadios"
    assert len(transcript) == 2
    assert transcript.speech_duration_s == 2.0


def test_transcript_skips_empty_segments_when_joining():
    transcript = Transcript(
        source="clip.wav", segments=[_result(0, "", ""), _result(1, "hola", "hello")]
    )
    assert transcript.text == "hello"


def test_custom_separator_is_used():
    transcript = Transcript(
        source="clip.wav",
        segments=[_result(0, "a", "A"), _result(1, "b", "B")],
        separator=" ",
    )
    assert transcript.text == "A B"


def test_json_round_trips_and_honours_include_raw_text():
    transcript = Transcript(
        source="clip.wav",
        segments=[_result(0, "hola", "hello", language="es", asr_latency_s=1.234)],
        audio_duration_s=3.0,
        total_latency_s=4.0,
    )

    with_raw = json.loads(transcript.to_json(include_raw_text=True))
    assert with_raw["segment_count"] == 1
    assert with_raw["text"] == "hello"
    assert with_raw["segments"][0]["raw_text"] == "hola"
    assert with_raw["segments"][0]["language"] == "es"

    without_raw = json.loads(transcript.to_json(include_raw_text=False))
    assert "raw_text" not in without_raw["segments"][0]


def test_format_summary_mentions_counts_and_durations():
    transcript = Transcript(
        source="clip.wav",
        segments=[_result(0, "a", "A")],
        audio_duration_s=10.0,
        total_latency_s=2.0,
    )
    summary = format_summary(transcript)
    assert "1 segment(s)" in summary
    assert "10.0s audio" in summary
