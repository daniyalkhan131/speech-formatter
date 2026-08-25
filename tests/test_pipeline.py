"""Pipeline orchestration with every stage stubbed. No models, no audio files."""

from __future__ import annotations

import numpy as np
import pytest

from speech_formatter.config import load_pipeline_config
from speech_formatter.pipeline import SpeechFormatter
from speech_formatter.types import AsrResult, SpeechSegment

SAMPLE_RATE = 16000


class StubSegmenter:
    """Returns fixed segments instead of running Silero."""

    def __init__(self, spans: list[tuple[float, float]]):
        self.spans = spans

    def segment(self, waveform, sample_rate):
        return [
            SpeechSegment(
                index=i,
                start_s=start,
                end_s=end,
                waveform=waveform[int(start * sample_rate) : int(end * sample_rate)],
                sample_rate=sample_rate,
            )
            for i, (start, end) in enumerate(self.spans)
        ]


class StubTranscriber:
    """Returns one canned transcript per segment index."""

    def __init__(self, texts: list[str], language: str = "ur"):
        self.texts = texts
        self.language = language
        self.batch_calls = 0
        self.languages_asked: list[str | None] = []

    def resolve_language(self, explicit=None):
        from speech_formatter.asr import resolve_language

        return resolve_language(explicit, None)

    def transcribe_all(self, waveform, segments, language=None):
        self.batch_calls += 1
        self.languages_asked.append(language)
        return [
            AsrResult(
                text=self.texts[segment.index],
                language=self.language,
                language_probability=0.99,
            )
            for segment in segments
        ]


class StubCorrector:
    """Upper-cases, or raises/returns blank on demand."""

    def __init__(self, behaviour="upper"):
        self.behaviour = behaviour
        self.seen: list[str] = []

    def correct(self, raw_text):
        self.seen.append(raw_text)
        if self.behaviour == "raise":
            raise RuntimeError("model exploded")
        if self.behaviour == "blank":
            return ""
        return raw_text.upper()


def _formatter(spans, texts, corrector="upper", **overrides):
    # Scratch output off by default: these tests must never touch the real data/.
    overrides.setdefault("output", {}).setdefault("save", False)
    config = load_pipeline_config(overrides)
    formatter = SpeechFormatter(config, log_level="WARNING")
    formatter.segmenter = StubSegmenter(spans)
    formatter.transcriber = StubTranscriber(texts)
    formatter.corrector = StubCorrector(corrector) if corrector else None
    return formatter


def _waveform(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def test_every_segment_is_transcribed_then_corrected():
    formatter = _formatter([(0.0, 2.0), (3.0, 6.0)], ["salam", "khuda hafiz"])

    transcript = formatter.run_waveform(_waveform(10), SAMPLE_RATE, source="clip.wav")

    assert len(transcript) == 2
    assert transcript.raw_text == "salam\nkhuda hafiz"
    assert transcript.text == "SALAM\nKHUDA HAFIZ"
    assert formatter.corrector.seen == ["salam", "khuda hafiz"]
    assert transcript.source == "clip.wav"
    assert transcript.audio_duration_s == 10.0
    assert transcript.speech_duration_s == 5.0


def test_timings_and_language_are_carried_through():
    formatter = _formatter([(1.0, 2.5)], ["salam"])
    segment = formatter.run_waveform(_waveform(5), SAMPLE_RATE).segments[0]

    assert (segment.start_s, segment.end_s) == (1.0, 2.5)
    assert segment.language == "ur"
    assert segment.language_probability == 0.99
    assert segment.used_raw_fallback is False


def test_a_failing_correction_falls_back_to_raw_and_the_run_continues():
    formatter = _formatter([(0.0, 1.0), (2.0, 3.0)], ["one", "two"], corrector="raise")

    transcript = formatter.run_waveform(_waveform(5), SAMPLE_RATE)

    assert transcript.text == "one\ntwo"
    assert all(seg.used_raw_fallback for seg in transcript)


def test_an_empty_correction_falls_back_to_raw():
    formatter = _formatter([(0.0, 1.0)], ["one"], corrector="blank")
    segment = formatter.run_waveform(_waveform(2), SAMPLE_RATE).segments[0]
    assert segment.corrected_text == "one"
    assert segment.used_raw_fallback is True


def test_failure_propagates_when_fallback_is_disabled():
    formatter = _formatter(
        [(0.0, 1.0)], ["one"], corrector="raise", correction={"fallback_to_raw": False}
    )
    with pytest.raises(RuntimeError):
        formatter.run_waveform(_waveform(2), SAMPLE_RATE)


def test_correction_disabled_returns_raw_text_without_calling_gemma():
    formatter = _formatter([(0.0, 1.0)], ["one"], corrector=None)
    segment = formatter.run_waveform(_waveform(2), SAMPLE_RATE).segments[0]
    assert segment.text == "one"
    assert segment.used_raw_fallback is False
    assert segment.correction_latency_s == 0.0


def test_silent_segment_never_reaches_gemma():
    formatter = _formatter([(0.0, 1.0), (2.0, 3.0)], ["", "two"])
    transcript = formatter.run_waveform(_waveform(5), SAMPLE_RATE)
    assert formatter.corrector.seen == ["two"]
    assert transcript.text == "TWO"


def test_no_speech_gives_an_empty_transcript_not_an_error():
    formatter = _formatter([], [])
    transcript = formatter.run_waveform(_waveform(3), SAMPLE_RATE)
    assert len(transcript) == 0
    assert transcript.text == ""


def test_wrong_sample_rate_is_refused():
    formatter = _formatter([(0.0, 1.0)], ["one"])
    with pytest.raises(ValueError, match="target_sample_rate"):
        formatter.run_waveform(_waveform(2), 44100)


def test_disabled_correction_builds_no_corrector():
    config = load_pipeline_config({"correction": {"enabled": False}})
    assert SpeechFormatter(config, log_level="WARNING").corrector is None


def test_a_run_saves_both_transcripts_and_reports_where(tmp_path):
    formatter = _formatter(
        [(0.0, 1.0), (2.0, 3.0)],
        ["salam", "khuda hafiz"],
        output={"save": True, "directory": str(tmp_path)},
    )

    formatter.run_waveform(_waveform(5), SAMPLE_RATE, source="clip.m4a")

    saved = formatter.saved_files
    assert saved.raw.read_text(encoding="utf-8") == "salam\nkhuda hafiz\n"
    assert saved.corrected.read_text(encoding="utf-8") == "SALAM\nKHUDA HAFIZ\n"
    assert saved.json.exists()


def test_saved_files_is_empty_before_any_run():
    assert not _formatter([], []).saved_files


def test_asr_runs_once_for_the_whole_recording_not_once_per_segment():
    """The batching win depends on a single ASR call covering every segment."""
    formatter = _formatter([(0.0, 1.0), (2.0, 3.0), (4.0, 5.0)], ["a", "b", "c"])

    formatter.run_waveform(_waveform(6), SAMPLE_RATE)

    assert formatter.transcriber.batch_calls == 1


def test_a_language_passed_to_run_reaches_the_transcriber():
    formatter = _formatter([(0.0, 1.0)], ["one"])
    formatter.run_waveform(_waveform(2), SAMPLE_RATE, language="hi")
    assert formatter.transcriber.languages_asked == ["hi"]


def test_omitting_the_language_asks_for_detection():
    formatter = _formatter([(0.0, 1.0)], ["one"])
    formatter.run_waveform(_waveform(2), SAMPLE_RATE)
    assert formatter.transcriber.languages_asked == ["auto"]


def test_a_bad_language_fails_before_any_audio_is_processed():
    from speech_formatter.asr import LanguageError

    formatter = _formatter([(0.0, 1.0)], ["one"])
    with pytest.raises(LanguageError):
        formatter.run_waveform(_waveform(2), SAMPLE_RATE, language="klingon")

    assert formatter.transcriber.batch_calls == 0


def test_asr_time_is_shared_across_segments():
    formatter = _formatter([(0.0, 1.0), (2.0, 3.0)], ["a", "b"])
    transcript = formatter.run_waveform(_waveform(4), SAMPLE_RATE)

    # Batched ASR has no per-segment timing, so the call total is amortised.
    latencies = [seg.asr_latency_s for seg in transcript]
    assert len(set(latencies)) == 1
    assert all(x >= 0 for x in latencies)
