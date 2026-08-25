"""Each stage on its own — useful when tuning one of them in isolation.

Run:  python examples/02_stages_separately.py [AUDIO_PATH]
"""

from __future__ import annotations

import sys

from _common import DEFAULT_AUDIO

from speech_formatter import (
    GemmaCorrector,
    SileroSegmenter,
    WhisperTranscriber,
    get_pipeline_config,
    load_audio,
)

audio_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_AUDIO
config = get_pipeline_config()

# 0. decode -> mono float32 @ 16 kHz
audio = load_audio(audio_path, config.audio)
print(f"audio: {audio.duration_s:.1f}s at {audio.sample_rate} Hz")

# 1. VAD -> segments, none longer than vad.max_speech_duration_s
segments = SileroSegmenter(config.vad).segment(audio.waveform, audio.sample_rate)
for seg in segments:
    print(f"  {seg}")
assert all(seg.duration_s <= config.vad.max_speech_duration_s + 0.5 for seg in segments)

# 2. Whisper on the first segment only
transcriber = WhisperTranscriber(config.asr)
asr = transcriber.transcribe(segments[0])
print(f"\nwhisper ({asr.language}, p={asr.language_probability:.2f}): {asr.text}")

# 3. Gemma correction of that one transcript
corrector = GemmaCorrector(config.correction)
print(f"\ngemma: {corrector.correct(asr.text)}")
