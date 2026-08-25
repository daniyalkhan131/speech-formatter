"""End-to-end demo: one audio file through all four stages, segment by segment.

Run:  python examples/run_pipeline.py [AUDIO_PATH]

Importing ``_common`` puts ``src/`` on sys.path, so this works without
``pip install -e .``.
"""

from __future__ import annotations

import sys

from _common import DEFAULT_AUDIO, show_transcript

from speech_formatter import SpeechFormatter

audio_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_AUDIO

formatter = SpeechFormatter()          # VAD, Whisper and Gemma all load lazily
transcript = formatter.run(audio_path)

show_transcript(transcript)
