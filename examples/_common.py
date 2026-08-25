"""Shared bits for the examples: import path, sample audio, result printing.

Importing this module makes ``src/`` importable, so the examples run with
``python examples/run_pipeline.py`` even without ``pip install -e .``.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Any audio file works — wav, mp3, m4a, flac, ogg...
# Point the examples at your own with a CLI argument.
DEFAULT_AUDIO = str(PROJECT_ROOT / "data" / "Umar.wav")


def show_transcript(transcript) -> None:
    """Print a Transcript segment by segment, raw text next to the correction."""
    from speech_formatter import format_summary

    for seg in transcript:
        flag = "  [raw fallback]" if seg.used_raw_fallback else ""
        print(f"\n=== segment {seg.index}: {seg.start_s:.2f}s -> {seg.end_s:.2f}s "
              f"({seg.duration_s:.1f}s, {seg.language}){flag} ===")
        print(f"  whisper : {seg.raw_text}")
        print(f"  english : {seg.text}")
        print(f"  -- asr {seg.asr_latency_s:.1f}s / gemma {seg.correction_latency_s:.1f}s")

    print("\n=== full transcript ===")
    print(transcript.text)
    print(f"\n-- {format_summary(transcript)}")
