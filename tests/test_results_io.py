"""Scratch output: what gets written, and that a rerun replaces it."""

from __future__ import annotations

import json

import pytest

from speech_formatter.config import ConfigError, load_pipeline_config
from speech_formatter.results_io import save_results
from speech_formatter.types import SegmentResult, Transcript


def _transcript(pairs, source="clip.m4a") -> Transcript:
    return Transcript(
        source=source,
        segments=[
            SegmentResult(
                index=i,
                start_s=float(i),
                end_s=float(i) + 1.0,
                raw_text=raw,
                corrected_text=corrected,
                language="ur",
            )
            for i, (raw, corrected) in enumerate(pairs)
        ],
        audio_duration_s=float(len(pairs)),
    )


def _cfg(tmp_path, **overrides):
    output = {"directory": str(tmp_path), **overrides}
    return load_pipeline_config({"output": output}).output


def test_writes_whisper_and_gemma_to_separate_files(tmp_path):
    transcript = _transcript([("salam", "hello"), ("khuda hafiz", "goodbye")])
    cfg = _cfg(tmp_path)

    saved = save_results(transcript, cfg)

    assert saved.raw.read_text(encoding="utf-8") == "salam\nkhuda hafiz\n"
    assert saved.corrected.read_text(encoding="utf-8") == "hello\ngoodbye\n"
    assert saved.raw != saved.corrected


def test_json_carries_the_per_segment_detail(tmp_path):
    saved = save_results(_transcript([("salam", "hello")]), _cfg(tmp_path))

    data = json.loads(saved.json.read_text(encoding="utf-8"))
    assert data["segment_count"] == 1
    assert data["text"] == "hello"
    assert data["segments"][0]["raw_text"] == "salam"
    assert data["segments"][0]["language"] == "ur"


def test_a_second_run_replaces_the_first(tmp_path):
    cfg = _cfg(tmp_path)
    save_results(_transcript([("first raw", "FIRST")]), cfg)
    saved = save_results(_transcript([("second raw", "SECOND")]), cfg)

    # Replaced, not appended: no trace of the earlier run survives.
    assert saved.raw.read_text(encoding="utf-8") == "second raw\n"
    assert saved.corrected.read_text(encoding="utf-8") == "SECOND\n"
    assert "first" not in saved.corrected.read_text(encoding="utf-8").lower()


def test_a_shorter_second_run_does_not_leave_a_tail(tmp_path):
    """Truncation, not overwrite-in-place — the classic bug this guards."""
    cfg = _cfg(tmp_path)
    save_results(_transcript([("a", "AAAA"), ("b", "BBBB"), ("c", "CCCC")]), cfg)
    saved = save_results(_transcript([("a", "AA")]), cfg)

    assert saved.corrected.read_text(encoding="utf-8") == "AA\n"


def test_files_land_in_the_configured_directory_which_is_created(tmp_path):
    target = tmp_path / "nested" / "results"
    saved = save_results(_transcript([("x", "X")]), _cfg(target))

    assert target.is_dir()
    assert all(p.parent == target for p in saved)


def test_save_disabled_writes_nothing(tmp_path):
    saved = save_results(_transcript([("x", "X")]), _cfg(tmp_path, save=False))

    assert not saved
    assert list(saved) == []
    assert list(tmp_path.iterdir()) == []


def test_json_can_be_skipped_while_the_txt_files_are_kept(tmp_path):
    saved = save_results(_transcript([("x", "X")]), _cfg(tmp_path, json_filename=None))

    assert saved.json is None
    assert saved.raw.exists() and saved.corrected.exists()
    assert not any(p.suffix == ".json" for p in tmp_path.iterdir())


def test_empty_transcript_still_writes_empty_files(tmp_path):
    saved = save_results(_transcript([]), _cfg(tmp_path))
    assert saved.raw.read_text(encoding="utf-8") == "\n"


def test_relative_directory_resolves_against_the_project_root():
    cfg = load_pipeline_config().output
    resolved = cfg.resolve_directory()

    assert resolved.is_absolute()
    # Independent of the current working directory.
    assert resolved.name == "data"


def test_the_two_txt_filenames_must_differ():
    with pytest.raises(ConfigError, match="must differ"):
        load_pipeline_config({"output": {"corrected_filename": "whisper_raw.txt"}})


@pytest.mark.parametrize("bad", ["sub/dir/out.txt", "../escape.txt"])
def test_filenames_may_not_be_paths(bad):
    with pytest.raises(ConfigError, match="bare filename"):
        load_pipeline_config({"output": {"raw_filename": bad}})


def test_empty_directory_is_rejected():
    with pytest.raises(ConfigError, match="output.directory"):
        load_pipeline_config({"output": {"directory": ""}})
