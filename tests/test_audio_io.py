"""Decoding stage: containers, codecs, resampling. Fixtures are generated, not checked in."""

from __future__ import annotations

import numpy as np
import pytest

from speech_formatter.audio_io import AudioError, load_audio
from speech_formatter.config import load_pipeline_config

CFG = load_pipeline_config().audio
SOURCE_RATE = 44100
DURATION_S = 0.5


def _tone(sample_rate: int = SOURCE_RATE, seconds: float = DURATION_S) -> np.ndarray:
    """A 440 Hz tone — real signal, so codecs have something to encode."""
    t = np.linspace(0, seconds, int(sample_rate * seconds), endpoint=False)
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def _write_soundfile(path, waveform, sample_rate=SOURCE_RATE):
    import soundfile as sf

    sf.write(str(path), waveform, sample_rate)


def _write_pyav(path, waveform, codec, sample_rate=SOURCE_RATE):
    """Encode through PyAV, for the containers libsndfile cannot write."""
    import av

    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=sample_rate, layout="mono")
        frame = av.AudioFrame.from_ndarray(
            (waveform * 32767).astype(np.int16).reshape(1, -1), format="s16", layout="mono"
        )
        frame.sample_rate = sample_rate
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.mark.parametrize("suffix", ["wav", "flac", "ogg"])
def test_libsndfile_formats_load(tmp_path, suffix):
    path = tmp_path / f"clip.{suffix}"
    _write_soundfile(path, _tone())
    assert load_audio(path, CFG).waveform.size > 0


@pytest.mark.parametrize("suffix, codec", [("m4a", "aac"), ("mp4", "aac"), ("mp3", "mp3")])
def test_compressed_container_formats_load(tmp_path, suffix, codec):
    """m4a/mp4/aac are the formats libsndfile cannot open — PyAV handles them."""
    path = tmp_path / f"clip.{suffix}"
    _write_pyav(path, _tone(), codec)
    assert load_audio(path, CFG).waveform.size > 0


def test_decoded_audio_is_always_mono_float32_at_the_target_rate(tmp_path):
    path = tmp_path / "clip.wav"
    _write_soundfile(path, _tone(), sample_rate=SOURCE_RATE)

    loaded = load_audio(path, CFG)

    assert loaded.waveform.dtype == np.float32
    assert loaded.waveform.ndim == 1                       # mono
    assert loaded.sample_rate == CFG.target_sample_rate    # resampled from 44.1 kHz
    assert loaded.duration_s == pytest.approx(DURATION_S, abs=0.05)


def test_stereo_input_is_downmixed(tmp_path):
    import soundfile as sf

    mono = _tone()
    stereo = np.stack([mono, np.zeros_like(mono)], axis=-1)
    path = tmp_path / "stereo.wav"
    sf.write(str(path), stereo, SOURCE_RATE)

    assert load_audio(path, CFG).waveform.ndim == 1


def test_extension_does_not_decide_the_format(tmp_path):
    """Content is sniffed, so a mislabelled file still decodes."""
    path = tmp_path / "actually_a_wav.mp3"
    _write_soundfile(path, _tone())
    assert load_audio(path, CFG).waveform.size > 0


def test_missing_file_names_the_path(tmp_path):
    with pytest.raises(AudioError, match="not found"):
        load_audio(tmp_path / "nope.wav", CFG)


@pytest.mark.filterwarnings("ignore")  # this test deliberately drives the librosa fallback
def test_undecodable_file_reports_both_decoders(tmp_path):
    path = tmp_path / "garbage.wav"
    path.write_bytes(b"this is not audio")

    with pytest.raises(AudioError) as excinfo:
        load_audio(path, CFG)

    message = str(excinfo.value)
    assert "PyAV" in message and "librosa" in message
    assert "m4a" in message  # the known-good format list is included


def test_empty_file_is_rejected(tmp_path):
    path = tmp_path / "silent.wav"
    _write_soundfile(path, np.zeros(0, dtype=np.float32))

    with pytest.raises(AudioError, match="zero samples|could not decode"):
        load_audio(path, CFG)
