import shutil
import subprocess
import wave

import pytest

from opendub.audio import extract_audio, mux

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")


@pytest.fixture
def tone(tmp_path):
    """2s 440 Hz tone, 44.1 kHz stereo."""
    out = tmp_path / "tone.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
         "-ac", "2", "-ar", "44100", str(out)],
        check=True, capture_output=True,
    )
    return out


def test_extract_is_16k_mono(tone, tmp_path):
    wav = extract_audio(tone, tmp_path / "out.wav")
    with wave.open(str(wav)) as w:
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
        assert 1.9 < w.getnframes() / 16000 < 2.1


def test_mux_audio_only_roundtrip(tone, tmp_path):
    out = mux(tone, tone, tmp_path / "out.m4a")
    assert out.exists() and out.stat().st_size > 1000
