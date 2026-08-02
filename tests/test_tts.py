import shutil
import subprocess

import pytest

from opendub.transcribe import Segment
from opendub.tts import cache_key, cut_reference

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")


@pytest.fixture
def tone(tmp_path):
    out = tmp_path / "tone.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=10", str(out)],
        check=True, capture_output=True,
    )
    return out


def test_cut_reference_uses_longest_segment(tone, tmp_path):
    segs = [Segment(0.0, 1.0, "short"), Segment(2.0, 9.5, "long one")]
    ref = cut_reference(tone, segs, tmp_path / "ref.wav")
    from pydub import AudioSegment

    dur = len(AudioSegment.from_file(ref)) / 1000
    assert 5.5 < dur < 6.5  # clamped to ~6s, cut from the 7.5s segment


def test_cache_key_changes_with_inputs(tone):
    a = cache_key("hola", "es", tone)
    assert a == cache_key("hola", "es", tone)
    assert a != cache_key("hola!", "es", tone)
    assert a != cache_key("hola", "fr", tone)
