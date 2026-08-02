"""Per-segment TTS with Coqui XTTS-v2 (CPML — non-commercial). Clones the source voice."""

import hashlib
from pathlib import Path

from opendub.transcribe import Segment

XTTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
REF_SECONDS = 6.0


def cut_reference(wav: str | Path, segments: list[Segment], out: str | Path) -> Path:
    """Cut a ~6s clean-speech reference clip for voice cloning.

    Uses the longest transcribed segment — it is speech by definition.
    """
    from pydub import AudioSegment

    longest = max(segments, key=lambda s: s.end - s.start)
    start_ms = int(longest.start * 1000)
    end_ms = int(min(longest.end, longest.start + REF_SECONDS) * 1000)
    audio = AudioSegment.from_file(wav)[start_ms:end_ms]
    out = Path(out)
    audio.export(out, format="wav")
    return out


def cache_key(text: str, lang: str, ref_wav: Path) -> str:
    h = hashlib.sha256()
    h.update(text.encode())
    h.update(lang.encode())
    h.update(ref_wav.read_bytes())
    return h.hexdigest()[:16]


def synthesize(
    segments: list[Segment],
    ref_wav: str | Path,
    tgt_lang: str,
    cache_dir: str | Path,
) -> list[Path]:
    """Synthesize each segment. Returns one wav path per segment, cached by content."""
    from TTS.api import TTS  # lazy: heavy import

    ref_wav, cache_dir = Path(ref_wav), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tts = None
    paths = []
    for seg in segments:
        out = cache_dir / f"{cache_key(seg.text, tgt_lang, ref_wav)}.wav"
        if not out.exists():
            if tts is None:  # load the model only if something is uncached
                tts = TTS(XTTS_MODEL)
            tts.tts_to_file(
                text=seg.text, speaker_wav=str(ref_wav), language=tgt_lang, file_path=str(out)
            )
        paths.append(out)
    return paths
