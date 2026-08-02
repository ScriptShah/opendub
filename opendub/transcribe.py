"""Speech-to-text with timestamps via faster-whisper."""

from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[tuple[float, float, str]] = field(default_factory=list)  # (start, end, word)


def transcribe(
    wav: str | Path,
    model_size: str = "small",
    lang: str | None = None,
    device: str = "auto",
) -> tuple[list[Segment], str]:
    """Transcribe wav. Returns (segments, detected_language).

    lang=None auto-detects. Model downloads once to the HF cache.
    """
    from faster_whisper import WhisperModel  # lazy: heavy import

    model = WhisperModel(model_size, device=device, compute_type="auto")
    raw, info = model.transcribe(str(wav), language=lang, word_timestamps=True, vad_filter=True)
    segments = [
        Segment(
            start=s.start,
            end=s.end,
            text=s.text.strip(),
            words=[(w.start, w.end, w.word) for w in (s.words or [])],
        )
        for s in raw
        if s.text.strip()
    ]
    return normalize(segments), info.language


def normalize(segments: list[Segment]) -> list[Segment]:
    """Sort and clamp so segments are monotonic and never overlap."""
    segments = sorted(segments, key=lambda s: s.start)
    for prev, cur in pairwise(segments):
        prev.end = min(prev.end, cur.start)
    return [s for s in segments if s.end > s.start]
