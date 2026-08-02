"""Fit dubbed clips to original timings and mix down.

Translated speech runs 10-40% longer than the source. Rules:
1. Every clip is placed at its ORIGINAL start timestamp — never concatenated.
2. A clip that overruns the gap to the next segment is time-stretched, up to MAX_STRETCH.
3. Beyond MAX_STRETCH the segment is flagged; the caller should re-translate it shorter.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from opendub.transcribe import Segment

MAX_STRETCH = 1.3
log = logging.getLogger(__name__)


@dataclass
class Placement:
    start: float          # seconds, original segment start
    clip: Path
    stretch: float        # 1.0 = untouched, >1 = sped up by this factor
    overflow: bool        # True if even MAX_STRETCH could not fit it


def plan(segments: list[Segment], durations: list[float], total: float) -> list[Placement]:
    """Decide stretch per clip. Pure logic, no audio touched.

    durations[i] is the synthesized length of clip i in seconds.
    total is the length of the source audio.
    """
    placements = []
    for i, (seg, dur) in enumerate(zip(segments, durations, strict=True)):
        gap_end = segments[i + 1].start if i + 1 < len(segments) else total
        available = gap_end - seg.start
        if available <= 0:  # degenerate; place unstretched and flag
            placements.append(Placement(seg.start, Path(), 1.0, True))
            continue
        stretch = dur / available
        if stretch <= 1.0:
            placements.append(Placement(seg.start, Path(), 1.0, False))
        elif stretch <= MAX_STRETCH:
            placements.append(Placement(seg.start, Path(), stretch, False))
        else:
            log.warning(
                "segment %d at %.1fs needs %.2fx stretch (max %.1fx): %r — re-translate shorter",
                i, seg.start, stretch, MAX_STRETCH, seg.text[:60],
            )
            placements.append(Placement(seg.start, Path(), MAX_STRETCH, True))
    return placements


def mixdown(
    placements: list[Placement],
    clips: list[Path],
    total: float,
    out: str | Path,
    background: str | Path | None = None,
) -> Path:
    """Render the dubbed track: clips at their timestamps over background (or silence)."""
    from pydub import AudioSegment

    if background:
        base = AudioSegment.from_file(background)[: int(total * 1000)]
    else:
        base = AudioSegment.silent(duration=int(total * 1000), frame_rate=24000)

    for p, clip in zip(placements, clips, strict=True):
        audio = AudioSegment.from_file(clip)
        if p.stretch > 1.0:
            audio = _stretch(audio, p.stretch)
        base = base.overlay(audio, position=int(p.start * 1000))

    out = Path(out)
    base.export(out, format="wav")
    return out


def _stretch(audio, factor: float):
    """Pitch-preserving speed-up via ffmpeg atempo (0.5-2.0 per pass covers our <=1.3x)."""
    import subprocess
    import tempfile

    from pydub import AudioSegment

    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "in.wav", Path(td) / "out.wav"
        audio.export(src, format="wav")
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src), "-filter:a", f"atempo={factor}", str(dst)],
            check=True, capture_output=True,
        )
        return AudioSegment.from_file(dst)
