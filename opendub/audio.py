"""Audio extraction and muxing via ffmpeg."""

import shutil
import subprocess
from pathlib import Path


def _ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError("ffmpeg not found on PATH. Install it: https://ffmpeg.org/download.html")
    return path


def _run(args: list[str]) -> None:
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr[-2000:]}")


def extract_audio(input_path: str | Path, out_wav: str | Path | None = None) -> Path:
    """Extract 16 kHz mono wav (ASR-ready) from any audio/video file."""
    input_path = Path(input_path)
    out_wav = Path(out_wav) if out_wav else input_path.with_suffix(".16k.wav")
    _run([_ffmpeg(), "-y", "-i", str(input_path), "-vn", "-ac", "1", "-ar", "16000", str(out_wav)])
    return out_wav


def mux(video_path: str | Path, dubbed_wav: str | Path, out_path: str | Path) -> Path:
    """Replace the audio track of video_path with dubbed_wav.

    If video_path has no video stream (audio-only input), just encode the wav.
    """
    video_path, out_path = Path(video_path), Path(out_path)
    if _has_video(video_path):
        _run([_ffmpeg(), "-y", "-i", str(video_path), "-i", str(dubbed_wav),
              "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", str(out_path)])
    else:
        _run([_ffmpeg(), "-y", "-i", str(dubbed_wav), str(out_path)])
    return out_path


def _has_video(path: Path) -> bool:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:  # ponytail: no ffprobe -> assume video; mux fails loudly if wrong
        return True
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v", "-show_entries",
         "stream=codec_type", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=False,
    )
    return "video" in result.stdout
