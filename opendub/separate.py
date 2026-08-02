"""Vocals/background separation via Demucs, so music and SFX survive under the dub."""

from pathlib import Path


def separate(wav: str | Path, out_dir: str | Path) -> tuple[Path, Path]:
    """Split wav into (vocals, background). Requires the 'separate' extra: pip install opendub[separate]."""
    try:
        import demucs.separate  # noqa: F401
    except ImportError:
        raise RuntimeError(
            "demucs not installed. Run: pip install opendub[separate]"
        ) from None

    wav, out_dir = Path(wav), Path(out_dir)
    # --two-stems=vocals produces exactly vocals.wav + no_vocals.wav
    demucs.separate.main(
        ["--two-stems", "vocals", "-n", "htdemucs", "-o", str(out_dir), str(wav)]
    )
    stem_dir = out_dir / "htdemucs" / wav.stem
    vocals, background = stem_dir / "vocals.wav", stem_dir / "no_vocals.wav"
    if not vocals.exists() or not background.exists():
        raise RuntimeError(f"demucs did not produce expected stems in {stem_dir}")
    return vocals, background
