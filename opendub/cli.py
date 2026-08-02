"""opendub CLI: dub any audio/video into another language, fully offline.

    opendub input.mp4 --to es -o out.mp4
"""

import argparse
import sys
import tempfile
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="opendub", description=__doc__)
    p.add_argument("input", help="input audio or video file")
    p.add_argument("--to", required=True, dest="tgt", help="target language (ISO 639-1, e.g. es)")
    p.add_argument("--from", dest="src", default=None,
                   help="source language; auto-detected if omitted")
    p.add_argument("--model", default="small", help="whisper model size (default: small)")
    p.add_argument("-o", "--output", default=None, help="output path (default: <input>.<to>.<ext>)")
    p.add_argument("--separate", action="store_true",
                   help="keep music/SFX under the dub via Demucs (needs: pip install opendub[separate])")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    inp = Path(args.input)
    if not inp.exists():
        print(f"error: {inp} not found", file=sys.stderr)
        return 1
    out = Path(args.output) if args.output else inp.with_suffix(f".{args.tgt}{inp.suffix}")

    # imports here so --help stays instant
    from pydub import AudioSegment

    from opendub.audio import extract_audio, mux
    from opendub.timing import mixdown, plan
    from opendub.transcribe import transcribe
    from opendub.translate import translate
    from opendub.tts import cut_reference, synthesize

    with tempfile.TemporaryDirectory(prefix="opendub-") as td:
        tmp = Path(td)

        print("[1/5] extracting audio...")
        wav = extract_audio(inp, tmp / "source.wav")
        total = len(AudioSegment.from_file(wav)) / 1000

        background = None
        if args.separate:
            print("      separating vocals from background (demucs)...")
            from opendub.separate import separate

            wav, background = separate(wav, tmp / "stems")

        print(f"[2/5] transcribing (whisper {args.model})...")
        segments, detected = transcribe(wav, model_size=args.model, lang=args.src)
        if not segments:
            print("error: no speech found", file=sys.stderr)
            return 1
        src = args.src or detected
        print(f"      {len(segments)} segments, language: {src}")

        print(f"[3/5] translating {src} -> {args.tgt}...")
        ref = cut_reference(wav, segments, tmp / "ref.wav")  # cut BEFORE text is replaced
        segments = translate(segments, src, args.tgt)

        print("[4/5] synthesizing voice...")
        clips = synthesize(segments, ref, args.tgt, cache_dir=tmp / "tts")
        durations = [len(AudioSegment.from_file(c)) / 1000 for c in clips]

        print("[5/5] fitting timing + muxing...")
        placements = plan(segments, durations, total)
        overflows = sum(p.overflow for p in placements)
        if overflows:
            print(f"      warning: {overflows} segment(s) exceed 1.3x stretch and may sound fast")
        dubbed = mixdown(placements, clips, total, tmp / "dubbed.wav", background=background)
        mux(inp, dubbed, out)

    print(f"done: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
