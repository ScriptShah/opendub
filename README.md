# opendub

Offline, open-source dubbing: any language → any language. No API keys, no subscriptions, no cloud. Model weights download once from public Hugging Face repos, then everything runs on your machine.

## Pipeline

```
input.mp4
  │ ffmpeg              extract 16 kHz mono wav
  ▼
faster-whisper          speech → timestamped segments (auto language detect)
  ▼
NLLB-200                translate segment text, timings untouched
  ▼
XTTS-v2                 synthesize each segment, cloning the original voice
  ▼
timing fit              place at original timestamps, stretch ≤1.3x if needed
  │ ffmpeg              mux dubbed track back into the video
  ▼
out.mp4
```

## Usage

```
opendub input.mp4 --to es -o out.mp4
```

## Requirements

- Python ≥ 3.10, `ffmpeg` on PATH
- ~4 GB disk for models; GPU optional (CPU works, slower)

## License note

The **code** is MIT. Two model weights are free but **non-commercial**:
NLLB-200 (CC-BY-NC-4.0) and XTTS-v2 (Coqui CPML). For a fully permissive
stack, swap in OPUS-MT (Apache-2.0) and Piper (MIT) — tracked in issues.

## Status

Under construction — one pipeline step per PR. See the [issues](../../issues).
