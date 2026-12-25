"""Prepare a clean mono 24 kHz WAV reference clip from raw interview media."""

from __future__ import annotations

import os
from pathlib import Path

# Enforce D: drive caches and temp paths before any further operations.
_CACHE_ROOT = Path(r"D:\SamanthaVoice\.cache")
os.environ["PIP_CACHE_DIR"] = str(_CACHE_ROOT / "pip")
os.environ["HF_HOME"] = str(_CACHE_ROOT / "huggingface")
os.environ["TORCH_HOME"] = str(_CACHE_ROOT / "torch")
os.environ["TEMP"] = str(_CACHE_ROOT / "tmp")
os.environ["TMP"] = str(_CACHE_ROOT / "tmp")

import argparse
import shutil
import subprocess
import sys

ROOT_DIR = Path(r"D:\SamanthaVoice")
RAW_DIR = ROOT_DIR / "raw"
DEFAULT_OUT = ROOT_DIR / "input" / "reference.wav"
MIN_DURATION_SEC = 5.0
MAX_DURATION_SEC = 12.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract and clean a 5-12s mono 24 kHz WAV reference clip via FFmpeg."
    )
    parser.add_argument(
        "--src",
        required=True,
        help="Source audio/video file path (or filename inside D:\\SamanthaVoice\\raw).",
    )
    parser.add_argument(
        "--start",
        default="00:00:00",
        help="Start timestamp for FFmpeg (e.g. 00:00:12). Default: 00:00:00.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=8.0,
        help="Clip duration in seconds (must be between 5 and 12). Default: 8.",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help=f"Output WAV path. Default: {DEFAULT_OUT}",
    )
    return parser.parse_args()


def resolve_source(src_arg: str) -> Path:
    src_path = Path(src_arg)
    if src_path.is_file():
        return src_path
    fallback = RAW_DIR / src_arg
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(
        f"Source media not found: {src_arg} (also checked {fallback})"
    )


def main() -> int:
    args = parse_args()

    if not (MIN_DURATION_SEC <= args.duration <= MAX_DURATION_SEC):
        print(
            f"Error: --duration must be between {MIN_DURATION_SEC:g} and "
            f"{MAX_DURATION_SEC:g} seconds (got {args.duration:g}).",
            file=sys.stderr,
        )
        return 2

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        print(
            "Error: 'ffmpeg' was not found on PATH. Install it (e.g. winget install Gyan.FFmpeg) and retry.",
            file=sys.stderr,
        )
        return 1

    try:
        src_path = resolve_source(args.src)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    (_CACHE_ROOT / "tmp").mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss",
        str(args.start),
        "-t",
        f"{args.duration:g}",
        "-i",
        str(src_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "24000",
        "-c:a",
        "pcm_s16le",
        "-af",
        "highpass=f=80,lowpass=f=11000,afftdn,loudnorm",
        str(out_path),
    ]

    print(f"Source   : {src_path}")
    print(f"Window   : start={args.start}, duration={args.duration:g}s")
    print(f"Output   : {out_path}")
    print("Running FFmpeg...")

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        print(f"Error: FFmpeg exited with status {exc.returncode}.", file=sys.stderr)
        return exc.returncode or 1

    size_kb = out_path.stat().st_size / 1024.0
    print(f"Prepared clean reference clip: {out_path} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
