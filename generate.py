"""CPU-only OpenVoice v2 + MeloTTS (Indian English) voice-cloning runner."""

from __future__ import annotations

import os
from pathlib import Path

# Enforce D: drive caches and temp directories BEFORE importing ML libraries.
_ROOT_DIR = Path(r"D:\SamanthaVoice")
_CACHE_DIR = _ROOT_DIR / ".cache"
for _sub in ("pip", "huggingface", "torch", "tmp", "nltk_data"):
    (_CACHE_DIR / _sub).mkdir(parents=True, exist_ok=True)

os.environ["PIP_CACHE_DIR"] = str(_CACHE_DIR / "pip")
os.environ["HF_HOME"] = str(_CACHE_DIR / "huggingface")
os.environ["TORCH_HOME"] = str(_CACHE_DIR / "torch")
os.environ["TEMP"] = str(_CACHE_DIR / "tmp")
os.environ["TMP"] = str(_CACHE_DIR / "tmp")
os.environ["NLTK_DATA"] = str(_CACHE_DIR / "nltk_data")
os.environ["NLTK_ALLOW_PROXIED_URLOPEN"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"

# Use offline mode automatically once required HF repos are already cached on D:
_HF_HUB_CACHE = _CACHE_DIR / "huggingface" / "hub"
_REQUIRED_HF_REPOS = (
    "models--bert-base-uncased",
    "models--myshell-ai--MeloTTS-English",
    "models--M4869--WavMark",
)
if all((_HF_HUB_CACHE / repo).is_dir() for repo in _REQUIRED_HF_REPOS):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import gc
import sys
import time

import torch

OPENVOICE_DIR = _ROOT_DIR / "OpenVoice"
CKPT_DIR = OPENVOICE_DIR / "checkpoints_v2"
CONVERTER_CONFIG = CKPT_DIR / "converter" / "config.json"
CONVERTER_CKPT = CKPT_DIR / "converter" / "checkpoint.pth"
BASE_SES_DIR = CKPT_DIR / "base_speakers" / "ses"
DEFAULT_REF = _ROOT_DIR / "input" / "reference.wav"
DEFAULT_OUT = _ROOT_DIR / "output" / "out.wav"
TMP_BASE_WAV = _CACHE_DIR / "tmp" / "base.wav"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthesize speech in Indian English and clone target tone color on CPU."
    )
    parser.add_argument(
        "--text",
        required=True,
        help="Short sentence to synthesize (keep <= 25 words for fast CPU generation).",
    )
    parser.add_argument(
        "--ref",
        default=str(DEFAULT_REF),
        help=f"Path to clean reference WAV clip. Default: {DEFAULT_REF}",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help=f"Output WAV file path. Default: {DEFAULT_OUT}",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.95,
        help="MeloTTS speaking speed multiplier. Default: 0.95.",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=0.3,
        help="ToneColorConverter tau parameter. Default: 0.3.",
    )
    return parser.parse_args()


def select_indian_english_speaker(spk2id: dict[str, int]) -> tuple[str, int]:
    """Select Indian English speaker key from model.hps.data.spk2id at runtime."""
    if not spk2id:
        raise RuntimeError("MeloTTS model.hps.data.spk2id is empty.")

    for key, sid in spk2id.items():
        if key.upper().replace("-", "_") == "EN_INDIA":
            return key, sid

    fallback_key = next(iter(spk2id))
    fallback_id = spk2id[fallback_key]
    print(
        f"[WARN] Indian English speaker key ('EN_INDIA'/'EN-INDIA') not found in "
        f"{list(spk2id.keys())}; falling back to '{fallback_key}' (id={fallback_id})."
    )
    return fallback_key, fallback_id


def resolve_base_se_path(speaker_key: str) -> Path:
    """Resolve matching base speaker embedding .pth inside checkpoints_v2/base_speakers/ses/."""
    normalized = speaker_key.lower().replace("_", "-")
    candidate = BASE_SES_DIR / f"{normalized}.pth"
    if candidate.is_file():
        return candidate

    # Case-insensitive scan fallback in case of unexpected filename casing.
    for path in BASE_SES_DIR.glob("*.pth"):
        if path.stem.lower().replace("_", "-") == normalized:
            return path

    default_se = BASE_SES_DIR / "en-default.pth"
    if default_se.is_file():
        print(
            f"[WARN] Base speaker embedding '{candidate.name}' not found; "
            f"falling back to '{default_se.name}'."
        )
        return default_se

    raise FileNotFoundError(f"No matching base speaker embedding found in {BASE_SES_DIR}")


def main() -> int:
    start_time = time.perf_counter()
    args = parse_args()

    text = args.text.strip()
    if not text:
        print("Error: --text cannot be empty.", file=sys.stderr)
        return 2

    word_count = len(text.split())
    if word_count > 25:
        print(
            f"[WARN] Input text has {word_count} words (> 25). "
            "Shorter sentences are recommended for fast CPU generation."
        )

    ref_path = Path(args.ref)
    if not ref_path.is_file():
        print(
            f"Error: Reference WAV not found: {ref_path}\n"
            "Run prepare_ref.py first or pass --ref <path-to-clean-wav>.",
            file=sys.stderr,
        )
        return 1

    for required in (CONVERTER_CONFIG, CONVERTER_CKPT, BASE_SES_DIR):
        if not required.exists():
            print(f"Error: Missing OpenVoice v2 checkpoint asset: {required}", file=sys.stderr)
            return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    TMP_BASE_WAV.parent.mkdir(parents=True, exist_ok=True)

    device = "cpu"
    torch.set_num_threads(4)

    # Late imports after env vars and thread settings are configured.
    print("[0/3] Loading speech synthesis & conversion libraries...", flush=True)
    from melo.api import TTS
    from openvoice.api import ToneColorConverter

    print("[1/3] Synthesizing base speech with MeloTTS (CPU, threads=4)...")
    tts = TTS(language="EN", device=device)
    spk2id = dict(tts.hps.data.spk2id)
    speaker_key, speaker_id = select_indian_english_speaker(spk2id)
    base_se_path = resolve_base_se_path(speaker_key)
    print(f"      Available EN speakers : {list(spk2id.keys())}")
    print(f"      Selected speaker      : {speaker_key} (id={speaker_id})")
    print(f"      Base speaker SE       : {base_se_path}")

    tts.tts_to_file(
        text=text,
        speaker_id=speaker_id,
        output_path=str(TMP_BASE_WAV),
        speed=args.speed,
        quiet=True,
    )

    # Free MeloTTS + BERT memory before loading ToneColorConverter (8 GB RAM friendly).
    del tts
    gc.collect()

    print("[2/3] Loading ToneColorConverter and target speaker embedding...")
    converter = ToneColorConverter(str(CONVERTER_CONFIG), device=device)
    converter.load_ckpt(str(CONVERTER_CKPT))

    source_se = torch.load(str(base_se_path), map_location=device, weights_only=True)

    se_cache_path = Path(f"{ref_path}.se.pth")
    if se_cache_path.is_file() and se_cache_path.stat().st_mtime >= ref_path.stat().st_mtime:
        print(f"      Using cached target SE: {se_cache_path}")
        target_se = torch.load(str(se_cache_path), map_location=device, weights_only=True)
    else:
        print(f"      Extracting target SE  : {ref_path} -> {se_cache_path}")
        target_se = converter.extract_se([str(ref_path)], se_save_path=str(se_cache_path))

    gc.collect()

    print(f"[3/3] Converting tone color (tau={args.tau:g})...")
    converter.convert(
        audio_src_path=str(TMP_BASE_WAV),
        src_se=source_se,
        tgt_se=target_se,
        output_path=str(out_path),
        tau=args.tau,
        message="@MyShell",
    )

    del converter
    gc.collect()

    elapsed = time.perf_counter() - start_time
    print(f"Done in {elapsed:.2f}s -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
