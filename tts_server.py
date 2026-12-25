"""Persistent local CPU-only OpenVoice v2 + MeloTTS HTTP server for ARIA."""

from __future__ import annotations

import os
from pathlib import Path

# Enforce D: drive caches and temp paths BEFORE importing ML libraries.
_ROOT_DIR = Path(r"D:\SamanthaVoice")
_CACHE_DIR = _ROOT_DIR / ".cache"
for _sub in ("pip", "huggingface", "torch", "tmp", "nltk_data", "source_se"):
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import threading
import time
from urllib.parse import parse_qs, urlparse
import uuid

import torch

OPENVOICE_DIR = _ROOT_DIR / "OpenVoice"
CKPT_DIR = OPENVOICE_DIR / "checkpoints_v2"
CONVERTER_CONFIG = CKPT_DIR / "converter" / "config.json"
CONVERTER_CKPT = CKPT_DIR / "converter" / "checkpoint.pth"
BASE_SES_DIR = CKPT_DIR / "base_speakers" / "ses"
DEFAULT_REF = _ROOT_DIR / "input" / "reference.wav"
SOURCE_SE_DIR = _CACHE_DIR / "source_se"
TMP_DIR = _CACHE_DIR / "tmp"


def _sanitize_tag(tag: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "_", (tag or "default").strip())
    return cleaned or "default"


def _select_indian_english_speaker(spk2id: dict[str, int]) -> tuple[str, int]:
    if not spk2id:
        raise RuntimeError("MeloTTS model.hps.data.spk2id is empty.")
    for key, sid in spk2id.items():
        if key.upper().replace("-", "_") == "EN_INDIA":
            return key, sid
    fallback_key = next(iter(spk2id))
    return fallback_key, spk2id[fallback_key]


def _resolve_base_se_path(speaker_key: str) -> Path:
    normalized = speaker_key.lower().replace("_", "-")
    candidate = BASE_SES_DIR / f"{normalized}.pth"
    if candidate.is_file():
        return candidate
    for path in BASE_SES_DIR.glob("*.pth"):
        if path.stem.lower().replace("_", "-") == normalized:
            return path
    default_se = BASE_SES_DIR / "en-default.pth"
    if default_se.is_file():
        return default_se
    raise FileNotFoundError(f"No matching base speaker embedding in {BASE_SES_DIR}")


class OpenVoiceEngine:
    """Holds MeloTTS (EN_INDIA) and OpenVoice v2 ToneColorConverter in memory on CPU."""

    def __init__(self, ref_path: Path = DEFAULT_REF, default_speed: float = 0.95, default_tau: float = 0.3):
        self.ref_path = Path(ref_path)
        self.default_speed = default_speed
        self.default_tau = default_tau
        self.device = "cpu"
        self.lock = threading.Lock()
        self.source_se_cache: dict[str, torch.Tensor] = {}

        torch.set_num_threads(int(os.getenv("ARIA_CPU_THREADS", "4")))

        from melo.api import TTS
        from openvoice.api import ToneColorConverter

        print("[OpenVoiceServer] Loading MeloTTS (EN, CPU)...", flush=True)
        self.tts = TTS(language="EN", device=self.device)
        spk2id = dict(self.tts.hps.data.spk2id)
        self.en_speaker_key, self.en_speaker_id = _select_indian_english_speaker(spk2id)
        base_se_path = _resolve_base_se_path(self.en_speaker_key)
        self.en_source_se = torch.load(str(base_se_path), map_location=self.device, weights_only=True)
        print(f"[OpenVoiceServer] EN speaker={self.en_speaker_key} (id={self.en_speaker_id}), SE={base_se_path.name}", flush=True)

        print("[OpenVoiceServer] Loading ToneColorConverter (CPU)...", flush=True)
        self.converter = ToneColorConverter(str(CONVERTER_CONFIG), device=self.device)
        self.converter.load_ckpt(str(CONVERTER_CKPT))

        self.target_se = self._load_or_extract_target_se()
        self._load_cached_source_ses()
        gc.collect()
        print("[OpenVoiceServer] Ready.", flush=True)

    def _load_or_extract_target_se(self) -> torch.Tensor:
        if not self.ref_path.is_file():
            raise FileNotFoundError(f"Reference WAV not found: {self.ref_path}")
        se_cache_path = Path(f"{self.ref_path}.se.pth")
        if se_cache_path.is_file() and se_cache_path.stat().st_mtime >= self.ref_path.stat().st_mtime:
            print(f"[OpenVoiceServer] Loaded cached target SE: {se_cache_path}", flush=True)
            return torch.load(str(se_cache_path), map_location=self.device, weights_only=True)
        print(f"[OpenVoiceServer] Extracting target SE from {self.ref_path}...", flush=True)
        return self.converter.extract_se([str(self.ref_path)], se_save_path=str(se_cache_path))

    def _load_cached_source_ses(self) -> None:
        for se_file in SOURCE_SE_DIR.glob("*.se.pth"):
            tag = se_file.name[:-7]  # strip .se.pth
            try:
                self.source_se_cache[tag] = torch.load(str(se_file), map_location=self.device, weights_only=True)
            except Exception as exc:
                print(f"[OpenVoiceServer] Skipping invalid cached source SE {se_file}: {exc}", flush=True)

    def reload_target_ref(self) -> None:
        with self.lock:
            self.target_se = self._load_or_extract_target_se()

    def register_source_wav(self, wav_bytes: bytes, source_tag: str) -> str:
        tag = _sanitize_tag(source_tag)
        se_path = SOURCE_SE_DIR / f"{tag}.se.pth"
        tmp_wav = TMP_DIR / f"src_reg_{uuid.uuid4().hex}.wav"
        try:
            tmp_wav.write_bytes(wav_bytes)
            with self.lock:
                src_se = self.converter.extract_se([str(tmp_wav)], se_save_path=str(se_path))
                self.source_se_cache[tag] = src_se
            return tag
        finally:
            try:
                tmp_wav.unlink(missing_ok=True)
            except OSError:
                pass

    def synthesize_english(self, text: str, speed: float | None = None, tau: float | None = None) -> bytes:
        clean = str(text or "").strip()
        if not clean:
            raise ValueError("Text cannot be empty.")
        spd = float(speed if speed is not None else self.default_speed)
        t_val = float(tau if tau is not None else self.default_tau)

        uid = uuid.uuid4().hex
        base_wav = TMP_DIR / f"tts_base_{uid}.wav"
        out_wav = TMP_DIR / f"tts_out_{uid}.wav"
        try:
            with self.lock:
                self.tts.tts_to_file(
                    text=clean,
                    speaker_id=self.en_speaker_id,
                    output_path=str(base_wav),
                    speed=spd,
                    quiet=True,
                )
                self.converter.convert(
                    audio_src_path=str(base_wav),
                    src_se=self.en_source_se,
                    tgt_se=self.target_se,
                    output_path=str(out_wav),
                    tau=t_val,
                    message="@MyShell",
                )
            return out_wav.read_bytes()
        finally:
            for p in (base_wav, out_wav):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

    def convert_wav(self, wav_bytes: bytes, source_tag: str = "tiny_tts_tamil", tau: float | None = None) -> bytes:
        if not wav_bytes:
            raise ValueError("Empty WAV payload.")
        tag = _sanitize_tag(source_tag)
        t_val = float(tau if tau is not None else self.default_tau)

        uid = uuid.uuid4().hex
        src_wav = TMP_DIR / f"conv_src_{uid}.wav"
        out_wav = TMP_DIR / f"conv_out_{uid}.wav"
        try:
            src_wav.write_bytes(wav_bytes)
            with self.lock:
                src_se = self.source_se_cache.get(tag)
                if src_se is None:
                    se_path = SOURCE_SE_DIR / f"{tag}.se.pth"
                    if se_path.is_file():
                        src_se = torch.load(str(se_path), map_location=self.device, weights_only=True)
                    else:
                        src_se = self.converter.extract_se([str(src_wav)], se_save_path=str(se_path))
                    self.source_se_cache[tag] = src_se

                self.converter.convert(
                    audio_src_path=str(src_wav),
                    src_se=src_se,
                    tgt_se=self.target_se,
                    output_path=str(out_wav),
                    tau=t_val,
                    message="@MyShell",
                )
            return out_wav.read_bytes()
        finally:
            for p in (src_wav, out_wav):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass


def make_handler(engine: OpenVoiceEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            print(f"[OpenVoiceHTTP] {self.address_string()} - {format % args}", flush=True)

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_wav(self, wav_bytes: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.end_headers()
            self.wfile.write(wav_bytes)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0") or "0")
            return self.rfile.read(length) if length > 0 else b""

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "device": engine.device,
                        "en_speaker": engine.en_speaker_key,
                        "ref": str(engine.ref_path),
                        "source_tags": sorted(engine.source_se_cache.keys()),
                    },
                )
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            t0 = time.perf_counter()
            try:
                body = self._read_body()
                if parsed.path == "/tts":
                    data = json.loads(body.decode("utf-8"))
                    wav = engine.synthesize_english(
                        text=data.get("text", ""),
                        speed=data.get("speed"),
                        tau=data.get("tau"),
                    )
                    print(f"[OpenVoiceServer] /tts done in {time.perf_counter() - t0:.2f}s ({len(wav)} bytes)", flush=True)
                    self._send_wav(wav)
                    return

                if parsed.path == "/convert":
                    tag = (qs.get("source_tag") or ["tiny_tts_tamil"])[0]
                    tau_str = (qs.get("tau") or [None])[0]
                    tau = float(tau_str) if tau_str is not None else None
                    wav = engine.convert_wav(body, source_tag=tag, tau=tau)
                    print(f"[OpenVoiceServer] /convert ({tag}) done in {time.perf_counter() - t0:.2f}s ({len(wav)} bytes)", flush=True)
                    self._send_wav(wav)
                    return

                if parsed.path == "/register_source":
                    tag = (qs.get("source_tag") or ["tiny_tts_tamil"])[0]
                    registered = engine.register_source_wav(body, source_tag=tag)
                    self._send_json(200, {"status": "registered", "source_tag": registered})
                    return

                if parsed.path == "/reload_ref":
                    engine.reload_target_ref()
                    self._send_json(200, {"status": "reloaded", "ref": str(engine.ref_path)})
                    return

                self._send_json(404, {"error": "Not found"})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persistent local OpenVoice v2 + MeloTTS HTTP server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.getenv("SAMANTHA_TTS_PORT", "8010")))
    parser.add_argument("--ref", default=str(DEFAULT_REF))
    parser.add_argument("--speed", type=float, default=0.95)
    parser.add_argument("--tau", type=float, default=0.3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    engine = OpenVoiceEngine(ref_path=Path(args.ref), default_speed=args.speed, default_tau=args.tau)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[OpenVoiceServer] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[OpenVoiceServer] Shutting down.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
