# SamanthaVoice — Local CPU-Only OpenVoice v2 + MeloTTS Pipeline

Self-contained Windows 11 CPU-only voice-cloning pipeline built with **OpenVoice v2** and **MeloTTS (Indian English)** inside `D:\SamanthaVoice`, keeping all virtual environments, repositories, caches, temp files, input clips, and outputs strictly on `D:`.

## Folder Layout

```text
D:\SamanthaVoice\
├── OpenVoice\              # Cloned OpenVoice v2 repo + checkpoints_v2\
├── venv\                   # Isolated Python virtual environment (CPU PyTorch)
├── raw\                    # Raw interview audio/video files (.mp4, .mp3, .wav)
├── input\                  # Cleaned 24 kHz mono reference clips (reference.wav + .se.pth)
├── output\                 # Generated speech WAVs (out.wav)
├── .cache\                 # pip, huggingface, torch, nltk_data, source_se, yt-dlp, tmp
├── prepare_ref.py          # FFmpeg reference clip extractor & noise-cleanup script
├── generate.py             # One-shot CPU speech synthesis + tone-color conversion runner
├── tts_server.py           # Persistent localhost HTTP server (127.0.0.1:8010) for ARIA
├── run.ps1                 # PowerShell launcher for generate.py
├── start_server.ps1        # PowerShell launcher for tts_server.py
├── backup_to_hf.ps1        # Private Hugging Face model repo backup script
└── .gitignore
```

## Quick Start

### 1. Prepare a Clean Reference Clip

Drop a raw clip into `D:\SamanthaVoice\raw\` and cut a clean 5–12 second solo-speech clip (24 kHz mono WAV with bandpass, `afftdn` noise reduction, and `loudnorm`):

```powershell
cd D:\SamanthaVoice
.\venv\Scripts\python.exe .\prepare_ref.py --src .\raw\interview.mp4 --start 00:00:12 --duration 8
```

Flags:
- `--src`: Input file path (or filename inside `D:\SamanthaVoice\raw\`)
- `--start`: Start timestamp (default `00:00:00`)
- `--duration`: Clip length in seconds, validated in `[5, 12]` (default `8`)
- `--out`: Output WAV path (default `D:\SamanthaVoice\input\reference.wav`)

### 2. Generate Cloned Speech (One-Shot)

```powershell
cd D:\SamanthaVoice
.\run.ps1 --text "Hello, this is a short private voice cloning test running locally on CPU."
```

`generate.py` flags:
- `--text`: Sentence to synthesize (keep `<= 25` words for fast CPU generation)
- `--ref`: Reference WAV path (default `D:\SamanthaVoice\input\reference.wav`, embedding cached as `<ref>.se.pth`)
- `--out`: Output WAV path (default `D:\SamanthaVoice\output\out.wav`)
- `--speed`: MeloTTS speaking speed multiplier (default `0.95`)
- `--tau`: `ToneColorConverter` conversion strength (default `0.3`)

### 3. Run the Persistent Server (for `D:\ARIA_WhatsApp_Upgrade`)

```powershell
cd D:\SamanthaVoice
powershell -NoProfile -ExecutionPolicy Bypass -File .\start_server.ps1
```

Endpoints on `http://127.0.0.1:8010`:
- `GET /health` — Server status, active `en_speaker`, and cached `source_tags`
- `POST /tts` — Synthesizes English JSON `{"text", "speed", "tau"}` via `MeloTTS (EN_INDIA)` + `ToneColorConverter`
- `POST /register_source?source_tag=...` — Extracts and caches a source speaker embedding (`.se.pth`) from WAV bytes
- `POST /convert?source_tag=...&tau=...` — Converts an uploaded WAV (such as ARIA's `TinyTTSOnnx` Tamil output) into the target voice
- `POST /reload_ref` — Reloads `reference.wav` without restarting the server

### 4. Private Hugging Face Backup

Authenticate once with `.\venv\Scripts\hf.exe auth login` (or `$env:HF_TOKEN`), then upload `checkpoints_v2` and `input`:

```powershell
cd D:\SamanthaVoice
.\backup_to_hf.ps1 -RepoId "username/samantha-voice-backup"
```

## Notes

- All scripts enforce `PIP_CACHE_DIR`, `HF_HOME`, `TORCH_HOME`, `NLTK_DATA`, `TEMP`, and `TMP` inside `D:\SamanthaVoice\.cache` before importing ML libraries so `C:` stays clean.
- CPU inference uses `device = "cpu"` and `torch.set_num_threads(4)` to stay within 8 GB RAM.
- For private/personal testing only.
