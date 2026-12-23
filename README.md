# DubFlow AI

DubFlow AI (`v0.1.0`) is a Python CLI tool that dubs YouTube videos into English without paid APIs. Given a video URL, it downloads the source stream, extracts 16 kHz mono audio, transcribes and translates speech locally with `faster-whisper`, generates English voice segments with `edge-tts`, syncs them back onto the timeline via FFmpeg, and exports a dubbed MP4.

Speech recognition and translation run locally on CPU (`int8`, `--local-only` supported), while YouTube downloads (`yt-dlp`) and Edge TTS require an internet connection. GPU acceleration is not enabled by default or validated on production runs.

---

## Key Features

- **YouTube ingestion:** Accepts single-video URLs, rejects playlists, selects non-HLS progressive streams with known file sizes, and checks free disk space before downloading.
- **Audio extraction:** Converts downloaded video to 16 kHz mono `pcm_s16le` WAV using FFmpeg.
- **Chunked transcription & English translation:** Splits audio near pauses into 600-second chunks, locks detected source language, translates to English with Whisper anti-hallucination settings, recovers unaligned translations, and writes `.transcript.json`, `.txt`, and `.srt` files.
- **Edge TTS synthesis & caching:** Synthesizes non-empty segments with `en-US-AndrewMultilingualNeural`, normalizes each clip to 24 kHz mono WAV, caches by SHA-256 key, and checkpoints every segment.
- **Timeline synchronization:** Fits TTS clips into their target slots (stretching up to `1.35x` with `rubberband` or `atempo`), shifts overflow speech instead of clipping, and writes `.dubbed.wav` in 5-second streaming blocks.
- **MP4 export:** Remuxes video (`-c:v copy`, falling back to `libx264` only when required) with 192 kbps 48 kHz mono AAC audio and checks duration and stream layout before finalizing the output.
- **Resume & safety:** Tracks job/chunk/segment checkpoints, locks active jobs per directory, writes JSON safely via temp-file replace, and lets interrupted runs pick up cleanly via `dubflow resume`.

---

## Pipeline Architecture

Execution runs across five resumable stages coordinated by `run_dubbing_pipeline` and `resume_dubbing_pipeline` in [`src/dubflow/pipeline/runner.py`](src/dubflow/pipeline/runner.py):

```mermaid
flowchart TD
    URL["YouTube URL"] --> Runner["Runner & CLI<br/>job.lock • job.json • config fingerprint"]
    Runner --> S1["1. Ingest<br/>URL check & format pin → download MP4 → 16 kHz WAV"]
    S1 --> S2["2. Speech<br/>600s chunks → Whisper CPU int8 transcribe → English translate & align (v3)"]
    S2 --> S3["3. Edge TTS<br/>Verify voice → segment synthesis (retries + breaker) → 24 kHz WAV & cache"]
    S3 --> S4["4. Audio Sync<br/>Look-ahead slots → rubberband / atempo (1.35x cap) → 5s streaming WAV"]
    S4 --> S5["5. MP4 Export<br/>Duration check → FFmpeg mux (-c:v copy / AAC) → ffprobe check → Output MP4"]
```

---

## Technology Stack

| Area | Package / Tool | Role |
| --- | --- | --- |
| **Runtime** | Python `>=3.11,<3.12` (tested on `3.11.5`) | Core CLI (`dubflow`) and pipeline |
| **ASR & Translation** | `faster-whisper>=1.1.0` (`CTranslate2`) | Local CPU `int8` transcription and `task="translate"` |
| **Text-to-Speech** | `edge-tts>=7.0.0`, `aiohttp>=3.8.0,<4.0.0` | Online neural English TTS (`en-US-AndrewMultilingualNeural`) |
| **YouTube Download** | `yt-dlp>=2025.1.15` | Metadata lookup, format selection, stream download |
| **Media Processing** | `ffmpeg` & `ffprobe` (`librubberband` / `atempo`) | Audio extraction, stretching, muxing, stream probing |
| **Audio Streaming** | `soundfile>=0.13.0`, `numpy>=1.26` | Chunked WAV reads and 5-second block assembly |
| **CLI & UI** | `rich>=13.9.0`, `argparse` (stdlib) | CLI parsing, progress bars, summary tables |
| **Storage & Locking** | Stdlib (`hashlib`, `json`, `tempfile`, `msvcrt`/`fcntl`) | Checkpoints, disk preflight, safe JSON writes, OS locks |
| **Tests** | `pytest>=8.3.0` | Offline mocked/unit/integration suite (`313` tests) |

---

## Project Structure

```text
DubFlow AI/
├── .env.example                     # Sample cache/temp environment variable overrides (no secrets)
├── .gitignore                       # Excludes venvs, caches, .env, media outputs, and builds
├── pyproject.toml                   # Package metadata, Python constraint, dependencies, CLI script
├── requirements.txt                 # Runtime and pytest dependencies
├── README.md
├── src/dubflow/
│   ├── __init__.py                  # Package version and config exports
│   ├── config.py                    # CachePaths and RuntimeSettings defaults
│   ├── cli.py                       # CLI commands and Rich UI output
│   ├── utils/
│   │   ├── __init__.py              # Storage exports
│   │   └── storage.py               # Safe JSON writes, protected-path checks, disk preflight
│   └── pipeline/
│       ├── __init__.py              # Pipeline exports
│       ├── downloader.py            # URL checks, non-HLS format selector, yt-dlp download
│       ├── audio.py                 # 16 kHz WAV extraction
│       ├── ingest.py                # Stage 1 orchestrator
│       ├── metadata.py              # ffprobe inspection and file install helpers
│       ├── checkpoint.py            # Job/chunk checkpoints and SHA-256 verification
│       ├── transcription_models.py  # Transcript dataclasses and JSON/TXT/SRT writers
│       ├── transcriber.py           # 600s chunking, Faster-Whisper wrapper, language lock
│       ├── translator.py            # Translation pass, orphan recovery, deduplication, alignment
│       ├── speech.py                # Stage 2 orchestrator
│       ├── tts_models.py            # TTS segment and manifest models
│       ├── tts.py                   # Edge TTS synthesis, retries, breaker, WAV normalization
│       ├── sync_models.py           # Sync report models
│       ├── sync.py                  # Time-stretch, shift placement, streaming WAV assembly
│       ├── export_models.py         # Export result models and duration errors
│       ├── exporter.py              # MP4 muxing, duration checks, ffprobe verification
│       └── runner.py                # 5-stage resumable runner and OS per-job lock
└── tests/                           # 13 offline pytest modules (313 passing tests)
    └── __init__.py
```

---

## Prerequisites and Installation

### Prerequisites

- **OS:** Windows (tested on Windows 11 with Python `3.11.5`; POSIX `fcntl` locking is also supported).
- **Python:** `>=3.11,<3.12`.
- **FFmpeg & ffprobe:** Available on `PATH` (or passed via `--ffmpeg-bin` / `--ffprobe-bin`). A build with `librubberband` is recommended for pitch-preserving stretching; otherwise DubFlow falls back to `atempo` (or use `--no-rubberband`).

```powershell
ffmpeg -version
ffprobe -version
ffmpeg -hide_banner -filters | findstr rubberband
```

### Install

From `C:\Projects\DubFlow AI`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# Standard installation:
pip install -e .

# Or install with pytest for development and testing:
pip install -e ".[dev]"

dubflow --version
dubflow info
```

---

## Configuration and Cache Layout

No API keys or `.env` secrets are required. By default, `CachePaths` (`src/dubflow/config.py`) stores downloads, models, checkpoints, temp files, and exports under `D:\DubFlow_Cache` so `C:\` is not filled by Whisper weights or media files.

Override the root for a PowerShell session with:

```powershell
$env:DUBFLOW_CACHE_ROOT = "<YOUR_CACHE_ROOT_PATH>"
```

When DubFlow runs, `CachePaths.configure_process_env()` sets `DUBFLOW_CACHE_ROOT`, `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `HF_HUB_CACHE`, `PIPER_CACHE_DIR`, `TMPDIR`, `TEMP`, and `TMP` under that root (shown in `.env.example`).

| Folder | Path Under Cache Root | Contents |
| --- | --- | --- |
| **Downloads** | `<root>\Downloads` | Source videos (`<title>_<video_id>.mp4`, preserved) |
| **Audio** | `<root>\Audio` | 16 kHz WAVs, `.metadata.json`, `tts\<stem>\`, and `synced\<stem>\` |
| **Chunks** | `<root>\Chunks\<job_id>` | `job.lock`, `job.json`, chunk checkpoints, and `tts_seg_XXXX.json` |
| **Transcripts** | `<root>\Transcripts` | `.transcript.json`, `.original.txt/.srt`, `.english.txt/.srt` |
| **Models** | `<root>\Models\huggingface` | Cached Faster-Whisper weights (`Models\piper` is reserved) |
| **Output** | `<root>\Output` | Final `_dubbed.mp4` videos and `_dubbed.export.json` (preserved) |
| **Temp** | `<root>\Temp` | Temporary `.part.*` and stretched WAV files |

---

## CLI Usage

Run commands with `dubflow` or `python -m dubflow.cli`.

### Check Environment (`info`)

```powershell
dubflow info
```

Displays Python version/executable, cache paths (`root`, `Transcripts`, `HF cache`, `Audio\tts` with active `edge-tts` voice), and `ffmpeg` / `ffprobe` status.

### Run Full Pipeline (`dub`) & Resume (`resume`)

```powershell
# Full 5-stage pipeline (auto-resumes matching checkpoint by default)
dubflow dub "https://www.youtube.com/watch?v=<VIDEO_ID>" --local-only --language hi

# Resume an interrupted job with matching settings
dubflow resume <JOB_ID> --local-only
dubflow resume <JOB_ID> --url "https://www.youtube.com/watch?v=<VIDEO_ID>"
```

Key options on `dub` and `resume` (run `dubflow dub --help` for all flags):

- **Job & binaries:** `--job-id`, `--no-resume` (`dub` only), `--local-only`, `--force`, `--ffmpeg-bin`, `--ffprobe-bin`
- **Whisper ASR & translation:** `--model` (`small`), `--device` (`cpu`), `--compute-type` (`int8`), `--cpu-threads` (`6`), `--beam-size` (`5`), `--max-chunk-seconds` (`600`), `--language`, `--no-vad`, `--word-timestamps` / `--no-word-timestamps` (off by default), `--condition-on-previous-text` / `--no-condition-on-previous-text` (off by default), `--no-repeat-ngram-size` (`3`), `--repetition-penalty` (`1.1`), `--initial-prompt`, `--strict-language-detection`
- **TTS & sync:** `--voice` (`en-US-AndrewMultilingualNeural`), `--rate` (`+0%`), `--volume` (`+0%`), `--pitch` (`+0Hz`), `--max-tempo` (`1.35`), `--no-rubberband`

*(Configuration passed to `resume` must match the checkpoint's stored `config_fingerprint`.)*

### Standalone Stage Commands

```powershell
dubflow ingest "https://www.youtube.com/watch?v=<VIDEO_ID>"
dubflow transcribe "<CACHE_ROOT>\Audio\<stem>.wav" --model small --local-only
dubflow tts "<CACHE_ROOT>\Transcripts\<stem>.transcript.json"
dubflow sync "<CACHE_ROOT>\Audio\tts\<stem>\<stem>.tts.json" --max-tempo 1.35
dubflow export "<CACHE_ROOT>\Audio\synced\<stem>\<stem>.sync.json"
```

Stage subcommands accept their relevant `--ffmpeg-bin` / `--ffprobe-bin` overrides (`transcribe` takes `--ffmpeg-bin` only) plus `--force` on `tts`, `sync`, and `export`.

---

## Checkpointing, Resume & Reliability

- **Multi-level checkpoints:** Stage outputs and SHA-256 digests are stored in `job.json`, transcription/translation progress every ~600s chunk, and TTS segments individually in `tts_seg_XXXX.json` after `ffprobe` checks. On `--force` failures, existing valid WAVs stay intact.
- **Per-job OS locks:** `acquire_job_lock` holds a non-blocking OS lock (`msvcrt.LK_NBLCK` on Windows; `fcntl.flock` on POSIX) on `<job_dir>\job.lock` to prevent concurrent writes to the same job.
- **Edge TTS retries & circuit breaker:** `edge_tts.Communicate` uses `max_retries=0`, `connect_timeout=10`, and `receive_timeout=30` inside DubFlow's retry loop (`tts_max_retries=3`, `1.5s`–`15.0s` jittered backoff). Transient network/DNS/WebSocket/retryable-HTTP errors retry; filesystem errors fail immediately; `5` consecutive transient failures open the breaker and flush `.tts.json`.
- **Disk & storage safety:** Media-writing stages (`ingest`, `tts`, `sync`, `export`) preflight free space with a `15%` margin. Cleanup helpers refuse deletion inside or overlapping protected directories (`Downloads`, `Output`), checkpoint/metadata writers avoid targeting protected media folders, and JSON files update via temp-file replace (`os.fsync` + `os.replace`).
- **Export checks:** Fails if `sync_tail_overflow_seconds > 0.10` or `round(dubbed_duration - source_container_duration, 6) > 0.10`, and verifies codecs, streams, resolution, FPS, rotation, and start-time offsets with `ffprobe`.

---

## Testing

```powershell
python -m pytest tests -v
```

Verified offline test result: **`313 passed, 0 failed, 0 skipped, 0 warnings`** across `13` modules in `tests/`. Network calls, Whisper models, `yt-dlp`, and FFmpeg subprocesses are mocked, so passing tests verify logic and contracts rather than a live end-to-end media benchmark.

---

## Benchmark Results and Verification

### 30-Minute Reference Run (`RUN1` — Candidate `HzEwM8PEBDU`)

A ~33-minute Hindi documentary (`HzEwM8PEBDU`, container duration `1967.659s`, `1920x1080` H.264 @ `30/1` FPS) was processed across Stages 2–5 on CPU (`small`, `int8`, `word_timestamps=False`, `vad_enabled=True`):

| Stage / Metric | Measured Result (`RUN1`) | Notes |
| --- | --- | --- |
| **Source Duration** | `1967.659s` (~32 min 48 sec) | `1920x1080` H.264 (`1967.567s` video stream) |
| **Transcription** | `1158.46s` (`1158.461s`) | CPU `int8`, `small`, auto-detected `hi` (prob `0.73`), `667` final aligned segments |
| **Translation** | `294.74s` | `whisper_translate`; `499 ok`, `10 orphan_translation`, `158 unaligned_empty` |
| **Edge TTS** | `219.16s` (`219.164s`) | `27` newly synthesized + `482` cached + `158` empty segments skipped (`0` failed; `1757.664s` audio; complete cold-cache 509-segment wall time not separately measured) |
| **Audio Sync** | `39.12s` (`39.122s`) | `max_tempo=1.35`; `281` natural, `199` stretched, `69` capped/shifted, `0.0s` tail overflow, `1967.659s` WAV |
| **MP4 Export** | `27.08s` (`27.083s`) | `stream_copy`; `454,866,321` bytes (~433.79 MiB), `playable=True`, H.264 + AAC `48000 Hz` mono, `1967.659s` |

*(Stage 1 download/extraction elapsed time was not logged separately because `RUN1` used the previously ingested `HzEwM8PEBDU` video/WAV on `D:\DubFlow_Cache`.)*

> **Playback QA Note (`RUN1`):** Manual playback QA completed with warnings—translation inaccuracies remained (including numbers, names, and acronyms), approximately 13 seconds of narration were missing, and the limitations below apply.

### Two-Hour Benchmark Run (`xWqix6lNao8`)

A live end-to-end 2-hour benchmark (`xWqix6lNao8`, `8009.561s` / ~2 hr 13 min, `1920x1080` H.264 @ `30/1` FPS, `2,081` final segments) was completed and exported as a playable MP4 (`1,007,483,807` bytes, `stream_copy`, `playable=True`, `8009.561s` container duration) using the **earlier baseline implementation** (prior to the latest ambiguous-chunk offset, long-span alignment, and `45s` look-ahead fixes). That baseline run produced `1,629 ok`, `19 orphan_translation`, and `433 unaligned_empty` segments, with `180` tempo-capped and `180` shifted sync placements (`360` warnings, `0.0s` tail overflow), sequential Edge TTS resume retries, and expected Whisper `small` mistranslations and unaligned narration gaps.

The subsequent alignment and synchronization fixes (`max_lookahead_seconds=45.0`) were validated through offline replay and isolated sensitivity experiments against the cached 2-hour artifacts—recovering `29` multi-slot translations (`63.92s` leading silence reclaimed) and reducing sync tempo caps from `180` to `161` (`853` natural, `603` stretched, `262` shifted, `0` sample overlaps, `0.0s` tail overflow)—alongside the offline `pytest` suite (`313` passing tests). **No fresh live end-to-end 2-hour run or MP4 export has been performed after the latest fixes.**

---

## Known Limitations

- **Whisper `small` translation quality:** Technical Hindi vocabulary (such as nuclear terminology), mixed-script text, and idioms can be mistranslated; proper names, numbers, dates, and acronyms (`NPT`, `CIA`) are sometimes misheard or spelled awkwardly for TTS.
- **Missing narration (`unaligned_empty`):** Two-pass transcription and translation can leave unmatched segments (`158` of `667` in `RUN1`), causing short dropped utterances (~13s missing narration in `RUN1`).
- **Edge TTS throttling:** Sequential synthesis (`concurrency=1`) over Microsoft's online endpoint can hit close-1006, timeouts, or DNS errors on long runs, requiring `dubflow resume`.
- **Sync drift & CPU speed:** Dense speech beyond `1.35x` shifts forward until pauses absorb drift, and export aborts on `>0.10s` tail overflow. CPU execution is slow on long videos (keep Windows awake); GPU/CUDA is unvalidated.

---

## Troubleshooting

| Error / Issue | Cause | Fix |
| --- | --- | --- |
| `ffmpeg` / `ffprobe` not found | Binaries missing from `PATH` | Install FFmpeg (`librubberband` recommended) or pass `--ffmpeg-bin` and `--ffprobe-bin` |
| `UnknownDownloadSizeError` / unavailable | Only HLS (`m3u8`) or unsized streams offered | Confirm the video is public with progressive MP4/M4A formats |
| `InsufficientDiskSpaceError` | Free space below estimate + 15% margin | Free drive space or set `DUBFLOW_CACHE_ROOT` to another drive |
| `TTS circuit breaker opened` / sleep | 5 transient Edge TTS errors or system sleep | Check internet access to `speech.platform.bing.com:443`, keep PC awake, and run `dubflow resume <job_id>` |

---

## Future Improvements *(Not Currently Implemented)*

- Run a fresh live end-to-end 2-hour benchmark (and manual playback QA) incorporating the latest alignment and 45s look-ahead fixes.
- Improve Hindi-to-English accuracy with larger/quantized models or glossary/text-translation normalization for entities, numbers, and acronyms.
- Add an offline TTS fallback using the reserved `Models\piper` cache directory.
- Profile and validate optional CUDA/GPU acceleration on constrained VRAM hardware.
