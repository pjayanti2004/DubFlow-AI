# DubFlow AI

DubFlow AI (`v0.1.0`) is a Python CLI pipeline for automated YouTube-to-English video dubbing built around local CPU-first speech processing (`faster-whisper`), Microsoft Edge TTS (`edge-tts`), and FFmpeg. Given a YouTube video URL, it validates and downloads the source video, extracts 16 kHz mono PCM audio, transcribes and translates speech to English in chunked passes, synthesizes normalized English voice segments, synchronizes audio without clipping, and exports a validated MP4.

> **Connectivity & Hardware Scope:** Speech transcription and translation run locally on CPU (`int8`) using cached Hugging Face weights (supporting `--local-only`), while YouTube ingestion (`yt-dlp`) and Edge TTS (`edge-tts`) require internet access. GPU acceleration is neither enabled by default nor validated in production runs.

---

## Key Features

- **Fail-Closed YouTube Ingestion:** Validates single-video YouTube URLs (`watch`, `youtu.be`, `shorts`, `live`, `embed`, `v`), rejects playlists (`noplaylist=True`), requires non-HLS streams with exact positive `filesize` metadata, pins exact `format_id`s, and enforces `+15%` disk-space preflight checks.
- **FFmpeg Audio Extraction:** Extracts 16 kHz mono `pcm_s16le` WAV tracks via FFmpeg with preflighted PCM size estimates and `ffprobe` stream validation.
- **Chunked Speech Transcription:** Streams audio in bounded 600-second windows split near low-RMS pauses using `faster-whisper` (`small`, CPU `int8`, 6 threads by default), with Silero VAD filtering and language-confidence locking (`min_language_probability=0.50`).
- **English Translation & Alignment:** Runs Whisper `task="translate"` (passing English sources through automatically) with anti-hallucination decoder defaults (`condition_on_previous_text=False`, `no_repeat_ngram_size=3`, `repetition_penalty=1.1`), tiny-segment capture prevention, contiguous span recovery, orphan translation recovery, and consecutive-loop deduplication (`ALIGNMENT_STRATEGY_VERSION=3`), exporting `.transcript.json`, `.txt`, and `.srt` outputs.
- **Cached Edge TTS Synthesis:** Synthesizes non-empty English segments using `en-US-AndrewMultilingualNeural` (`connect_timeout=10`, `receive_timeout=30`, inner retries disabled), normalizes outputs to 24 kHz mono `pcm_s16le` WAV, verifies each WAV with `ffprobe`, caches by SHA-256 key, and persists per-segment checkpoints (`tts_seg_XXXX.json`).
- **Timestamp-Aware Audio Synchronization:** Places WAVs at target timeline positions, expands into adjacent empty slots, applies pitch-preserving FFmpeg `rubberband` time-stretching (up to `1.35x`, falling back to `atempo`), shifts overflow speech without clipping, and writes the continuous `.dubbed.wav` in bounded 5-second blocks using `soundfile` and `numpy`.
- **Validated MP4 Export:** Replaces original audio (`-map 0:v:0 -map 1:a:0`) using lossless `-c:v copy` (with `libx264` fallback only when required), encodes 192 kbps `48000 Hz` mono AAC with `-movflags +faststart`, enforces strict `0.10s` duration overrun bounds (`round(..., 6)`), validates output streams via `ffprobe`, and atomically promotes `.part.mp4` files.
- **Resumable Execution & Integrity Controls:** `dubflow dub` and `dubflow resume` coordinate execution via deterministic job IDs, OS kernel per-job locks (`job.lock`), SHA-256 artifact verification, configuration fingerprinting, atomic `os.fsync` + `os.replace` JSON writes, and Rich terminal progress/summary tables.

---

## Pipeline Architecture

Execution is split into five resumable stages orchestrated by `run_dubbing_pipeline` and `resume_dubbing_pipeline` ([`src/dubflow/pipeline/runner.py`](src/dubflow/pipeline/runner.py)):

```mermaid
flowchart TD
    URL["YouTube URL"] --> Runner["Pipeline Runner & CLI<br/>• acquire_job_lock (OS lock)<br/>• JobCheckpoint (job.json)<br/>• Config Fingerprint<br/>• Stage Resume & SHA-256 Checks"]

    Runner --> S1["Stage 1: Ingest<br/>validate_youtube_url & yt-dlp format pin<br/>→ Disk Preflight → Download MP4<br/>→ FFmpeg Extract 16 kHz Mono WAV"]
    S1 --> S2["Stage 2: Speech<br/>iter_audio_chunks (600s max)<br/>→ WhisperEngine Transcribe (CPU int8)<br/>→ Language Lock (prob ≥ 0.50)<br/>→ English Translate & Align (v3)"]
    S2 --> S3["Stage 3: Edge TTS<br/>Verify Voice → Per-Segment Synthesis<br/>(receive_timeout=30s, retries + jitter, breaker=5)<br/>→ FFmpeg Normalize (24 kHz WAV) + ffprobe<br/>→ Per-Segment Checkpoints & Cache"]
    S3 --> S4["Stage 4: Audio Sync<br/>Look-Ahead Windowing → rubberband / atempo<br/>(1.35x cap, shift without clipping)<br/>→ 5s Streaming Assembly (.dubbed.wav)"]
    S4 --> S5["Stage 5: MP4 Export<br/>Duration Check (≤ 0.10s tol, rounded 6 dp)<br/>→ FFmpeg Mux (-c:v copy / AAC 192k +faststart)<br/>→ ffprobe Validation → Atomic Output Install"]
    S5 --> Out["Final Dubbed MP4 & Reports<br/>(.transcript.json / .tts.json / .sync.json / .export.json)"]
```

Each stage consumes validated upstream metadata, checks filesystem free space with a `15%` (`0.15`) safety margin before writing, stages temporary media in `Temp/`, and records SHA-256 digests into `job.json` so `dubflow resume <job_id>` only reruns incomplete or invalidated stages.

---

## Technology Stack

| Component | Package / Binary | Role in DubFlow AI |
| --- | --- | --- |
| **Runtime** | Python `>=3.11,<3.12` (tested on `3.11.5`) | Core application runtime and CLI entrypoint (`dubflow`) |
| **Speech ASR & Translation** | `faster-whisper>=1.1.0` (`CTranslate2`) | Local CPU `int8` chunked transcription and English `task="translate"` |
| **Text-to-Speech** | `edge-tts>=7.0.0`, `aiohttp>=3.8.0,<4.0.0` | Online neural English voice synthesis (`en-US-AndrewMultilingualNeural`) |
| **YouTube Ingestion** | `yt-dlp>=2025.1.15` | Metadata extraction, non-HLS exact-size format selection, stream download |
| **Media Processing & Muxing** | `ffmpeg` & `ffprobe` (`librubberband` / `atempo`) | Audio extraction, WAV normalization, pitch-preserving time-stretch, MP4 muxing, stream probing |
| **Audio I/O & Array Streaming** | `soundfile>=0.13.0`, `numpy>=1.26` | Seek-based 600s chunk reading and 5s block-wise `.dubbed.wav` assembly |
| **Terminal UI** | `rich>=13.9.0`, `argparse` (stdlib) | Progress bars, status warnings, and Rich summary tables |
| **Checkpoint & Storage Layer** | Stdlib (`hashlib`, `json`, `tempfile`, `msvcrt`/`fcntl`) | Atomic JSON writes, SHA-256 validation, drive-space preflight, OS file locks |
| **Test Suite** | `pytest>=8.3.0` | Offline unit and integration verification (`308` passing tests) |

---

## Project Structure

```text
DubFlow AI/
├── .env.example                     # Sample cache/temp environment variable overrides (no secrets)
├── .gitignore                       # Excludes virtualenvs, caches, local .env, media artifacts, and builds
├── pyproject.toml                   # Package metadata, Python >=3.11,<3.12, dependencies & CLI entrypoint
├── requirements.txt                 # Core runtime & pytest dependency list
├── README.md                        # Project documentation
├── src/dubflow/
│   ├── __init__.py                  # Package version & public config exports
│   ├── config.py                    # CachePaths (D:\DubFlow_Cache routing) & RuntimeSettings defaults
│   ├── cli.py                       # argparse CLI & Rich progress/summary rendering (dub, resume, stage commands)
│   ├── utils/
│   │   ├── __init__.py              # Storage utility exports
│   │   └── storage.py               # Atomic JSON writes, protected-path guards, directory containment, disk preflight
│   └── pipeline/
│       ├── __init__.py              # Pipeline package public exports
│       ├── downloader.py            # URL validation, non-HLS exact-size tiered format selector, yt-dlp download
│       ├── audio.py                 # 16 kHz mono WAV extraction & deterministic disk preflight
│       ├── ingest.py                # Stage 1 download + audio extraction orchestrator
│       ├── metadata.py              # ffprobe inspection, media metadata dataclasses, atomic file install
│       ├── checkpoint.py            # JobCheckpoint, StageState, ChunkCheckpoint, SHA-256 & source verification
│       ├── transcription_models.py  # Transcript/Translation dataclasses & atomic JSON/TXT/SRT exporters
│       ├── transcriber.py           # 600s chunk iterator, Faster-Whisper engine, language lock & decoder validation
│       ├── translator.py            # English translation, orphan recovery, loop deduplication & timestamp alignment
│       ├── speech.py                # Stage 2 transcribe + translate + alignment orchestrator
│       ├── tts_models.py            # TTS segment/result models & manifest persistence
│       ├── tts.py                   # Edge TTS synthesis, jittered retries, breaker, FFmpeg WAV normalization & checkpoints
│       ├── sync_models.py           # Sync segment report models & path resolution
│       ├── sync.py                  # rubberband/atempo stretch, shift logic & bounded 5s WAV assembly
│       ├── export_models.py         # Export result/validation models & duration tolerance errors
│       ├── exporter.py              # Final MP4 stream-copy/libx264 muxer, duration rounding & ffprobe validation
│       └── runner.py                # Unified 5-stage resumable runner with OS per-job lock & stage reuse checks
└── tests/                           # 13 offline pytest modules (308 passing mocked/unit/integration tests)
    └── __init__.py                  # Test package marker
```

---

## Prerequisites and Installation

### 1. Prerequisites

- **OS:** Windows (verified on Windows 11 with Python `3.11.5`; POSIX `fcntl` locking is also supported in `runner.py`)
- **Python:** Python `3.11.x` (`requires-python = ">=3.11,<3.12"` in `pyproject.toml`)
- **FFmpeg & ffprobe:** Must be installed and available on `PATH`, or passed explicitly via `--ffmpeg-bin` and `--ffprobe-bin`. A build with **`librubberband`** filter support is recommended for pitch-preserving stretching; when `rubberband` is unavailable (or `--no-rubberband` is set), DubFlow falls back to FFmpeg `atempo`.

Verify FFmpeg and `rubberband` support on Windows PowerShell:

```powershell
ffmpeg -version
ffprobe -version
ffmpeg -hide_banner -filters | findstr rubberband
```

### 2. Virtual Environment & Install

From the project root (`C:\Projects\DubFlow AI`):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

To also install `pytest` for running the test suite (or install directly from `requirements.txt`):

```powershell
pip install -e ".[dev]"
# or: pip install -r requirements.txt
```

Verify the CLI installation:

```powershell
dubflow --version
dubflow info
```

---

## Configuration and Cache Layout

By default, `CachePaths` (`src/dubflow/config.py`) routes all media, model weights, checkpoints, temporary files, and outputs under `D:\DubFlow_Cache` so system drive space (`C:\`) is not consumed by Whisper downloads or intermediate media.

### Environment Variables

No API keys or `.env` secrets are required. To override the cache root for a session, set `DUBFLOW_CACHE_ROOT` before running `dubflow`:

```powershell
$env:DUBFLOW_CACHE_ROOT = "<YOUR_CACHE_ROOT_PATH>"
```

When invoked, `CachePaths.configure_process_env()` populates `DUBFLOW_CACHE_ROOT`, `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `HF_HUB_CACHE`, `PIPER_CACHE_DIR`, `TMPDIR`, `TEMP`, and `TMP` under that root (see `.env.example` for the sample layout).

### Cache Directories

| Directory | Path Under Cache Root | Purpose & Retention |
| --- | --- | --- |
| **Downloads** | `<root>\Downloads` | Downloaded YouTube source videos (`<sanitized_title>_<video_id>.mp4`, preserved) |
| **Audio** | `<root>\Audio` | Extracted 16 kHz WAVs + `.metadata.json`, `tts\<stem>\` segment WAVs & `.tts.json`, and `synced\<stem>\` `.dubbed.wav` & `.sync.json` |
| **Chunks** | `<root>\Chunks\<job_id>` | Per-job execution lock (`job.lock`), job state (`job.json`), `transcribe_chunk_XXXX.json`, `translate_chunk_XXXX.json`, and `tts_seg_XXXX.json` |
| **Transcripts** | `<root>\Transcripts` | Exported `.transcript.json`, `.original.txt`, `.english.txt`, `.original.srt`, `.english.srt` |
| **Models** | `<root>\Models\huggingface` (`Models\piper` reserved) | Cached Faster-Whisper Hugging Face model weights (e.g., `Systran/faster-whisper-small`) |
| **Output** | `<root>\Output` | Final validated `_dubbed.mp4` videos and `_dubbed.export.json` reports (preserved) |
| **Temp** | `<root>\Temp` | Disposable `.part.*` files and temporary stretch WAVs cleaned after use |

- **Disk Preflight:** Download, audio extraction, TTS, sync, and export stages calculate estimated byte requirements and verify drive free space with a `15%` (`0.15`) safety margin before writing (`InsufficientDiskSpaceError` / `UnknownDownloadSizeError` fail closed).
- **Protected Paths & Atomic Writes:** Checkpoints, manifests, and reports write to same-directory temp files, call `os.fsync()`, and swap atomically via `os.replace()` while blocking writes inside protected media/output directories (`StorageSafetyError`).

---

## CLI Usage

Both the `dubflow` console script and `python -m dubflow.cli` invoke the same entrypoint.

### Environment Check (`info`)

```powershell
dubflow info
```

Prints Python executable details, cache locations (`root`, `Transcripts`, `HF cache`, and `TTS cache` under `Audio\tts` showing the active `edge-tts` default voice), and detected `ffmpeg` / `ffprobe` binaries.

### Full End-to-End Pipeline (`dub`)

Runs all five stages (`ingest` → `speech` → `tts` → `sync` → `export`). By default, `dub` automatically resumes an existing matching checkpoint for the URL's derived `job_id`.

```powershell
dubflow dub "https://www.youtube.com/watch?v=<VIDEO_ID>"
```

Example using locally cached Whisper weights and an explicit Hindi language hint:

```powershell
dubflow dub "https://www.youtube.com/watch?v=<VIDEO_ID>" --local-only --language hi
```

Supported flags on `dub` and `resume`:

- **Job & Binary Control:** `--job-id <ID>`, `--no-resume` (on `dub` only; creates a fresh non-colliding job ID), `--local-only`, `--force`, `--ffmpeg-bin <PATH>`, `--ffprobe-bin <PATH>`
- **Speech & Decoder Controls:** `--model <size>` (default `small`), `--device <dev>` (default `cpu`), `--compute-type <type>` (default `int8`), `--cpu-threads <N>` (default `6`), `--beam-size <N>` (default `5`), `--max-chunk-seconds <N>` (default `600`), `--no-vad`, `--vad-parameters <JSON>`, `--word-timestamps` / `--no-word-timestamps` (default disabled), `--condition-on-previous-text` / `--no-condition-on-previous-text` (default disabled), `--no-repeat-ngram-size <N>` (default `3`), `--repetition-penalty <FLOAT>` (default `1.1`), `--hallucination-silence-threshold <FLOAT>`, `--initial-prompt <TEXT>`, `--language <CODE>`, `--min-language-probability <FLOAT>` (default `0.5`), `--strict-language-detection`
- **TTS & Sync Controls:** `--voice <NAME>` (default `en-US-AndrewMultilingualNeural`), `--rate <VAL>` (default `+0%`), `--volume <VAL>` (default `+0%`), `--pitch <VAL>` (default `+0Hz`), `--max-tempo <FLOAT>` (default `1.35`), `--no-rubberband` (use `atempo` instead of `librubberband`)

### Resuming Interrupted Jobs (`resume`)

If a run is interrupted or Edge TTS trips its circuit breaker, completed stages, completed 600s Whisper chunks, and validated TTS segment WAVs are preserved for resumption:

```powershell
dubflow resume <JOB_ID> --local-only
dubflow resume <JOB_ID> --url "https://www.youtube.com/watch?v=<VIDEO_ID>"
```

*(Note: configuration options supplied to `resume` must match the checkpoint's stored `config_fingerprint`.)*

### Standalone Stage Commands

Each stage can also be executed independently:

```powershell
# Stage 1: Download video & extract 16 kHz mono WAV
dubflow ingest "https://www.youtube.com/watch?v=<VIDEO_ID>"

# Stage 2: Transcribe & translate an extracted WAV file
dubflow transcribe "<CACHE_ROOT>\Audio\<stem>.wav" --model small --local-only

# Stage 3: Synthesize normalized English TTS WAV segments from .transcript.json
dubflow tts "<CACHE_ROOT>\Transcripts\<stem>.transcript.json" --voice en-US-AndrewMultilingualNeural

# Stage 4: Synchronize TTS segment WAVs into a single continuous .dubbed.wav
dubflow sync "<CACHE_ROOT>\Audio\tts\<stem>\<stem>.tts.json" --max-tempo 1.35

# Stage 5: Mux source video with synchronized dubbed WAV into final MP4
dubflow export "<CACHE_ROOT>\Audio\synced\<stem>\<stem>.sync.json"
```

- `ingest`, `tts`, `sync`, and `export` accept `--ffmpeg-bin` and `--ffprobe-bin`; `transcribe` accepts `--ffmpeg-bin`.
- `transcribe` accepts Whisper model, `--local-only`, `--no-vad`, and decoder/word-timestamp flags.
- `tts` accepts `--voice`, `--rate`, `--volume`, `--pitch`, and `--force`.
- `sync` accepts `--transcript`, `--source-media`, `--max-tempo`, `--no-rubberband`, and `--force`.
- `export` accepts `--video`, `--audio`, and `--force`.

---

## Checkpointing, Resume & Reliability

- **Job Checkpoints (`job.json`):** Tracks stage states (`pending`, `in_progress`, `completed`, `failed`), output file paths, source identity, configuration fingerprint, and SHA-256 artifact digests before reusing completed stages.
- **Chunk Checkpoints:** Transcription (`transcribe_chunk_XXXX.json`) and translation (`translate_chunk_XXXX.json`) persist validated segments after each ~600s window alongside source SHA-256 and decoder fingerprints.
- **TTS Segment Checkpoints:** Each synthesized WAV (`seg_XXXX_<cache_key>.wav`) is probed with `ffprobe` and checkpointed (`tts_seg_XXXX.json`) with text hash, file size, and SHA-256 digest. Existing valid WAVs remain untouched if a `--force` overwrite fails prior to `os.replace`.
- **Single-Layer Retry & Circuit Breaker:** `edge_tts.Communicate` runs with `max_retries=0`, `connect_timeout=10`, and `receive_timeout=30` under DubFlow's outer retry loop (`tts_max_retries=3`, jittered exponential backoff from `1.5s` up to `15.0s`). Transient network/DNS/WebSocket/retryable-HTTP errors increment a failure streak; permanent filesystem errors (`ENOSPC`, `EACCES`, `ENOENT`, etc.) fail fast. After `5` consecutive transient segment failures, the circuit breaker aborts cleanly and flushes the `.tts.json` manifest.
- **OS Per-Job Locking:** `acquire_job_lock` acquires an exclusive non-blocking kernel lock (`msvcrt.LK_NBLCK` on Windows; `fcntl.flock` on POSIX) on `<job_dir>\job.lock` to reject concurrent runs of the same `job_id`.
- **Fail-Closed Export Validation:** Rejects exports when `sync_tail_overflow_seconds > 0.10` or `round(dubbed_duration - source_container_duration, 6) > 0.10`, and validates post-mux video/audio codecs, stream counts, resolution, FPS, rotation, and start-time offsets before installing the final MP4.

---

## Testing

The offline automated test suite runs without network calls, model downloads, or live FFmpeg processes by mocking external boundaries:

```powershell
python -m pytest tests -v
```

Latest verified result: **`308 passed, 0 failed, 0 skipped, 0 warnings`** across `13` test modules under `tests/`.

---

## Benchmark Results and Verification

### 30-Minute Reference Run (`RUN1` — Candidate `HzEwM8PEBDU`)

A real ~33-minute Hindi documentary (`HzEwM8PEBDU`, downloaded container duration `1967.659s`, `1920x1080` H.264 @ `30/1` FPS) was processed across Stage 2–5 artifacts on CPU (`small`, `int8`, `word_timestamps=False`, `vad_enabled=True`) in the post-Stage-7.6.3 quality retest (`RUN1`):

| Stage / Metric | Measured Value (`RUN1`) | Observed Scope & Notes |
| --- | --- | --- |
| **Source Duration** | `1967.659s` (~32 min 48 sec) | `1920x1080` H.264 video (`1967.567s` video stream) |
| **Speech Transcription** | `1158.46s` (`1158.461s`) | CPU `int8`, `small`, auto-detected `hi` (prob `0.73`), `667` final aligned segments |
| **English Translation** | `294.74s` | Strategy `whisper_translate`; `499 ok`, `10 orphan_translation`, `158 unaligned_empty` |
| **TTS Synthesis (`edge-tts`)** | `219.16s` (`219.164s`) | `27` newly synthesized + `482` validated cached segments + `158` skipped empty (`0` failed; `1757.664s` synthesized audio; cold-cache full 509-segment wall time not isolated in this run) |
| **Audio Synchronization** | `39.12s` (`39.122s`) | `max_tempo=1.35`; `281` natural, `199` stretched, `69` tempo-capped & shifted, `0` failed, `0.0s` tail overflow, `1967.659s` dubbed WAV |
| **MP4 Export & Validation** | `27.08s` (`27.083s`) | `stream_copy` (`fallback_used=False`); `454,866,321` bytes (~433.79 MiB), `playable=True`, H.264 + AAC `48000 Hz` mono, `1967.659s` |

*(Stage 1 download/extraction elapsed time was not logged separately in `RUN1` artifacts because `RUN1` operated from the previously ingested `HzEwM8PEBDU` video/WAV on `D:\DubFlow_Cache`.)*

> **Playback QA Note (`RUN1`):** Manual playback QA completed with warnings—some English translation inaccuracies remained (including number, name, and acronym issues), approximately 13 seconds of narration were missing, and the existing limitations below remain applicable.

### Two-Hour Candidate Status (`xWqix6lNao8`)

The pre-screened 2-hour benchmark candidate (`xWqix6lNao8`, ~`8010s`) **did not complete an end-to-end live benchmark**, so no 2-hour processing times, telemetry, or dubbed output metrics are claimed. Long-video architectural readiness—600-second chunked audio streaming, 5-second bounded WAV assembly, multi-level checkpoints, `30s` Edge TTS receive timeouts, `+15%` disk-space preflight checks, and `8010.0s` export duration precision boundary tests—is verified via source inspection and the offline test suite (`308` passing tests).

---

## Known Limitations

- **Whisper `small` Hindi Domain Accuracy:** Direct Whisper `task="translate"` on `small` produces occasional semantic mistranslations on technical or domain-specific Hindi terms (e.g., *parmanu*/nuclear terms), mixed-script original text artifacts, and literal idiom translations.
- **Entities, Acronyms & Numbers:** Proper names, dates, numbers, and spoken English acronyms (`NPT`, `CIA`) can be misheard or split into spaced letters, producing awkward Edge TTS phrasing.
- **Unaligned / Empty Segments:** Independent two-pass `transcribe` and `translate` decoding can leave `unaligned_empty` segments (`158` of `667` in `RUN1`). While many reflect clauses merged into neighboring segments, short utterances omitted by Whisper's translate pass remain silent (~13s missing narration observed in `RUN1`).
- **Edge TTS Online Dependency & Throttling:** Edge TTS runs sequentially (`concurrency=1`) over Microsoft's online endpoint; multi-hour sessions can encounter WebSocket close-1006, timeouts, or DNS failures requiring `dubflow resume`.
- **Synchronization Drift Under Dense Speech:** Segments exceeding `1.35x` speedup shift forward rather than clipping until pauses absorb the drift; if cumulative tail overflow exceeds `0.10s`, export fails closed (`DurationMismatchError`).
- **CPU-First Throughput & Unverified GPU:** Default settings target CPU `int8` execution; long runs require keeping Windows awake, and GPU/CUDA inference is neither enabled nor validated.

---

## Troubleshooting

| Symptom / Error | Likely Cause | Supported Resolution |
| --- | --- | --- |
| `Required tool 'ffmpeg' (or 'ffprobe') was not found on PATH.` | FFmpeg binaries are missing or not on `PATH` | Install FFmpeg (with `librubberband` recommended) and add its `bin` folder to `PATH`, or pass `--ffmpeg-bin <PATH> --ffprobe-bin <PATH>` to `dub` / `resume` |
| `UnknownDownloadSizeError` / `Video is unavailable` | Stream only offers HLS (`m3u8`), omits exact `filesize`, or video is restricted | Verify the video is public with progressive/non-HLS MP4/M4A formats; DubFlow fails closed rather than starting unbounded downloads |
| `InsufficientDiskSpaceError` | Cache drive (`D:\` by default) lacks estimated space + 15% safety margin | Free disk space or set `DUBFLOW_CACHE_ROOT` to a drive with sufficient capacity |
| `TTSSynthesisError: TTS circuit breaker opened...` | `5` consecutive transient Edge TTS/DNS/network failures occurred | Verify connectivity to `speech.platform.bing.com:443` and run `dubflow resume <job_id>` (pass `--local-only` for cached Whisper weights) |
| Interruption or system sleep during `dub` | PC slept or process terminated mid-run | Keep Windows awake during long runs; `job.lock` releases on exit and progress resumes with `dubflow resume <job_id>` using matching flags |

---

## Future Improvements *(Not Currently Implemented)*

- **Full Live 2-Hour Benchmark Verification:** Execute and log a complete end-to-end 2-hour Hindi video run covering live Edge TTS throughput, sleep-free execution, and final MP4 timing validation.
- **Improved Terminology & Translation Accuracy:** Evaluate larger/quantized multilingual Whisper models or dedicated post-ASR text translation/glossary normalization for proper nouns, numbers, acronyms, and technical terms.
- **Offline TTS Fallback:** Implement local neural TTS integration (utilizing the reserved `Models\piper` cache directory) for offline fallback when Edge TTS throttles or loses connectivity.
- **Validated GPU Acceleration:** Add profiled CUDA inference and VRAM guards for faster Stage 2 processing on supported hardware.
