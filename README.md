# DubFlow AI

DubFlow AI (`v0.1.0`) is a Python-based automated YouTube-to-English video dubbing CLI built around **zero paid APIs** and **local CPU-first speech processing** paired with Microsoft Edge TTS (`edge-tts`) and FFmpeg. Given a YouTube video URL, it validates and downloads the source video, extracts mono 16 kHz PCM audio, transcribes and translates speech into English using chunked Faster-Whisper inference, synthesizes English voice segments via Edge TTS, synchronizes speech onto the original timeline without truncation, and exports a validated dubbed MP4.

> **Connectivity & Hardware Scope:** Whisper transcription and translation run locally on CPU (`int8`) using cached Hugging Face weights (supporting `--local-only`), while YouTube ingestion (`yt-dlp`) and Edge TTS (`edge-tts`) require internet access. GPU acceleration is neither enabled by default nor validated in production runs.

---

## Key Features

- **YouTube URL Validation & Safe Download:** Validates single-video YouTube URLs (`watch`, `youtu.be`, `shorts`, `live`, `embed`, `v`), rejects playlists (`noplaylist=True`), enforces non-HLS streams with exact `filesize` metadata, pins exact `format_id`s, and verifies downloaded formats.
- **FFmpeg Audio Extraction:** Extracts 16 kHz mono `pcm_s16le` WAV tracks via FFmpeg with `ffprobe` stream validation and preflighted PCM size checks.
- **Chunked Speech Transcription:** Streams audio in bounded 600-second windows split near low-RMS pauses using `faster-whisper` (`small`, CPU `int8`, 6 threads by default), with Silero VAD filtering and language-confidence locking (`min_language_probability=0.50`).
- **English Translation & Alignment:** Runs multilingual Whisper `task="translate"` (with automatic passthrough for English sources), anti-hallucination decoder defaults (`condition_on_previous_text=False`, `no_repeat_ngram_size=3`, `repetition_penalty=1.1`), tiny-segment capture prevention, contiguous span recovery, orphan translation preservation, and conservative consecutive-loop deduplication (`ALIGNMENT_STRATEGY_VERSION=3`), exporting JSON, TXT, and SRT files.
- **Segment-Level Edge TTS Synthesis & Caching:** Synthesizes non-empty English segments with `en-US-AndrewMultilingualNeural` (`connect_timeout=10`, `receive_timeout=30`, inner retries disabled), normalizes to 24 kHz mono `pcm_s16le` WAV, verifies every WAV via `ffprobe`, caches by canonical SHA-256 synthesis key, and writes per-segment SHA-256 checkpoints (`tts_seg_XXXX.json`).
- **Timestamp-Aware Audio Synchronization:** Places each WAV at its target timeline position, looks ahead across empty segments, applies pitch-preserving FFmpeg `rubberband` time-stretching (up to `1.35x`, falling back to `atempo` when needed), shifts overflow speech forward rather than clipping, and assembles the continuous dubbed WAV in bounded 5-second blocks using `soundfile` and `numpy`.
- **MP4 Export & Fail-Closed Validation:** Replaces original audio (`-map 0:v:0 -map 1:a:0`) preferring lossless `-c:v copy` (falling back to `libx264` only when required/eligible), encodes 192 kbps `48000 Hz` mono AAC with `-movflags +faststart`, enforces strict `0.10s` duration overrun bounds (`round(..., 6)`), validates the final MP4 with `ffprobe`, and atomically promotes `.part.mp4` temp outputs.
- **Resumable Execution & Integrity Controls:** Unified `dubflow dub` and `dubflow resume` commands use deterministic job IDs, OS kernel per-job locks (`job.lock`), SHA-256 stage artifact digests, configuration fingerprinting, `+15%` disk-space preflight checks, atomic `os.fsync` + `os.replace` JSON writes, Rich terminal progress bars, and per-stage `processing_seconds` timing summaries.

---

## Technology Stack

| Component | Package / Binary | Role in DubFlow AI |
| --- | --- | --- |
| **Runtime** | Python `>=3.11,<3.12` (tested on `3.11.5`) | Core application runtime and CLI entrypoint (`dubflow`) |
| **Speech ASR & Translation** | `faster-whisper>=1.1.0` (`CTranslate2`) | Local CPU `int8` chunked transcription and English `task="translate"` |
| **Text-to-Speech** | `edge-tts>=7.0.0` (`aiohttp`) | Online neural English voice synthesis (`en-US-AndrewMultilingualNeural`) |
| **YouTube Ingestion** | `yt-dlp>=2025.1.15` | Metadata extraction, non-HLS exact-size format selection, stream download |
| **Media Processing & Muxing** | `ffmpeg` & `ffprobe` (`librubberband` / `atempo`) | Audio extraction, WAV normalization, pitch-preserving stretch (`rubberband`, fallback `atempo`), MP4 stream-copy/muxing, stream validation |
| **Audio I/O & Array Streaming** | `soundfile>=0.13.0`, `numpy` | Seek-based 600s chunk reading and 5s block-wise `.dubbed.wav` assembly |
| **Terminal UI** | `rich>=13.9.0`, `argparse` (stdlib) | Live progress bars, status warnings, and structured Rich summary tables |
| **Checkpoint & Storage Layer** | Stdlib (`hashlib`, `json`, `tempfile`, `msvcrt`/`fcntl`) | Atomic JSON writes, SHA-256 validation, drive-space preflight, OS file locks |
| **Test Suite** | `pytest>=8.3.0` | Offline unit and integration verification (`280` passing tests) |

---

## Architecture

DubFlow AI splits execution into five resumable stages coordinated by `run_dubbing_pipeline` / `resume_dubbing_pipeline` ([`src/dubflow/pipeline/runner.py`](src/dubflow/pipeline/runner.py)):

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

Every stage reads inputs from validated upstream metadata, checks filesystem free space with a `15%` safety margin before writing, stages temporary media in `Temp/`, and records SHA-256 digests into `job.json` upon stage completion so `dubflow resume <job_id>` only re-runs uncompleted or invalidated work.

---

## Installation and Setup

### 1. Prerequisites

- **OS:** Windows (verified on Windows 11 with Python `3.11.5`; POSIX `fcntl` locking is also present in code)
- **Python:** Python `3.11.x` (`requires-python = ">=3.11,<3.12"` in `pyproject.toml`)
- **FFmpeg & ffprobe:** Must be installed and available on `PATH` (or passed explicitly via `--ffmpeg-bin` / `--ffprobe-bin` for pipeline runs). A build with **`librubberband`** filter support is strongly recommended for higher-quality pitch-preserving stretching; if `rubberband` is unavailable in FFmpeg (or `--no-rubberband` is passed), DubFlow falls back to FFmpeg `atempo`.

Verify FFmpeg availability and `rubberband` support:

```powershell
ffmpeg -version
ffprobe -version
ffmpeg -hide_banner -filters | findstr rubberband
```

### 2. Create Virtual Environment and Install

From the project root (`C:\Projects\DubFlow AI`):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

Optional test dependencies (if running the offline test suite):

```powershell
pip install pytest
```

Verify installation:

```powershell
dubflow --version
dubflow info
```

### 3. Configure Cache Directory

By default, DubFlow AI stores all caches, downloads, model weights, checkpoints, and exports at `D:\DubFlow_Cache`. To override the root location for a session, set `DUBFLOW_CACHE_ROOT` before invoking the CLI:

```powershell
$env:DUBFLOW_CACHE_ROOT = "<YOUR_CACHE_ROOT_PATH>"
```

When invoked, `CachePaths.configure_process_env()` sets `DUBFLOW_CACHE_ROOT`, `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `HF_HUB_CACHE`, `PIPER_CACHE_DIR`, `TMPDIR`, `TEMP`, and `TMP` to subdirectories under the cache root so `C:\` system storage is not filled by temporary files or Whisper downloads.

---

## Cache and Storage Layout

Verified directory structure created by `CachePaths` (`src/dubflow/config.py`, default root `D:\DubFlow_Cache`):

| Directory | Path Under Cache Root | Purpose & Retention |
| --- | --- | --- |
| **Downloads** | `<root>\Downloads` | Downloaded YouTube source videos (`<sanitized_title>_<video_id>.mp4`, preserved) |
| **Audio** | `<root>\Audio` | Extracted 16 kHz WAVs + `.metadata.json`, `tts\<stem>\` segment WAVs & `.tts.json`, and `synced\<stem>\` `.dubbed.wav` & `.sync.json` |
| **Chunks** | `<root>\Chunks\<job_id>` | Per-job execution lock (`job.lock`), job state (`job.json`), `transcribe_chunk_XXXX.json`, `translate_chunk_XXXX.json`, and `tts_seg_XXXX.json` |
| **Transcripts** | `<root>\Transcripts` | Exported `.transcript.json`, `.original.txt`, `.english.txt`, `.original.srt`, `.english.srt` |
| **Models** | `<root>\Models\huggingface` (`Models\piper` unused dir) | Cached Faster-Whisper Hugging Face model weights (e.g., `Systran/faster-whisper-small`) |
| **Output** | `<root>\Output` | Final validated `_dubbed.mp4` videos and `_dubbed.export.json` reports (preserved) |
| **Temp** | `<root>\Temp` | Disposable `.part.*` files and temporary stretch WAVs cleaned after use |

- **Disk Preflight:** Download, audio extraction, TTS, sync, and export stages calculate estimated byte requirements and verify drive free space with a `0.15` (`15%`) safety margin before proceeding (`InsufficientDiskSpaceError` / `UnknownDownloadSizeError` fail closed).
- **Protected Paths & Atomic Writes:** All JSON checkpoints, manifests, and reports write to same-directory temp files, call `os.fsync()`, and atomically swap via `os.replace()` while blocking writes into protected media/output directories (`StorageSafetyError`).

---

## CLI Usage

The package installs the `dubflow` console script (`python -m dubflow.cli` works equivalently).

### Environment Check (`info`)

```powershell
dubflow info
```

Prints Python executable path, cache locations (`root`, `Transcripts`, `HF cache`, and `TTS cache` under `Audio\tts` with the active `edge-tts` default voice), and detected `ffmpeg` / `ffprobe` binaries.

### Full End-to-End Pipeline (`dub`)

Runs all five stages (`ingest` → `speech` → `tts` → `sync` → `export`). By default, `dub` resumes automatically if an existing matching checkpoint is found for the URL's derived `job_id`.

```powershell
dubflow dub "https://www.youtube.com/watch?v=<VIDEO_ID>"
```

Common options on `dub` (and `resume`):

- **Job & Cache Control:** `--job-id <ID>`, `--no-resume` (start a fresh non-colliding job ID), `--local-only` (fail if Whisper model is not cached locally), `--force` (regenerate/overwrite existing outputs), `--ffmpeg-bin <PATH>`, `--ffprobe-bin <PATH>`
- **Speech & Decoder Controls:** `--model <size>` (default `small`), `--device <dev>` (default `cpu`), `--compute-type <type>` (default `int8`), `--cpu-threads <N>` (default `6`), `--beam-size <N>` (default `5`), `--max-chunk-seconds <N>` (default `600`), `--no-vad`, `--vad-parameters <JSON>`, `--word-timestamps` / `--no-word-timestamps` (default disabled), `--condition-on-previous-text` / `--no-condition-on-previous-text` (default disabled), `--no-repeat-ngram-size <N>` (default `3`), `--repetition-penalty <FLOAT>` (default `1.1`), `--hallucination-silence-threshold <FLOAT>`, `--initial-prompt <TEXT>`, `--language <CODE>`, `--min-language-probability <FLOAT>` (default `0.5`), `--strict-language-detection`
- **TTS & Sync Controls:** `--voice <NAME>` (default `en-US-AndrewMultilingualNeural`), `--rate <VAL>` (default `+0%`), `--volume <VAL>` (default `+0%`), `--pitch <VAL>` (default `+0Hz`), `--max-tempo <FLOAT>` (default `1.35`), `--no-rubberband` (use `atempo` instead of `librubberband`)

Example using local Whisper cache and explicit language hint:

```powershell
dubflow dub "https://www.youtube.com/watch?v=<VIDEO_ID>" --local-only --language hi
```

### Resume an Interrupted or Failed Job (`resume`)

If a long job fails mid-run (for example, when Edge TTS trips its circuit breaker due to transient network outages or throttling), the CLI prints the `dubflow resume <job_id>` command. Completed stages, completed 600s Whisper chunks, and validated TTS segment WAVs are reused without rerunning earlier stages:

```powershell
dubflow resume <JOB_ID> --local-only
dubflow resume <JOB_ID> --url "https://www.youtube.com/watch?v=<VIDEO_ID>"
```

*(Note: configuration flags passed to `resume` must match the checkpoint's saved `config_fingerprint`.)*

### Standalone Stage Commands

DubFlow AI also exposes each individual stage as a standalone subcommand:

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

*(Note: standalone `ingest`, `tts`, `sync`, and `export` support `--ffmpeg-bin` and `--ffprobe-bin`, and `transcribe` supports `--ffmpeg-bin`; standalone `transcribe` also supports Whisper speech/decoder/VAD flags, `--model`, and `--local-only`; standalone `tts` supports `--voice`, `--rate`, `--volume`, `--pitch`, and `--force`; standalone `sync` supports `--transcript`, `--source-media`, `--max-tempo`, `--no-rubberband`, and `--force`; standalone `export` supports `--video`, `--audio`, and `--force`.)*

---

## Pipeline Reliability

- **Job-Level Checkpoints (`job.json`):** Tracks stage states (`pending`, `in_progress`, `completed`, `failed`), output file paths, source identity, configuration fingerprint, and SHA-256 artifact digests before reusing completed stages.
- **600-Second Chunk Checkpointing:** Transcription (`transcribe_chunk_XXXX.json`) and translation (`translate_chunk_XXXX.json`) persist validated segments after every ~600s chunk along with source SHA-256 and decoder fingerprints.
- **Segment-Level TTS Checkpoints:** Each synthesized WAV (`seg_XXXX_<cache_key>.wav`) is validated with `ffprobe` and checkpointed (`tts_seg_XXXX.json`) with text hash, output file size, and WAV SHA-256 before moving to the next segment. Previously valid WAVs are preserved even if a later `--force` overwrite fails prior to `os.replace`.
- **Single-Layer Retry, Backoff & Circuit Breaker:** `edge_tts.Communicate` runs with `max_retries=0`, `connect_timeout=10`, and `receive_timeout=30` under DubFlow's outer retry loop (`tts_max_retries=3`, jittered exponential backoff `1.5s` base up to `15.0s` cap). Known transient network/DNS errors (`aiohttp.ClientConnectorDNSError`, `ClientError`, WebSocket errors, retryable HTTP 408/429/5xx) retry and increment a failure streak; permanent FS errors (`ENOSPC`, `EACCES`, `ENOENT`, etc.) fail fast. After `5` consecutive transient segment failures, the circuit breaker aborts cleanly and flushes the `.tts.json` manifest so progress is saved.
- **OS Per-Job Locking:** `acquire_job_lock` takes an exclusive non-blocking kernel byte lock (`msvcrt.LK_NBLCK` on Windows; `fcntl.flock` on POSIX) on `<job_dir>\job.lock` to reject concurrent runs of the same `job_id`, automatically releasing if a process crashes.
- **Fail-Closed Export Validation:** Rejects exports when `sync_tail_overflow_seconds > 0.10` or `round(dubbed_duration - source_container_duration, 6) > 0.10` (avoiding silent truncation or IEEE-754 boundary rounding errors on multi-hour durations), and verifies post-mux streams, codecs, resolution, FPS, rotation, and start-time offsets before replacing the final output.

---

## Benchmark Results (30-Minute Reference Run — RUN1)

A real ~33-minute Hindi documentary (`HzEwM8PEBDU`, container duration `1967.659s`, `1920x1080` H.264 @ `30/1` FPS) was processed end-to-end across Stage 2–5 artifacts on CPU (`small`, `int8`, `word_timestamps=False`, `vad_enabled=True`) in the post-Stage-7.6.3 quality retest (`RUN1`):

| Stage / Metric | Measured Value (`RUN1`) | Observed Scope & Notes |
| --- | --- | --- |
| **Source Duration** | `1967.659s` (~32 min 48 sec) | `1920x1080` H.264 video (`1967.567s` video stream) |
| **Speech Transcription** | `1158.46s` (`1158.461s`) | CPU `int8`, `small`, auto-detected `hi` (prob `0.73`), `667` final aligned segments |
| **English Translation** | `294.74s` | Strategy `whisper_translate`; `499 ok`, `10 orphan_translation`, `158 unaligned_empty` |
| **TTS Synthesis (`edge-tts`)** | `219.16s` (`219.164s`) | `27` newly synthesized + `482` validated cached segments + `158` skipped empty (`0` failed; `1757.664s` synthesized audio; cold-cache full 509-segment wall time not isolated in this run) |
| **Audio Synchronization** | `39.12s` (`39.122s`) | `max_tempo=1.35`; `281` natural, `199` stretched, `69` tempo-capped & shifted, `0` failed, `0.0s` tail overflow, `1967.659s` dubbed WAV |
| **MP4 Export & Validation** | `27.08s` (`27.083s`) | `stream_copy` (`fallback_used=False`); `454,866,321` bytes (~433.79 MiB), `playable=True`, H.264 + AAC `48000 Hz` mono, `1967.659s` |

*(Stage 1 download/extraction elapsed time was not logged separately in `RUN1` artifacts because `RUN1` operated from the previously ingested `HzEwM8PEBDU` video/WAV on `D:\DubFlow_Cache`.)*

---

## Two-Hour Video Requirement

The assignment specifies a 2-hour video scenario in addition to the 30-minute benchmark. Long-video architectural readiness—including 600-second audio chunking, 5-second bounded WAV assembly, job/chunk/segment checkpoints, `30`s Edge TTS receive timeouts, `+15%` disk-space preflight checks, and `8010.0`s export precision boundary tests—is verified through source inspection and the offline test suite (`280` passing tests), alongside the completed 30-minute `RUN1` run above. A live end-to-end 2-hour video run has not been executed, so no 2-hour processing times or output metrics are reported.

---

## Known Limitations

- **Whisper `small` Hindi Domain Accuracy:** Direct Whisper `task="translate"` on `small` produces occasional semantic mistranslations on technical or domain-specific Hindi terms (e.g., *parmanu*/nuclear terms translated inconsistently in documentary speech), mixed-script text artifacts in original transcripts, and literal idiom translations.
- **Entities, Acronyms & Numbers:** Proper names, dates, numbers, and spoken English acronyms (`NPT`, `CIA`) can be misheard or split awkwardly into spaced letters, producing less natural Edge TTS phrasing.
- **Unaligned / Empty Segments:** Independent two-pass `transcribe` and `translate` decoding can cause `unaligned_empty` segments (`158` of `667` in `RUN1`). While many reflect clauses merged into neighboring translated segments (preserving meaning) or silence, short utterances omitted by Whisper's translate pass remain silent in dubbed audio.
- **Edge TTS Online Dependency & Throttling:** Edge TTS requires live connectivity to Microsoft's endpoint and runs sequentially (`concurrency=1`); sustained multi-hour sessions can encounter WebSocket close-1006, timeouts, or DNS failures requiring `dubflow resume`.
- **Synchronization Lag Under Dense Narration:** When speech exceeds `1.35x` speedup, segments shift forward rather than clipping, introducing temporary timing drift until later pauses absorb it; if cumulative tail overflow exceeds `0.10s` past the container end, export intentionally aborts (`DurationMismatchError`).
- **CPU-First Speed & Unverified GPU:** Defaults target CPU `int8` execution; multi-hour jobs are CPU-bound and require keeping Windows awake during runs. GPU/CUDA execution is not configured or validated.

---

## Troubleshooting and Resume Guide

| Symptom / Error | Likely Cause | Supported Resolution |
| --- | --- | --- |
| `Required tool 'ffmpeg' (or 'ffprobe') was not found on PATH.` | FFmpeg binaries are missing or not on `PATH` | Install FFmpeg (with `librubberband` recommended) and add its `bin` folder to `PATH`, or pass `--ffmpeg-bin <PATH> --ffprobe-bin <PATH>` to `dub` / `resume` |
| `UnknownDownloadSizeError` / `Video is unavailable` | Stream only provides HLS (`m3u8`), omits exact `filesize`, or video is restricted/age-gated | Confirm the video is public and provides progressive/non-HLS MP4/M4A formats; DubFlow fails closed by default rather than running unbounded downloads |
| `InsufficientDiskSpaceError` | Free space on cache drive (`D:\` by default) is below estimated need + 15% safety margin | Free disk space on the cache drive or point `DUBFLOW_CACHE_ROOT` to a drive with sufficient capacity |
| `TTSSynthesisError: TTS circuit breaker opened...` | `5` consecutive transient Edge TTS/DNS/network failures occurred | Verify internet connectivity to `speech.platform.bing.com:443` and run `dubflow resume <job_id>` (pass `--local-only` if using cached Whisper model) |
| Interruption / sleep during `dub` | PC slept or process stopped mid-job | Keep system awake during long runs; OS `job.lock` releases cleanly on exit. Resume exact progress with `dubflow resume <job_id>` using matching options |

---

## Project Structure

```text
DubFlow AI/
├── pyproject.toml                   # Package metadata, Python >=3.11,<3.12, dependencies & CLI entrypoint
├── requirements.txt                 # Core runtime & pytest dependency list
├── README.md                        # Project documentation
├── src/dubflow/
│   ├── __init__.py                  # Package version & public config exports
│   ├── config.py                    # CachePaths (D:\DubFlow_Cache routing) & RuntimeSettings defaults
│   ├── cli.py                       # argparse CLI & Rich progress/summary rendering (dub, resume, stage commands)
│   ├── utils/
│   │   └── storage.py               # Atomic JSON writes, protected-path guards, directory containment, disk preflight
│   └── pipeline/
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
└── tests/                           # 13 offline pytest modules (280 passing mocked/unit/integration tests)
```

---

## Future Improvements *(Not Currently Implemented)*

- **Full Live 2-Hour Benchmark Verification:** Execute and record a complete end-to-end 2-hour Hindi video run covering live Edge TTS throughput, sleep-free execution, and final MP4 timing validation.
- **Stronger Hindi-to-English Translation & Terminology Handling:** Evaluate larger/quantized multilingual Whisper models or dedicated post-ASR text translation/glossary normalization for proper nouns, acronyms, and technical vocabulary.
- **Offline TTS Engine Support:** Implement local neural TTS integration (utilizing the reserved `Models\piper` cache path) as an offline fallback when Edge TTS throttles or loses connectivity.
- **Optional Tested GPU Acceleration:** Add validated CUDA inference profiling and fallback guards on constrained VRAM GPUs for faster Stage 2 throughput.
