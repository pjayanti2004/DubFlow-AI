"""Unit tests for Phase 4 segment-based Edge TTS synthesis, caching, and error handling."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from edge_tts.exceptions import NoAudioReceived

from dubflow.config import CachePaths, RuntimeSettings
from dubflow.pipeline import tts
from dubflow.pipeline.metadata import MediaProbeError
from dubflow.pipeline.transcription_models import TranscriptSegment
from dubflow.pipeline.tts import (
    TTSSynthesisError,
    build_tts_normalize_command,
    compute_tts_cache_key,
    synthesize_segments,
    verify_edge_voice,
)
from dubflow.pipeline.tts_models import (
    TTSInputError,
    load_segments_from_transcript_json,
)


def test_compute_tts_cache_key_changes_with_settings_and_format() -> None:
    base = compute_tts_cache_key(
        "Hello world.",
        voice="en-US-AndrewMultilingualNeural",
        rate="+0%",
        volume="+0%",
        pitch="+0Hz",
        sample_rate=24000,
        channels=1,
    )
    assert base == compute_tts_cache_key(
        "  Hello world.  ",
        voice="en-US-AndrewMultilingualNeural",
        rate="+0%",
        volume="+0%",
        pitch="+0Hz",
        sample_rate=24000,
        channels=1,
    )
    assert base != compute_tts_cache_key(
        "Hello world.",
        voice="en-US-EmmaMultilingualNeural",
        rate="+0%",
        volume="+0%",
        pitch="+0Hz",
        sample_rate=24000,
        channels=1,
    )
    assert base != compute_tts_cache_key(
        "Hello world.",
        voice="en-US-AndrewMultilingualNeural",
        rate="+10%",
        volume="+0%",
        pitch="+0Hz",
        sample_rate=24000,
        channels=1,
    )
    assert base != compute_tts_cache_key(
        "Hello world.",
        voice="en-US-AndrewMultilingualNeural",
        rate="+0%",
        volume="+0%",
        pitch="+0Hz",
        sample_rate=16000,
        channels=1,
    )


def test_build_tts_normalize_command() -> None:
    cmd = build_tts_normalize_command(
        input_audio_path=Path("in.part.mp3"),
        output_wav_path=Path("out.part.wav"),
        ffmpeg_bin="ffmpeg",
        sample_rate=24000,
        channels=1,
    )
    assert cmd == [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        "in.part.mp3",
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "24000",
        "-ac",
        "1",
        "-f",
        "wav",
        "-loglevel",
        "error",
        "out.part.wav",
    ]


def test_load_segments_from_transcript_json(tmp_path: Path) -> None:
    json_path = tmp_path / "demo.transcript.json"
    json_path.write_text(
        json.dumps(
            {
                "transcription": {
                    "segments": [
                        {
                            "index": 0,
                            "start": 0.5,
                            "end": 3.2,
                            "original_text": "Hola",
                            "english_text": "Hello",
                            "translation_status": "ok",
                        },
                        {
                            "index": 1,
                            "start": 3.2,
                            "end": 4.0,
                            "original_text": "Mundo",
                            "english_text": "",
                            "translation_status": "unaligned_empty",
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    stem, segments = load_segments_from_transcript_json(json_path)
    assert stem == "demo"
    assert len(segments) == 2
    assert segments[0].english_text == "Hello"
    assert segments[1].english_text == ""

    with pytest.raises(TTSInputError, match="does not exist"):
        load_segments_from_transcript_json(tmp_path / "missing.json")


def test_verify_edge_voice_retries_and_rejects_unknown_voice() -> None:
    attempts = 0

    async def flaky_lister():
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise TimeoutError("transient timeout")
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    verify_edge_voice(
        "en-US-AndrewMultilingualNeural",
        voice_lister=flaky_lister,
        max_retries=2,
        retry_base_delay=0.0,
        sleep_fn=lambda _: None,
    )
    assert attempts == 2

    async def known_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    with pytest.raises(TTSInputError, match="not found"):
        verify_edge_voice("en-US-NonExistentNeural", voice_lister=known_lister)


def _mock_ffmpeg_and_ffprobe(
    monkeypatch: pytest.MonkeyPatch,
    *,
    duration_by_name: dict[str, float] | None = None,
    sample_rate: int = 24000,
) -> None:
    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        out_path = Path(cmd[-1])
        out_path.write_bytes(b"RIFFfakewav")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    def fake_probe(path: Path, ffprobe_bin: str | None = None) -> dict[str, object]:
        dur = 1.8
        if duration_by_name:
            for key, val in duration_by_name.items():
                if key in path.name:
                    dur = val
                    break
        return {
            "streams": [
                {
                    "codec_type": "audio",
                    "codec_name": "pcm_s16le",
                    "sample_rate": str(sample_rate),
                    "channels": 1,
                    "duration": str(dur),
                }
            ],
            "format": {"duration": str(dur)},
        }

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(tts, "probe_media", fake_probe)


def test_synthesize_segments_skips_empty_generates_and_reuses_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    segments = [
        TranscriptSegment(index=0, start=0.0, end=2.5, original_text="A", english_text="First sentence."),
        TranscriptSegment(index=1, start=2.5, end=3.5, original_text="B", english_text=""),
        TranscriptSegment(index=2, start=3.5, end=6.0, original_text="C", english_text="Second sentence."),
    ]

    synth_calls: list[str] = []
    voice_checks = 0

    async def fake_lister():
        nonlocal voice_checks
        voice_checks += 1
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def fake_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        synth_calls.append(text)
        out_mp3.write_bytes(b"fake-mp3-bytes")

    # Run 1: generates 2, skips 1
    res1 = synthesize_segments(
        segments,
        transcript_stem="demo",
        cache_paths=paths,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=fake_synth,
        sleep_fn=lambda _: None,
    )

    assert voice_checks == 1
    assert synth_calls == ["First sentence.", "Second sentence."]
    assert res1.generated_count == 2
    assert res1.skipped_count == 1
    assert res1.cached_count == 0
    assert res1.failed_count == 0
    assert res1.segments[0].audio_path and res1.segments[0].audio_path.exists()
    assert res1.segments[1].audio_path is None
    assert res1.segments[1].status == "skipped_empty"
    assert res1.manifest_path.exists()
    assert list(paths.temp.iterdir()) == []

    # Verify manifest fields
    manifest = json.loads(res1.manifest_path.read_text(encoding="utf-8"))
    assert manifest["summary"]["generated"] == 2
    assert manifest["summary"]["skipped_empty"] == 1
    assert manifest["segments"][0]["original_start"] == 0.0
    assert manifest["segments"][0]["original_end"] == 2.5
    assert manifest["segments"][0]["voice"] == "en-US-AndrewMultilingualNeural"

    # Run 2: all non-empty segments hit cache with ZERO network calls
    synth_calls.clear()
    res2 = synthesize_segments(
        segments,
        transcript_stem="demo",
        cache_paths=paths,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=fake_synth,
        sleep_fn=lambda _: None,
    )
    assert voice_checks == 1  # not called again!
    assert synth_calls == []  # zero synthesis calls!
    assert res2.cached_count == 2
    assert res2.skipped_count == 1
    assert res2.generated_count == 0


def test_synthesize_segments_regenerates_corrupt_cached_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()

    seg = TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Hello again.")
    key = compute_tts_cache_key(
        "Hello again.",
        voice="en-US-AndrewMultilingualNeural",
        rate="+0%",
        volume="+0%",
        pitch="+0Hz",
        sample_rate=24000,
        channels=1,
    )
    corrupt_wav = paths.audio / "tts" / "demo" / f"seg_0000_{key}.wav"
    corrupt_wav.parent.mkdir(parents=True, exist_ok=True)
    corrupt_wav.write_bytes(b"corrupt")

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        Path(cmd[-1]).write_bytes(b"RIFFvalidwav")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    def fake_probe(path: Path, ffprobe_bin: str | None = None) -> dict[str, object]:
        if path.read_bytes() == b"corrupt":
            raise MediaProbeError("Invalid header")
        return {
            "streams": [
                {
                    "codec_type": "audio",
                    "codec_name": "pcm_s16le",
                    "sample_rate": "24000",
                    "channels": 1,
                    "duration": "1.2",
                }
            ],
            "format": {"duration": "1.2"},
        }

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(tts, "probe_media", fake_probe)

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def fake_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        out_mp3.write_bytes(b"mp3")

    res = synthesize_segments(
        [seg],
        transcript_stem="demo",
        cache_paths=paths,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=fake_synth,
        sleep_fn=lambda _: None,
    )
    assert res.generated_count == 1
    assert corrupt_wav.read_bytes() == b"RIFFvalidwav"


def test_synthesize_segments_retries_and_preserves_partial_success_across_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    segments = [
        TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Segment zero."),
        TranscriptSegment(index=1, start=2.0, end=4.0, original_text="B", english_text="Segment one."),
        TranscriptSegment(index=2, start=4.0, end=6.0, original_text="C", english_text="Segment two."),
    ]

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    attempts_seg1 = 0
    fail_seg1 = True

    async def flaky_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        nonlocal attempts_seg1
        if text == "Segment one.":
            attempts_seg1 += 1
            if fail_seg1:
                raise NoAudioReceived("Simulated Edge TTS failure")
        out_mp3.write_bytes(b"mp3-ok")

    # Run 1: segment 1 fails after retries, segments 0 and 2 succeed and are preserved!
    with pytest.raises(TTSSynthesisError, match="1 of 3 TTS segment\\(s\\) failed") as exc_info:
        synthesize_segments(
            segments,
            transcript_stem="partial",
            cache_paths=paths,
            max_retries=2,
            retry_base_delay=0.0,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=flaky_synth,
            sleep_fn=lambda _: None,
        )

    assert attempts_seg1 == 3  # 1 initial + 2 retries
    partial_res = exc_info.value.result
    assert partial_res is not None
    assert partial_res.generated_count == 2
    assert partial_res.failed_count == 1
    assert partial_res.segments[0].audio_path and partial_res.segments[0].audio_path.exists()
    assert partial_res.segments[1].status == "failed"
    assert "NoAudioReceived" in (partial_res.segments[1].error or "") or "Simulated" in (partial_res.segments[1].error or "")
    assert partial_res.segments[2].audio_path and partial_res.segments[2].audio_path.exists()
    assert list(paths.temp.iterdir()) == []  # temp .part files cleaned up!

    # Run 2: segments 0 and 2 come from cache; only segment 1 is synthesized!
    fail_seg1 = False
    attempts_seg1 = 0
    res_rerun = synthesize_segments(
        segments,
        transcript_stem="partial",
        cache_paths=paths,
        max_retries=2,
        retry_base_delay=0.0,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=flaky_synth,
        sleep_fn=lambda _: None,
    )
    assert attempts_seg1 == 1
    assert res_rerun.cached_count == 2
    assert res_rerun.generated_count == 1
    assert res_rerun.failed_count == 0


# ---------------------------------------------------------------------------
# Stage 7.3.1: Single-layer retry, jitter, circuit breaker, atomic manifest, preflight
# ---------------------------------------------------------------------------


def _make_client_response_error(status: int, message: str = "http error") -> Exception:
    import aiohttp
    from yarl import URL

    req_info = aiohttp.RequestInfo(
        url=URL("https://example.invalid/tts"),
        method="GET",
        headers={},
        real_url=URL("https://example.invalid/tts"),
    )
    return aiohttp.ClientResponseError(req_info, (), status=status, message=message)


def test_default_edge_synthesize_disables_inner_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import edge_tts

    captured_kwargs: list[dict[str, object]] = []

    class FakeCommunicate:
        def __init__(self, **kwargs: object) -> None:
            captured_kwargs.append(kwargs)

        async def save(self, path: str) -> None:
            Path(path).write_bytes(b"mp3")

    monkeypatch.setattr(edge_tts, "Communicate", FakeCommunicate)
    out = tmp_path / "seg.part.mp3"
    asyncio.run(tts._default_edge_synthesize("Hello", "en-US-AndrewMultilingualNeural", "+0%", "+0%", "+0Hz", out))

    assert len(captured_kwargs) == 1
    assert captured_kwargs[0]["max_retries"] == 0
    assert out.exists()


def test_outer_retries_bounded_with_jitter_and_max_delay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from edge_tts.exceptions import ConnectionClosedBeforeAudio

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    seg = TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Retry bounded.")
    attempts = 0
    recorded_sleeps: list[float] = []

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def always_disconnect(*args: object) -> None:
        nonlocal attempts
        attempts += 1
        raise ConnectionClosedBeforeAudio("WS closed")

    with pytest.raises(TTSSynthesisError):
        synthesize_segments(
            [seg],
            transcript_stem="bounded",
            cache_paths=paths,
            max_retries=3,
            retry_base_delay=1.5,
            retry_max_delay=4.0,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=always_disconnect,
            sleep_fn=recorded_sleeps.append,
            jitter_fn=lambda lo, hi: hi,  # upper bound: [1.5, 3.0, 4.0]
        )

    assert attempts == 4  # tts_max_retries + 1
    assert recorded_sleeps == [1.5, 3.0, 4.0]

    # Lower jitter bound is 50% of capped delay: [0.75, 1.5, 2.0].
    attempts = 0
    recorded_sleeps.clear()
    with pytest.raises(TTSSynthesisError):
        synthesize_segments(
            [seg],
            transcript_stem="bounded_low",
            cache_paths=paths,
            max_retries=3,
            retry_base_delay=1.5,
            retry_max_delay=4.0,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=always_disconnect,
            sleep_fn=recorded_sleeps.append,
            jitter_fn=lambda lo, hi: lo,
        )
    assert attempts == 4
    assert recorded_sleeps == [0.75, 1.5, 2.0]


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: __import__("edge_tts.exceptions", fromlist=["ConnectionClosedBeforeAudio"]).ConnectionClosedBeforeAudio("closed"),
        lambda: __import__("edge_tts.exceptions", fromlist=["IncompleteAudio"]).IncompleteAudio("truncated"),
        lambda: __import__("edge_tts.exceptions", fromlist=["NoAudioReceived"]).NoAudioReceived("no audio"),
        lambda: __import__("edge_tts.exceptions", fromlist=["WebSocketError"]).WebSocketError("ws err"),
        lambda: ConnectionResetError("reset by peer"),
        lambda: TimeoutError("timed out"),
        lambda: _make_client_response_error(429, "rate limited"),
        lambda: _make_client_response_error(503, "service unavailable"),
    ],
)
def test_transient_errors_are_retried_and_can_recover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc_factory
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    seg = TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Recoverable.")
    calls = 0

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def transient_then_ok(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise exc_factory()
        out_mp3.write_bytes(b"mp3-ok")

    res = synthesize_segments(
        [seg],
        transcript_stem="transient_ok",
        cache_paths=paths,
        max_retries=2,
        retry_base_delay=0.0,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=transient_then_ok,
        sleep_fn=lambda _: None,
    )
    assert calls == 2
    assert res.generated_count == 1


def test_empty_audio_stream_retries_as_transient(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    seg = TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Empty once.")
    calls = 0

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def empty_then_ok(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            out_mp3.write_bytes(b"")  # empty stream on first attempt
            return
        out_mp3.write_bytes(b"mp3-ok")

    res = synthesize_segments(
        [seg],
        transcript_stem="empty_retry",
        cache_paths=paths,
        max_retries=2,
        retry_base_delay=0.0,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=empty_then_ok,
        sleep_fn=lambda _: None,
    )
    assert calls == 2
    assert res.generated_count == 1


@pytest.mark.parametrize(
    "perm_factory",
    [
        lambda: _make_client_response_error(400, "bad request"),
        lambda: _make_client_response_error(404, "not found"),
        lambda: PermissionError("permission denied"),
        lambda: OSError(__import__("errno").ENOSPC, "No space left on device"),
        lambda: __import__("edge_tts.exceptions", fromlist=["UnexpectedResponse"]).UnexpectedResponse("bad protocol"),
    ],
)
def test_permanent_http_disk_and_permission_errors_fail_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, perm_factory
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    seg = TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Permanent fail.")
    calls = 0
    sleeps: list[float] = []

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def fail_perm(*args: object) -> None:
        nonlocal calls
        calls += 1
        raise perm_factory()

    with pytest.raises(TTSSynthesisError) as exc_info:
        synthesize_segments(
            [seg],
            transcript_stem="perm_fail",
            cache_paths=paths,
            max_retries=3,
            retry_base_delay=1.5,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=fail_perm,
            sleep_fn=sleeps.append,
        )

    assert calls == 1  # Zero retries!
    assert sleeps == []
    assert exc_info.value.result is not None
    assert exc_info.value.result.failed_count == 1
    assert list(paths.temp.iterdir()) == []


def test_circuit_breaker_opens_stops_network_preserves_cache_and_resets_streak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubflow.pipeline.tts import TTSProgress

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    # First pre-seed segment 3 as valid cached WAV; segments 0..7 will test streak reset + breaker open.
    segments = [
        TranscriptSegment(index=i, start=float(i * 2), end=float((i + 1) * 2), original_text=f"O{i}", english_text=f"Line {i}")
        for i in range(8)
    ]
    key3 = compute_tts_cache_key(
        "Line 3",
        voice="en-US-AndrewMultilingualNeural",
        rate="+0%",
        volume="+0%",
        pitch="+0Hz",
        sample_rate=24000,
        channels=1,
    )
    out_dir = paths.audio / "tts" / "breaker"
    out_dir.mkdir(parents=True, exist_ok=True)
    cached_seg3 = out_dir / f"seg_0003_{key3}.wav"
    cached_seg3.write_bytes(b"RIFFvalidcached")

    # Pre-seed segment 6 as valid cached WAV too -> must STILL be recognized as cached after breaker opens!
    key6 = compute_tts_cache_key(
        "Line 6",
        voice="en-US-AndrewMultilingualNeural",
        rate="+0%",
        volume="+0%",
        pitch="+0Hz",
        sample_rate=24000,
        channels=1,
    )
    cached_seg6 = out_dir / f"seg_0006_{key6}.wav"
    cached_seg6.write_bytes(b"RIFFvalidcached6")

    # Pattern with circuit_breaker_threshold=2:
    # Permanent failures neither increment nor reset transient_failure_streak;
    # only generated or valid cached segments reset transient_failure_streak to 0.
    # seg 0: succeeds -> streak=0
    # seg 1: transient fail -> streak=1
    # seg 2: permanent fail (400) -> does NOT increment or reset streak (stays 1)
    # seg 3: cached -> resets streak=0!
    # seg 4: transient fail -> streak=1
    # seg 5: transient fail -> streak=2 -> BREAKER OPENS!
    # seg 6: cached -> recognized without network call!
    # seg 7: uncached -> marked failed with circuit breaker reason, ZERO synth calls!
    synth_texts: list[str] = []
    progress_events: list[TTSProgress] = []

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def scripted_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        synth_texts.append(text)
        if text == "Line 0":
            out_mp3.write_bytes(b"mp3-ok")
            return
        if text == "Line 2":
            raise _make_client_response_error(400, "permanent bad text")
        raise TimeoutError(f"Transient network failure on {text}")

    with pytest.raises(TTSSynthesisError, match="circuit breaker opened") as exc_info:
        synthesize_segments(
            segments,
            transcript_stem="breaker",
            cache_paths=paths,
            max_retries=1,
            retry_base_delay=0.0,
            circuit_breaker_threshold=2,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=scripted_synth,
            sleep_fn=lambda _: None,
            progress_callback=progress_events.append,
        )

    res = exc_info.value.result
    assert res is not None
    # Zero network synthesis calls for Line 3, Line 6 (cached), or Line 7 (after breaker opened).
    assert "Line 3" not in synth_texts
    assert "Line 6" not in synth_texts
    assert "Line 7" not in synth_texts

    # Generated seg 0 and cached seg 3 & 6 remain intact on disk.
    assert res.segments[0].status == "generated"
    assert res.segments[0].audio_path and res.segments[0].audio_path.exists()
    assert res.segments[3].status == "cached"
    assert cached_seg3.exists()
    assert res.segments[6].status == "cached"
    assert cached_seg6.exists()

    # Seg 7 was unattempted after breaker opened and recorded as failed with circuit-breaker reason.
    assert res.segments[7].status == "failed"
    assert "circuit breaker opened" in (res.segments[7].error or "").lower()

    # Partial manifest was saved atomically and matches result counts.
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["summary"]["generated"] == 1
    assert manifest["summary"]["cached"] == 2
    assert manifest["summary"]["failed"] == 5  # segs 1, 2, 4, 5, 7

    # All 8 progress events emitted in order.
    assert [e.completed_count for e in progress_events] == list(range(1, 9))
    assert [e.status for e in progress_events] == [
        "generated",
        "failed",
        "failed",
        "cached",
        "failed",
        "failed",
        "cached",
        "failed",
    ]


def test_voice_verification_failure_saves_accurate_partial_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    segments = [
        TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Cached line."),
        TranscriptSegment(index=1, start=2.0, end=4.0, original_text="B", english_text="Needs voice."),
    ]
    key0 = compute_tts_cache_key(
        "Cached line.",
        voice="en-US-AndrewMultilingualNeural",
        rate="+0%",
        volume="+0%",
        pitch="+0Hz",
        sample_rate=24000,
        channels=1,
    )
    out_dir = paths.audio / "tts" / "voice_fail"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"seg_0000_{key0}.wav").write_bytes(b"RIFFvalid")

    async def offline_lister():
        raise TimeoutError("Voice list unreachable")

    with pytest.raises(TTSSynthesisError, match="Failed to verify Edge TTS voice") as exc_info:
        synthesize_segments(
            segments,
            transcript_stem="voice_fail",
            cache_paths=paths,
            max_retries=1,
            retry_base_delay=0.0,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=offline_lister,
            sleep_fn=lambda _: None,
        )

    res = exc_info.value.result
    assert res is not None
    assert res.cached_count == 1
    assert res.failed_count == 1
    assert res.manifest_path.exists()
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["segments"][0]["status"] == "cached"
    assert manifest["segments"][1]["status"] == "failed"


def test_atomic_manifest_preserves_prior_file_and_enforces_protected_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    from dubflow.pipeline.tts_models import TTSResult, TTSSegmentResult, save_tts_manifest, tts_manifest_protected_dirs
    from dubflow.utils.storage import AtomicWriteError, StorageSafetyError

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    manifest_path = paths.audio / "tts" / "demo" / "demo.tts.json"
    protected = tts_manifest_protected_dirs(paths)

    def _make_result(path: Path, text: str) -> TTSResult:
        return TTSResult(
            transcript_path=None,
            output_dir=path.parent,
            manifest_path=path,
            voice="en-US-AndrewMultilingualNeural",
            rate="+0%",
            volume="+0%",
            pitch="+0Hz",
            sample_rate=24000,
            channels=1,
            codec="pcm_s16le",
            segments=[
                TTSSegmentResult(
                    segment_index=0,
                    source_text=text,
                    voice="en-US-AndrewMultilingualNeural",
                    audio_path=path.parent / "seg_0000_x.wav",
                    duration_seconds=1.0,
                    original_start=0.0,
                    original_end=1.0,
                    status="generated",
                )
            ],
            processing_seconds=0.1,
        )

    # 1) Legitimate manifest write inside Audio/tts/demo succeeds with tts_manifest_protected_dirs.
    save_tts_manifest(_make_result(manifest_path, "Version 1"), protected_dirs=protected)
    original_bytes = manifest_path.read_bytes()

    # 2) Simulated atomic write failure preserves prior manifest and leaves no .tmp files.
    def fail_replace(src: str, dst: str) -> None:
        raise OSError("Simulated write error")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(AtomicWriteError):
        save_tts_manifest(_make_result(manifest_path, "Version 2"), protected_dirs=protected)

    assert manifest_path.read_bytes() == original_bytes
    assert [p for p in manifest_path.parent.iterdir() if p.suffix == ".tmp"] == []

    # 3) Writing manifest into unrelated protected directories is rejected.
    monkeypatch.undo()
    for forbidden_dir in (paths.downloads, paths.output, paths.transcripts, paths.models, paths.chunks, paths.audio / "synced"):
        with pytest.raises(StorageSafetyError):
            save_tts_manifest(_make_result(forbidden_dir / "bad.tts.json", "Bad"), protected_dirs=protected)


def test_disk_preflight_checks_free_space_and_excludes_valid_cached_wavs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubflow.utils import storage
    from dubflow.utils.storage import InsufficientDiskSpaceError

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    segments = [
        TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Already cached segment."),
        TranscriptSegment(index=1, start=2.0, end=12.0, original_text="B", english_text="Uncached ten second segment."),
    ]
    key0 = compute_tts_cache_key(
        "Already cached segment.",
        voice="en-US-AndrewMultilingualNeural",
        rate="+0%",
        volume="+0%",
        pitch="+0Hz",
        sample_rate=24000,
        channels=1,
    )
    out_dir = paths.audio / "tts" / "disk_preflight"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"seg_0000_{key0}.wav").write_bytes(b"RIFFvalid0")

    # Estimate excluding seg 0 must equal estimate for seg 1 alone.
    est_partial = tts.estimate_tts_required_bytes(segments, sample_rate=24000, channels=1, cached_indices={0})
    est_all = tts.estimate_tts_required_bytes(segments, sample_rate=24000, channels=1, cached_indices=set())
    assert est_partial < est_all

    # 1) Insufficient disk space raises BEFORE any voice check or synthesis call, preserving files.
    voice_called = False
    synth_called = False

    async def tracked_lister():
        nonlocal voice_called
        voice_called = True
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def tracked_synth(*args: object) -> None:
        nonlocal synth_called
        synth_called = True

    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: est_partial)  # below required + 15% margin
    with pytest.raises(InsufficientDiskSpaceError):
        synthesize_segments(
            segments,
            transcript_stem="disk_preflight",
            cache_paths=paths,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=tracked_lister,
            synthesizer=tracked_synth,
        )
    assert voice_called is False
    assert synth_called is False
    assert (out_dir / f"seg_0000_{key0}.wav").exists()

    # 2) Space sufficient for uncached seg 1 + margin (even if below est_all + margin) SUCCEEDS because seg 0 is cached!
    required_partial_only = int(round(est_partial * 1.15)) + 1024
    assert required_partial_only < int(round(est_all * 1.15))
    monkeypatch.setattr(storage, "get_drive_free_bytes", lambda _p: required_partial_only)

    async def ok_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        out_mp3.write_bytes(b"mp3-ok")

    res = synthesize_segments(
        segments,
        transcript_stem="disk_preflight",
        cache_paths=paths,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=tracked_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert res.cached_count == 1
    assert res.generated_count == 1


def test_zero_duration_wav_rejected_and_same_dir_replacement_cleans_temps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    from dubflow.pipeline.tts import validate_normalized_wav

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()

    # 1) validate_normalized_wav rejects duration <= 0.
    zero_wav = paths.audio / "zero.wav"
    zero_wav.write_bytes(b"RIFFzero")
    monkeypatch.setattr(
        tts,
        "probe_media",
        lambda path, ffprobe_bin=None: {
            "streams": [
                {
                    "codec_type": "audio",
                    "codec_name": "pcm_s16le",
                    "sample_rate": "24000",
                    "channels": 1,
                    "duration": "0.0",
                }
            ],
            "format": {"duration": "0.0"},
        },
    )
    with pytest.raises(MediaProbeError, match="non-positive or missing duration|must be > 0"):
        validate_normalized_wav(zero_wav, expected_sample_rate=24000, expected_channels=1, ffprobe_bin="ffprobe")

    # 2) Same-directory atomic temp .part.wav replacement preserves prior valid WAV on failure and cleans up temps.
    seg = TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Atomic replace.")
    key = compute_tts_cache_key(
        "Atomic replace.",
        voice="en-US-AndrewMultilingualNeural",
        rate="+0%",
        volume="+0%",
        pitch="+0Hz",
        sample_rate=24000,
        channels=1,
    )
    out_dir = paths.audio / "tts" / "atomic_wav"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_wav = out_dir / f"seg_0000_{key}.wav"
    final_wav.write_bytes(b"RIFFprior_valid")

    _mock_ffmpeg_and_ffprobe(monkeypatch)
    seen_ffmpeg_out: list[Path] = []
    real_run = subprocess.run

    def capture_ffmpeg(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen_ffmpeg_out.append(Path(cmd[-1]))
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", capture_ffmpeg)

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def ok_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        out_mp3.write_bytes(b"mp3")

    # Simulate validation failing on temp_wav before os.replace -> existing final_wav stays untouched when force=True!
    def fail_on_temp_only(path: Path, ffprobe_bin: str | None = None) -> dict[str, object]:
        if ".part.wav" in path.name:
            return {
                "streams": [{"codec_type": "audio", "codec_name": "pcm_s16le", "sample_rate": "24000", "channels": 1, "duration": "0.0"}],
                "format": {"duration": "0.0"},
            }
        return {
            "streams": [{"codec_type": "audio", "codec_name": "pcm_s16le", "sample_rate": "24000", "channels": 1, "duration": "1.5"}],
            "format": {"duration": "1.5"},
        }

    # Check temp_wav is created inside final_wav.parent and replaced atomically on success.
    replace_calls: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def spy_replace(src: str, dst: str) -> None:
        replace_calls.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    res_ok = synthesize_segments(
        [seg],
        transcript_stem="atomic_wav",
        cache_paths=paths,
        force=True,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert res_ok.generated_count == 1
    assert seen_ffmpeg_out[0].parent == out_dir
    assert ".part.wav" in seen_ffmpeg_out[0].name
    assert (seen_ffmpeg_out[0], final_wav) in replace_calls
    assert list(paths.temp.iterdir()) == []
    assert [p for p in out_dir.iterdir() if ".part." in p.name] == []

    # Now fail temp validation -> existing temp files cleaned safely without leaving orphans.
    monkeypatch.setattr(tts, "probe_media", fail_on_temp_only)
    with pytest.raises(TTSSynthesisError):
        synthesize_segments(
            [seg],
            transcript_stem="atomic_wav",
            cache_paths=paths,
            force=True,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=ok_synth,
            sleep_fn=lambda _: None,
        )
    assert list(paths.temp.iterdir()) == []
    assert [p for p in out_dir.iterdir() if ".part." in p.name] == []


def test_circuit_breaker_streak_persists_across_intervening_permanent_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    segments = [
        TranscriptSegment(index=i, start=float(i * 2), end=float((i + 1) * 2), original_text=f"O{i}", english_text=f"Seg {i}")
        for i in range(4)
    ]
    synth_texts: list[str] = []

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def scripted_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        synth_texts.append(text)
        if text == "Seg 1":
            raise _make_client_response_error(400, "permanent bad text")
        raise TimeoutError(f"Transient failure on {text}")

    # Seg 0: transient (streak=1) -> Seg 1: permanent (streak stays 1) -> Seg 2: transient (streak=2 -> opens) -> Seg 3 skipped.
    with pytest.raises(TTSSynthesisError, match="2 transient synthesis failure\\(s\\)") as exc_info:
        synthesize_segments(
            segments,
            transcript_stem="breaker_perm_between",
            cache_paths=paths,
            max_retries=0,
            retry_base_delay=0.0,
            circuit_breaker_threshold=2,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=scripted_synth,
            sleep_fn=lambda _: None,
        )

    assert synth_texts == ["Seg 0", "Seg 1", "Seg 2"]
    assert exc_info.value.result is not None
    assert "circuit breaker opened" in (exc_info.value.result.segments[3].error or "").lower()


def test_existing_valid_wav_preserved_across_force_failures_and_replaced_on_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()

    seg = TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Keep valid WAV safe.")
    key = compute_tts_cache_key(
        "Keep valid WAV safe.",
        voice="en-US-AndrewMultilingualNeural",
        rate="+0%",
        volume="+0%",
        pitch="+0Hz",
        sample_rate=24000,
        channels=1,
    )
    out_dir = paths.audio / "tts" / "preserve_wav"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_wav = out_dir / f"seg_0000_{key}.wav"
    original_bytes = b"RIFF_ORIGINAL_VALID_WAV_BYTES_V1"
    final_wav.write_bytes(original_bytes)

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    # 1) Edge TTS synthesis failure with force=True leaves existing final_wav byte-for-byte unchanged.
    async def failing_synth(*args: object) -> None:
        raise TimeoutError("Simulated Edge TTS timeout")

    with pytest.raises(TTSSynthesisError) as exc1:
        synthesize_segments(
            [seg],
            transcript_stem="preserve_wav",
            cache_paths=paths,
            force=True,
            max_retries=1,
            retry_base_delay=0.0,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=failing_synth,
            sleep_fn=lambda _: None,
        )
    assert exc1.value.result is not None
    assert exc1.value.result.failed_count == 1
    assert final_wav.exists()
    assert final_wav.read_bytes() == original_bytes
    assert list(paths.temp.iterdir()) == []
    assert [p for p in out_dir.iterdir() if ".part." in p.name] == []

    # 2) FFmpeg normalization failure with force=True leaves existing final_wav unchanged and cleans temps.
    async def ok_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        out_mp3.write_bytes(b"mp3-bytes")

    def failing_ffmpeg(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        Path(cmd[-1]).write_bytes(b"partial-bad-wav")
        return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="ffmpeg conversion error")

    monkeypatch.setattr(subprocess, "run", failing_ffmpeg)
    with pytest.raises(TTSSynthesisError):
        synthesize_segments(
            [seg],
            transcript_stem="preserve_wav",
            cache_paths=paths,
            force=True,
            max_retries=0,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=ok_synth,
            sleep_fn=lambda _: None,
        )
    assert final_wav.exists()
    assert final_wav.read_bytes() == original_bytes
    assert list(paths.temp.iterdir()) == []
    assert [p for p in out_dir.iterdir() if ".part." in p.name] == []

    # 3) Temporary WAV validation failure with force=True leaves existing final_wav unchanged and cleans temps.
    def succeeding_ffmpeg(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        Path(cmd[-1]).write_bytes(b"RIFF_NEW_VALID_WAV_BYTES_V2")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", succeeding_ffmpeg)
    monkeypatch.setattr(
        tts,
        "probe_media",
        lambda path, ffprobe_bin=None: {
            "streams": [
                {
                    "codec_type": "audio",
                    "codec_name": "pcm_s16le",
                    "sample_rate": "24000",
                    "channels": 1,
                    "duration": "0.0" if ".part.wav" in path.name else "1.6",
                }
            ],
            "format": {"duration": "0.0" if ".part.wav" in path.name else "1.6"},
        },
    )
    with pytest.raises(TTSSynthesisError):
        synthesize_segments(
            [seg],
            transcript_stem="preserve_wav",
            cache_paths=paths,
            force=True,
            max_retries=0,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=ok_synth,
            sleep_fn=lambda _: None,
        )
    assert final_wav.exists()
    assert final_wav.read_bytes() == original_bytes
    assert list(paths.temp.iterdir()) == []
    assert [p for p in out_dir.iterdir() if ".part." in p.name] == []

    # 4) Successful force=True synthesis atomically replaces final_wav and cleans temps.
    _mock_ffmpeg_and_ffprobe(monkeypatch)
    monkeypatch.setattr(subprocess, "run", succeeding_ffmpeg)
    replace_calls: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def spy_replace(src: str, dst: str) -> None:
        replace_calls.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    res_ok = synthesize_segments(
        [seg],
        transcript_stem="preserve_wav",
        cache_paths=paths,
        force=True,
        max_retries=0,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert res_ok.generated_count == 1
    assert final_wav.read_bytes() == b"RIFF_NEW_VALID_WAV_BYTES_V2"
    assert len(replace_calls) == 2  # temp_wav -> final_wav plus manifest .tmp -> .tts.json
    assert replace_calls[0][1] == final_wav
    assert list(paths.temp.iterdir()) == []
    assert [p for p in out_dir.iterdir() if ".part." in p.name] == []


# ---------------------------------------------------------------------------
# Stage 7.3.2: Segment-level ChunkCheckpoint persistence and safe resume
# ---------------------------------------------------------------------------


def test_checkpoint_reuses_completed_segment_after_interruption_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubflow.pipeline.tts import TTSProgress, synthesize_from_transcript_json

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    transcript_json = paths.transcripts / "demo.transcript.json"
    transcript_json.write_text(
        json.dumps(
            {
                "transcription": {
                    "segments": [
                        {"index": 0, "start": 0.0, "end": 2.0, "original_text": "Uno", "english_text": "Segment zero."},
                        {"index": 1, "start": 2.0, "end": 4.0, "original_text": "Dos", "english_text": "Segment one."},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    ckpt_dir = paths.chunks / "job_tts_resume"

    fail_seg1 = True
    synth_calls: list[str] = []

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def scripted_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        synth_calls.append(text)
        if text == "Segment one." and fail_seg1:
            raise TimeoutError("Simulated interruption on segment 1")
        out_mp3.write_bytes(b"mp3-ok")

    progress_events: list[TTSProgress] = []
    # Run 1: segment 0 completes and checkpoints; segment 1 fails and is NOT marked completed.
    with pytest.raises(TTSSynthesisError) as exc_info:
        synthesize_segments(
            [
                TranscriptSegment(index=0, start=0.0, end=2.0, original_text="Uno", english_text="Segment zero."),
                TranscriptSegment(index=1, start=2.0, end=4.0, original_text="Dos", english_text="Segment one."),
            ],
            transcript_stem="demo",
            transcript_path=transcript_json,
            cache_paths=paths,
            max_retries=0,
            retry_base_delay=0.0,
            chunk_checkpoint_dir=ckpt_dir,
            job_id="job_tts_resume",
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=scripted_synth,
            sleep_fn=lambda _: None,
            progress_callback=progress_events.append,
        )

    assert exc_info.value.result is not None
    assert exc_info.value.result.generated_count == 1
    assert exc_info.value.result.failed_count == 1
    assert [(e.segment_index, e.status, e.completed_count, e.total_segments) for e in progress_events] == [
        (0, "generated", 1, 2),
        (1, "failed", 2, 2),
    ]

    cp0 = json.loads((ckpt_dir / "tts_seg_0000.json").read_text(encoding="utf-8"))
    cp1 = json.loads((ckpt_dir / "tts_seg_0001.json").read_text(encoding="utf-8"))
    assert cp0["status"] == "completed"
    assert cp0["stage"] == "tts"
    assert cp0["segments"][0]["text_sha256"]
    assert cp0["segments"][0]["file_size_bytes"] > 0
    assert cp1["status"] == "failed"

    # Run 2: resume reuses completed segment 0 (0 synth calls for seg 0) and completes segment 1.
    fail_seg1 = False
    synth_calls.clear()
    resumed = synthesize_segments(
        [
            TranscriptSegment(index=0, start=0.0, end=2.0, original_text="Uno", english_text="Segment zero."),
            TranscriptSegment(index=1, start=2.0, end=4.0, original_text="Dos", english_text="Segment one."),
        ],
        transcript_stem="demo",
        transcript_path=transcript_json,
        cache_paths=paths,
        max_retries=0,
        retry_base_delay=0.0,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_tts_resume",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=scripted_synth,
        sleep_fn=lambda _: None,
    )
    assert synth_calls == ["Segment one."]
    assert resumed.cached_count == 1
    assert resumed.generated_count == 1
    assert json.loads((ckpt_dir / "tts_seg_0001.json").read_text(encoding="utf-8"))["status"] == "completed"

    # Run 3: synthesize_from_transcript_json forwarder reuses both without network calls.
    synth_calls.clear()
    monkeypatch.setattr(tts, "resolve_binary", lambda name, *a, **k: name)
    res_json = synthesize_from_transcript_json(
        transcript_json,
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_tts_resume",
    )
    assert res_json.cached_count == 2
    assert res_json.generated_count == 0


def test_checkpoint_invalidation_on_text_hash_config_fingerprint_and_source_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubflow.pipeline.checkpoint import build_source_identity

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    transcript_json = paths.transcripts / "inval.transcript.json"
    transcript_json.write_text('{"version": 1}', encoding="utf-8")
    ckpt_dir = paths.chunks / "job_tts_inval"
    seg = TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Exact source text.")
    synth_calls: list[str] = []

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def ok_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        synth_calls.append(text)
        out_mp3.write_bytes(b"mp3-ok")

    src1 = build_source_identity(str(transcript_json), source_type="transcript_json", file_path=transcript_json, include_sha256=True)
    res1 = synthesize_segments(
        [seg],
        transcript_stem="inval",
        transcript_path=transcript_json,
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_tts_inval",
        source_identity=src1,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert res1.generated_count == 1
    assert len(synth_calls) == 1

    # 1) Changed source text hash in checkpoint forces regeneration even if WAV is on disk.
    cp_path = ckpt_dir / "tts_seg_0000.json"
    cp_data = json.loads(cp_path.read_text(encoding="utf-8"))
    cp_data["segments"][0]["text_sha256"] = "0" * 64
    cp_path.write_text(json.dumps(cp_data), encoding="utf-8")

    synth_calls.clear()
    res_text_hash = synthesize_segments(
        [seg],
        transcript_stem="inval",
        transcript_path=transcript_json,
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_tts_inval",
        source_identity=src1,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert res_text_hash.generated_count == 1
    assert len(synth_calls) == 1

    # 2) Changed TTS configuration fingerprint prevents reuse even though cached WAV still exists.
    synth_calls.clear()
    res_fp = synthesize_segments(
        [seg],
        transcript_stem="inval",
        transcript_path=transcript_json,
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_tts_inval",
        source_identity=src1,
        config_fingerprint="custom-changed-fingerprint",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert res_fp.generated_count == 1
    assert len(synth_calls) == 1

    # 3) Changed transcript/source identity prevents reuse even for identical text & WAV filename!
    transcript_json.write_text('{"version": 2, "edited_metadata": true}', encoding="utf-8")
    src2 = build_source_identity(str(transcript_json), source_type="transcript_json", file_path=transcript_json, include_sha256=True)
    assert src2.sha256 != src1.sha256

    synth_calls.clear()
    res_src = synthesize_segments(
        [seg],
        transcript_stem="inval",
        transcript_path=transcript_json,
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_tts_inval",
        source_identity=src2,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert res_src.generated_count == 1
    assert len(synth_calls) == 1


def test_checkpoint_never_trusts_stale_or_corrupt_or_mismatched_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    ckpt_dir = paths.chunks / "job_tts_wav_checks"
    seg = TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Validate WAV strictly.")

    calls = 0

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def ok_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        nonlocal calls
        calls += 1
        out_mp3.write_bytes(b"mp3-ok")

    res0 = synthesize_segments(
        [seg],
        transcript_stem="wav_checks",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_tts_wav_checks",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    wav_path = res0.segments[0].audio_path
    assert wav_path is not None and wav_path.exists()

    # 1) Missing WAV causes regeneration even when checkpoint says completed.
    wav_path.unlink()
    calls = 0
    res_missing = synthesize_segments(
        [seg],
        transcript_stem="wav_checks",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_tts_wav_checks",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert calls == 1
    assert res_missing.generated_count == 1

    # 2) Corrupted WAV causes regeneration.
    wav_path.write_bytes(b"corrupted-not-a-wav")

    def probe_corrupt_then_ok(path: Path, ffprobe_bin: str | None = None) -> dict[str, object]:
        if path.read_bytes() == b"corrupted-not-a-wav":
            raise MediaProbeError("Corrupt WAV header")
        return {
            "streams": [{"codec_type": "audio", "codec_name": "pcm_s16le", "sample_rate": "24000", "channels": 1, "duration": "1.5"}],
            "format": {"duration": "1.5"},
        }

    monkeypatch.setattr(tts, "probe_media", probe_corrupt_then_ok)
    calls = 0
    res_corrupt = synthesize_segments(
        [seg],
        transcript_stem="wav_checks",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_tts_wav_checks",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert calls == 1
    assert res_corrupt.generated_count == 1

    # 3) Incorrect actual WAV metadata (wrong sample_rate / channels) causes regeneration.
    wrong_meta_seen = False

    def probe_wrong_meta_on_final(path: Path, ffprobe_bin: str | None = None) -> dict[str, object]:
        nonlocal wrong_meta_seen
        if ".part.wav" not in path.name and not wrong_meta_seen:
            wrong_meta_seen = True
            return {
                "streams": [{"codec_type": "audio", "codec_name": "pcm_s16le", "sample_rate": "44100", "channels": 2, "duration": "1.5"}],
                "format": {"duration": "1.5"},
            }
        return {
            "streams": [{"codec_type": "audio", "codec_name": "pcm_s16le", "sample_rate": "24000", "channels": 1, "duration": "1.5"}],
            "format": {"duration": "1.5"},
        }

    monkeypatch.setattr(tts, "probe_media", probe_wrong_meta_on_final)
    calls = 0
    res_bad_meta = synthesize_segments(
        [seg],
        transcript_stem="wav_checks",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_tts_wav_checks",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert wrong_meta_seen is True
    assert calls == 1
    assert res_bad_meta.generated_count == 1


def test_legacy_cache_backfills_checkpoint_and_checkpoint_write_failure_preserves_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubflow.utils.storage import AtomicWriteError

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    seg = TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Legacy and write failure.")
    synth_calls = 0

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def ok_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        nonlocal synth_calls
        synth_calls += 1
        out_mp3.write_bytes(b"mp3-ok")

    # 1) Create a legacy cached WAV with chunk_checkpoint_dir=None (no checkpoint file).
    res_legacy = synthesize_segments(
        [seg],
        transcript_stem="legacy_backfill",
        cache_paths=paths,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    wav_path = res_legacy.segments[0].audio_path
    assert wav_path is not None and wav_path.exists()
    assert list(paths.chunks.iterdir()) == []

    # 2) Enable checkpointing: valid legacy cache is reused (0 synth calls) and backfills checkpoint!
    ckpt_dir = paths.chunks / "job_legacy_backfill"
    synth_calls = 0
    res_backfill = synthesize_segments(
        [seg],
        transcript_stem="legacy_backfill",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_legacy_backfill",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert synth_calls == 0
    assert res_backfill.cached_count == 1
    cp_path = ckpt_dir / "tts_seg_0000.json"
    assert cp_path.exists()
    assert json.loads(cp_path.read_text(encoding="utf-8"))["status"] == "completed"

    # 3) Checkpoint persistence failure after valid WAV generation:
    # must NOT delete valid WAV, must NOT create completed checkpoint, must report failure,
    # and next run must recover WAV safely via cache + backfill with 0 network calls!
    cp_path.unlink()
    wav_path.unlink()
    ckpt_dir2 = paths.chunks / "job_ckpt_write_fail"
    real_atomic_write = tts.atomic_write_json

    def fail_tts_checkpoint_write(target_path: Path, payload: object, **kwargs: object) -> Path:
        if "tts_seg_" in target_path.name:
            raise AtomicWriteError("Simulated checkpoint disk failure")
        return real_atomic_write(target_path, payload, **kwargs)

    monkeypatch.setattr(tts, "atomic_write_json", fail_tts_checkpoint_write)
    synth_calls = 0
    with pytest.raises(TTSSynthesisError) as exc_fail:
        synthesize_segments(
            [seg],
            transcript_stem="legacy_backfill",
            cache_paths=paths,
            chunk_checkpoint_dir=ckpt_dir2,
            job_id="job_ckpt_write_fail",
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=ok_synth,
            sleep_fn=lambda _: None,
        )

    assert synth_calls == 1
    assert wav_path.exists()  # Valid generated WAV was preserved on disk!
    assert not (ckpt_dir2 / "tts_seg_0000.json").exists()
    assert exc_fail.value.result is not None
    assert exc_fail.value.result.failed_count == 1
    assert "checkpoint persistence failed" in (exc_fail.value.result.segments[0].error or "").lower()

    # Recovery run: atomic_write_json restored -> recovers valid WAV from cache (0 synth calls) & checkpoints!
    monkeypatch.setattr(tts, "atomic_write_json", real_atomic_write)
    synth_calls = 0
    res_recover = synthesize_segments(
        [seg],
        transcript_stem="legacy_backfill",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir2,
        job_id="job_ckpt_write_fail",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert synth_calls == 0
    assert res_recover.cached_count == 1
    assert json.loads((ckpt_dir2 / "tts_seg_0000.json").read_text(encoding="utf-8"))["status"] == "completed"


def test_checkpointed_force_true_preserves_wav_on_failure_and_replaces_on_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    ckpt_dir = paths.chunks / "job_force_ckpt"
    seg = TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Force with checkpoint.")

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def synth_v1(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        out_mp3.write_bytes(b"mp3-v1")

    res1 = synthesize_segments(
        [seg],
        transcript_stem="force_ckpt",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_force_ckpt",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=synth_v1,
        sleep_fn=lambda _: None,
    )
    final_wav = res1.segments[0].audio_path
    assert final_wav is not None
    final_wav.write_bytes(b"RIFF_SAVED_V1")

    # force=True fails synthesis -> preserves RIFF_SAVED_V1 byte-for-byte, checkpoint is marked failed.
    async def synth_fail(*args: object) -> None:
        raise TimeoutError("Force attempt failed")

    with pytest.raises(TTSSynthesisError):
        synthesize_segments(
            [seg],
            transcript_stem="force_ckpt",
            cache_paths=paths,
            force=True,
            max_retries=0,
            chunk_checkpoint_dir=ckpt_dir,
            job_id="job_force_ckpt",
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=synth_fail,
            sleep_fn=lambda _: None,
        )
    assert final_wav.read_bytes() == b"RIFF_SAVED_V1"
    assert json.loads((ckpt_dir / "tts_seg_0000.json").read_text(encoding="utf-8"))["status"] == "failed"

    # Subsequent force=True succeeds -> atomically replaces WAV and updates checkpoint to completed.
    res2 = synthesize_segments(
        [seg],
        transcript_stem="force_ckpt",
        cache_paths=paths,
        force=True,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_force_ckpt",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=synth_v1,
        sleep_fn=lambda _: None,
    )
    assert res2.generated_count == 1
    assert final_wav.read_bytes() == b"RIFFfakewav"
    assert json.loads((ckpt_dir / "tts_seg_0000.json").read_text(encoding="utf-8"))["status"] == "completed"


def test_force_same_size_replacement_with_checkpoint_write_failure_prevents_stale_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()

    ckpt_dir = paths.chunks / "job_same_size_force"
    seg = TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Same size force test.")

    wav_v1 = b"RIFF_WAV_DATA_V1"  # 16 bytes
    wav_v2 = b"RIFF_WAV_DATA_V2"  # exact same 16 bytes, different content/hash
    wav_v3 = b"RIFF_WAV_DATA_V3"  # exact same 16 bytes
    assert len(wav_v1) == len(wav_v2) == len(wav_v3)

    current_payload = {"wav": wav_v1}
    synth_calls = 0

    def scripted_ffmpeg(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        Path(cmd[-1]).write_bytes(current_payload["wav"])
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", scripted_ffmpeg)
    monkeypatch.setattr(
        tts,
        "probe_media",
        lambda path, ffprobe_bin=None: {
            "streams": [
                {
                    "codec_type": "audio",
                    "codec_name": "pcm_s16le",
                    "sample_rate": "24000",
                    "channels": 1,
                    "duration": "1.5",
                }
            ],
            "format": {"duration": "1.5"},
        },
    )

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def scripted_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        nonlocal synth_calls
        synth_calls += 1
        out_mp3.write_bytes(b"mp3-ok")

    # Run 1: generates V1 and writes completed checkpoint recording V1's size + wav_sha256.
    res1 = synthesize_segments(
        [seg],
        transcript_stem="same_size",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_same_size_force",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=scripted_synth,
        sleep_fn=lambda _: None,
    )
    final_wav = res1.segments[0].audio_path
    assert final_wav is not None and final_wav.read_bytes() == wav_v1
    cp_path = ckpt_dir / "tts_seg_0000.json"
    cp1_bytes = cp_path.read_bytes()
    cp1_data = json.loads(cp1_bytes.decode("utf-8"))
    assert len(cp1_data["segments"][0]["wav_sha256"]) == 64

    # Run 2: force=True installs V2 (same byte length as V1) via os.replace, then checkpoint save fails.
    current_payload["wav"] = wav_v2
    real_atomic_write = tts.atomic_write_json

    def fail_seg_checkpoint(target_path: Path, payload: object, **kwargs: object) -> Path:
        if "tts_seg_" in target_path.name:
            raise OSError("Simulated checkpoint persistence failure")
        return real_atomic_write(target_path, payload, **kwargs)

    monkeypatch.setattr(tts, "atomic_write_json", fail_seg_checkpoint)
    synth_calls = 0
    with pytest.raises(TTSSynthesisError) as exc2:
        synthesize_segments(
            [seg],
            transcript_stem="same_size",
            cache_paths=paths,
            force=True,
            chunk_checkpoint_dir=ckpt_dir,
            job_id="job_same_size_force",
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=scripted_synth,
            sleep_fn=lambda _: None,
        )
    assert exc2.value.result is not None
    assert "checkpoint persistence failed" in (exc2.value.result.segments[0].error or "").lower()
    assert synth_calls == 1
    assert final_wav.read_bytes() == wav_v2  # New WAV is on disk.
    assert cp_path.read_bytes() == cp1_bytes  # Stale Run 1 checkpoint remains with V1's wav_sha256 & same size.

    # Run 3: force=False resume MUST NOT reuse V2 against stale V1 checkpoint despite equal file sizes.
    monkeypatch.setattr(tts, "atomic_write_json", real_atomic_write)
    current_payload["wav"] = wav_v3
    synth_calls = 0
    res3 = synthesize_segments(
        [seg],
        transcript_stem="same_size",
        cache_paths=paths,
        force=False,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_same_size_force",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=scripted_synth,
        sleep_fn=lambda _: None,
    )
    assert synth_calls == 1
    assert res3.generated_count == 1
    assert final_wav.read_bytes() == wav_v3
    assert list(paths.temp.iterdir()) == []
    assert [p for p in final_wav.parent.iterdir() if ".part." in p.name] == []

    # Run 4: subsequent force=False resume reuses V3 cleanly (0 Edge TTS calls).
    synth_calls = 0
    res4 = synthesize_segments(
        [seg],
        transcript_stem="same_size",
        cache_paths=paths,
        force=False,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_same_size_force",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=scripted_synth,
        sleep_fn=lambda _: None,
    )
    assert synth_calls == 0
    assert res4.cached_count == 1


def test_corrupt_or_invalid_checkpoint_prevents_legacy_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    ckpt_dir = paths.chunks / "job_corrupt_schema"
    seg = TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Reject bad checkpoints.")
    calls = 0

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def ok_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        nonlocal calls
        calls += 1
        out_mp3.write_bytes(b"mp3-ok")

    res0 = synthesize_segments(
        [seg],
        transcript_stem="bad_cp",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_corrupt_schema",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    cp_path = ckpt_dir / "tts_seg_0000.json"
    wav_path = res0.segments[0].audio_path
    assert wav_path is not None and wav_path.exists()
    valid_cp = json.loads(cp_path.read_text(encoding="utf-8"))

    # 1) Corrupted JSON while valid WAV exists -> must NOT fall back to legacy reuse.
    cp_path.write_text("{corrupt-json", encoding="utf-8")
    calls = 0
    res_corrupt = synthesize_segments(
        [seg],
        transcript_stem="bad_cp",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_corrupt_schema",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert calls == 1
    assert res_corrupt.generated_count == 1

    # 2) Invalid schema_version, wrong stage, and wrong job_id each reject reuse (no legacy fallback).
    for mutation in (
        {"schema_version": 999},
        {"stage": "transcribe"},
        {"job_id": "different_job_id"},
    ):
        bad_cp = dict(valid_cp)
        bad_cp.update(mutation)
        cp_path.write_text(json.dumps(bad_cp), encoding="utf-8")
        calls = 0
        res_bad = synthesize_segments(
            [seg],
            transcript_stem="bad_cp",
            cache_paths=paths,
            chunk_checkpoint_dir=ckpt_dir,
            job_id="job_corrupt_schema",
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=ok_synth,
            sleep_fn=lambda _: None,
        )
        assert calls == 1
        assert res_bad.generated_count == 1


def test_tampered_checkpoint_audio_path_and_file_size_mismatch_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    ckpt_dir = paths.chunks / "job_tampered_paths"
    segments = [
        TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Seg zero."),
        TranscriptSegment(index=1, start=2.0, end=4.0, original_text="B", english_text="Seg one."),
    ]
    synth_texts: list[str] = []

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def ok_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        synth_texts.append(text)
        out_mp3.write_bytes(b"mp3-ok")

    res0 = synthesize_segments(
        segments,
        transcript_stem="tamper_paths",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_tampered_paths",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    wav0 = res0.segments[0].audio_path
    wav1 = res0.segments[1].audio_path
    assert wav0 is not None and wav1 is not None
    cp0_path = ckpt_dir / "tts_seg_0000.json"
    baseline_cp0 = json.loads(cp0_path.read_text(encoding="utf-8"))

    # 1) Tampered audio_path pointing to another segment's WAV -> seg 0 regenerates (seg 1 cached).
    tampered_other = json.loads(json.dumps(baseline_cp0))
    tampered_other["segments"][0]["audio_path"] = str(wav1)
    cp0_path.write_text(json.dumps(tampered_other), encoding="utf-8")
    synth_texts.clear()
    res_other = synthesize_segments(
        segments,
        transcript_stem="tamper_paths",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_tampered_paths",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert synth_texts == ["Seg zero."]
    assert res_other.generated_count == 1
    assert res_other.cached_count == 1

    # 2) Tampered audio_path pointing outside expected output dir -> seg 0 regenerates.
    outside_wav = paths.output / "outside.wav"
    outside_wav.write_bytes(wav0.read_bytes())
    tampered_outside = json.loads(json.dumps(baseline_cp0))
    tampered_outside["segments"][0]["audio_path"] = str(outside_wav)
    cp0_path.write_text(json.dumps(tampered_outside), encoding="utf-8")
    synth_texts.clear()
    res_outside = synthesize_segments(
        segments,
        transcript_stem="tamper_paths",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_tampered_paths",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert synth_texts == ["Seg zero."]
    assert res_outside.generated_count == 1

    # 3) Checkpoint file_size_bytes mismatch -> rejects reuse and regenerates.
    tampered_size = json.loads(json.dumps(baseline_cp0))
    tampered_size["segments"][0]["file_size_bytes"] = 999999
    cp0_path.write_text(json.dumps(tampered_size), encoding="utf-8")
    synth_texts.clear()
    res_size = synthesize_segments(
        segments,
        transcript_stem="tamper_paths",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_tampered_paths",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert synth_texts == ["Seg zero."]
    assert res_size.generated_count == 1


def test_legacy_backfill_checkpoint_write_failure_preserves_wav_and_reports_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubflow.utils.storage import AtomicWriteError

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    seg = TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Backfill write failure.")
    synth_calls = 0

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def ok_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        nonlocal synth_calls
        synth_calls += 1
        out_mp3.write_bytes(b"mp3-ok")

    res_legacy = synthesize_segments(
        [seg],
        transcript_stem="backfill_fail",
        cache_paths=paths,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    wav_path = res_legacy.segments[0].audio_path
    assert wav_path is not None and wav_path.exists()
    original_wav_bytes = wav_path.read_bytes()

    ckpt_dir = paths.chunks / "job_backfill_fail"
    real_atomic_write = tts.atomic_write_json

    def fail_backfill_write(target_path: Path, payload: object, **kwargs: object) -> Path:
        if "tts_seg_" in target_path.name:
            raise AtomicWriteError("Simulated backfill write failure")
        return real_atomic_write(target_path, payload, **kwargs)

    monkeypatch.setattr(tts, "atomic_write_json", fail_backfill_write)
    synth_calls = 0
    with pytest.raises(TTSSynthesisError) as exc_info:
        synthesize_segments(
            [seg],
            transcript_stem="backfill_fail",
            cache_paths=paths,
            chunk_checkpoint_dir=ckpt_dir,
            job_id="job_backfill_fail",
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=ok_synth,
            sleep_fn=lambda _: None,
        )

    assert synth_calls == 0
    assert wav_path.exists() and wav_path.read_bytes() == original_wav_bytes
    assert not (ckpt_dir / "tts_seg_0000.json").exists()
    assert exc_info.value.result is not None
    assert exc_info.value.result.failed_count == 1
    assert "checkpoint backfill failed" in (exc_info.value.result.segments[0].error or "").lower()


def test_in_memory_source_identity_determinism_and_settings_sensitivity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    # 1) Cache key & config fingerprint sensitivity to volume, pitch, and channels.
    base_key = compute_tts_cache_key(
        "Hello", voice="en-US-AndrewMultilingualNeural", rate="+0%", volume="+0%", pitch="+0Hz", sample_rate=24000, channels=1
    )
    assert base_key != compute_tts_cache_key(
        "Hello", voice="en-US-AndrewMultilingualNeural", rate="+0%", volume="+10%", pitch="+0Hz", sample_rate=24000, channels=1
    )
    assert base_key != compute_tts_cache_key(
        "Hello", voice="en-US-AndrewMultilingualNeural", rate="+0%", volume="+0%", pitch="+5Hz", sample_rate=24000, channels=1
    )
    assert base_key != compute_tts_cache_key(
        "Hello", voice="en-US-AndrewMultilingualNeural", rate="+0%", volume="+0%", pitch="+0Hz", sample_rate=24000, channels=2
    )

    base_fp = tts._build_tts_config_fingerprint(
        voice="en-US-AndrewMultilingualNeural", rate="+0%", volume="+0%", pitch="+0Hz", sample_rate=24000, channels=1
    )
    assert base_fp != tts._build_tts_config_fingerprint(
        voice="en-US-AndrewMultilingualNeural", rate="+0%", volume="+10%", pitch="+0Hz", sample_rate=24000, channels=1
    )
    assert base_fp != tts._build_tts_config_fingerprint(
        voice="en-US-AndrewMultilingualNeural", rate="+0%", volume="+0%", pitch="+5Hz", sample_rate=24000, channels=1
    )
    assert base_fp != tts._build_tts_config_fingerprint(
        voice="en-US-AndrewMultilingualNeural", rate="+0%", volume="+0%", pitch="+0Hz", sample_rate=24000, channels=2
    )

    # 2) Deterministic in-memory source identity when transcript_path=None.
    segs_a = [
        TranscriptSegment(index=0, start=0.0, end=2.0, original_text="O0", english_text="First line."),
        TranscriptSegment(index=1, start=2.0, end=4.0, original_text="O1", english_text="Second line."),
    ]
    segs_b = [
        TranscriptSegment(index=0, start=0.0, end=2.0, original_text="O0", english_text="First line."),
        TranscriptSegment(index=1, start=2.0, end=4.0, original_text="O1", english_text="Edited second line."),
    ]
    id_a1 = tts._resolve_tts_source_identity(segs_a, transcript_stem="mem", transcript_path=None, source_identity=None)
    id_a2 = tts._resolve_tts_source_identity(segs_a, transcript_stem="mem", transcript_path=None, source_identity=None)
    id_b = tts._resolve_tts_source_identity(segs_b, transcript_stem="mem", transcript_path=None, source_identity=None)
    assert id_a1 == id_a2
    assert id_a1 != id_b

    ckpt_dir = paths.chunks / "job_mem_determinism"
    synth_calls: list[str] = []

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def ok_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        synth_calls.append(text)
        out_mp3.write_bytes(b"mp3-ok")

    synthesize_segments(
        segs_a,
        transcript_stem="mem",
        transcript_path=None,
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_mem_determinism",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert synth_calls == ["First line.", "Second line."]

    # Identical in-memory segments reuse checkpoints with 0 network calls.
    synth_calls.clear()
    res_reuse = synthesize_segments(
        segs_a,
        transcript_stem="mem",
        transcript_path=None,
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_mem_determinism",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert synth_calls == []
    assert res_reuse.cached_count == 2

    # Changing seg 1 changes in-memory source identity -> invalidates seg 0 too.
    synth_calls.clear()
    res_changed = synthesize_segments(
        segs_b,
        transcript_stem="mem",
        transcript_path=None,
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_mem_determinism",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert synth_calls == ["First line.", "Edited second line."]
    assert res_changed.generated_count == 2


def test_checkpoint_rejects_bad_codec_nonpositive_duration_and_missing_wav_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)

    ckpt_dir = paths.chunks / "job_meta_and_legacy_cp"
    seg = TranscriptSegment(index=0, start=0.0, end=2.0, original_text="A", english_text="Strict metadata check.")
    calls = 0

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def ok_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        nonlocal calls
        calls += 1
        out_mp3.write_bytes(b"mp3-ok")

    synthesize_segments(
        [seg],
        transcript_stem="strict_cp",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_meta_and_legacy_cp",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    cp_path = ckpt_dir / "tts_seg_0000.json"
    baseline = json.loads(cp_path.read_text(encoding="utf-8"))

    # 1) Wrong checkpoint codec -> rejected, regenerates.
    bad_codec = json.loads(json.dumps(baseline))
    bad_codec["segments"][0]["codec"] = "mp3"
    cp_path.write_text(json.dumps(bad_codec), encoding="utf-8")
    calls = 0
    res_codec = synthesize_segments(
        [seg],
        transcript_stem="strict_cp",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_meta_and_legacy_cp",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert calls == 1 and res_codec.generated_count == 1

    # 2) Non-positive checkpoint duration -> rejected, regenerates.
    bad_dur = json.loads(json.dumps(baseline))
    bad_dur["segments"][0]["duration_seconds"] = 0.0
    cp_path.write_text(json.dumps(bad_dur), encoding="utf-8")
    calls = 0
    res_dur = synthesize_segments(
        [seg],
        transcript_stem="strict_cp",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_meta_and_legacy_cp",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert calls == 1 and res_dur.generated_count == 1

    # 3) Legacy Stage 7.3.2 checkpoint missing wav_sha256 -> safely rejected & upgraded.
    missing_hash = json.loads(json.dumps(baseline))
    del missing_hash["segments"][0]["wav_sha256"]
    cp_path.write_text(json.dumps(missing_hash), encoding="utf-8")
    calls = 0
    res_upgrade = synthesize_segments(
        [seg],
        transcript_stem="strict_cp",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_meta_and_legacy_cp",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=ok_synth,
        sleep_fn=lambda _: None,
    )
    assert calls == 1 and res_upgrade.generated_count == 1
    upgraded = json.loads(cp_path.read_text(encoding="utf-8"))
    assert len(upgraded["segments"][0]["wav_sha256"]) == 64


# ---------------------------------------------------------------------------
# Stage 7.5.6: aiohttp DNS/Connector OSError retry classification & breaker
# ---------------------------------------------------------------------------


def _make_connection_key():
    from aiohttp.client_reqrep import ConnectionKey

    return ConnectionKey(
        host="speech.platform.bing.com",
        port=443,
        is_ssl=True,
        ssl=True,
        proxy=None,
        proxy_auth=None,
        proxy_headers_hash=None,
    )


def test_aiohttp_dns_and_connector_os_errors_classified_consistently() -> None:
    import errno
    import socket
    import aiohttp

    key = _make_connection_key()

    # Transient aiohttp DNS and connector errors (including errno=None outer/inner)
    dns_gai = aiohttp.ClientConnectorDNSError(key, socket.gaierror(11001, "getaddrinfo failed"))
    assert dns_gai.errno == 11001 or dns_gai.errno is None
    assert tts._is_retryable_exception(dns_gai) is True

    dns_none = aiohttp.ClientConnectorDNSError(key, OSError(None, "dns resolution failed"))
    assert dns_none.errno is None
    assert tts._is_retryable_exception(dns_none) is True

    conn_none_with_net = aiohttp.ClientConnectorError(key, OSError(None, "unreachable"))
    assert conn_none_with_net.errno is None
    assert tts._is_retryable_exception(conn_none_with_net) is True

    conn_net_errno = aiohttp.ClientConnectorError(key, OSError(errno.ENETUNREACH, "network unreachable"))
    assert tts._is_retryable_exception(conn_net_errno) is True

    conn_gai_errno_none = aiohttp.ClientConnectorError(key, OSError(socket.EAI_NONAME, "no host"))
    assert tts._is_retryable_exception(conn_gai_errno_none) is True

    # Recognized network OSErrors remain transient
    assert tts._is_retryable_exception(OSError(errno.ECONNRESET, "reset")) is True
    assert tts._is_retryable_exception(OSError(errno.ENETUNREACH, "unreachable")) is True
    assert tts._is_retryable_exception(OSError(errno.EHOSTUNREACH, "host unreachable")) is True
    assert tts._is_retryable_exception(OSError(socket.EAI_AGAIN, "try again")) is True

    # Permanent errors MUST remain non-retryable
    assert tts._is_retryable_exception(PermissionError("access denied")) is False
    assert tts._is_retryable_exception(OSError(errno.ENOSPC, "no space left on device")) is False
    assert tts._is_retryable_exception(OSError(errno.EINVAL, "invalid argument")) is False
    assert tts._is_retryable_exception(aiohttp.ClientConnectorError(key, PermissionError("cert denied"))) is False
    assert tts._is_retryable_exception(aiohttp.ClientConnectorError(key, OSError(errno.ENOSPC, "disk full"))) is False
    assert tts._is_retryable_exception(aiohttp.ClientConnectorError(key, OSError(errno.EINVAL, "bad socket arg"))) is False


def test_aiohttp_dns_and_connector_errors_retry_and_unrelated_oserror_fails_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno
    import socket
    import aiohttp

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)
    key = _make_connection_key()

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    # 1) ClientConnectorDNSError and ClientConnectorError(errno=None) retry and recover
    for tag, exc_factory in [
        ("dns", lambda: aiohttp.ClientConnectorDNSError(key, socket.gaierror(11001, "getaddrinfo failed"))),
        ("conn_none", lambda: aiohttp.ClientConnectorError(key, OSError(None, "dns unreachable"))),
    ]:
        calls = 0

        async def flaky_dns(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path, _f=exc_factory) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise _f()
            out_mp3.write_bytes(b"mp3-ok")

        res = synthesize_segments(
            [TranscriptSegment(index=0, start=0.0, end=2.0, original_text="O", english_text=f"Recover {tag}")],
            transcript_stem=f"retry_{tag}",
            cache_paths=paths,
            max_retries=2,
            retry_base_delay=0.0,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=flaky_dns,
            sleep_fn=lambda _: None,
        )
        assert calls == 2
        assert res.generated_count == 1

    # 2) Unrelated OSError(EINVAL) and ClientConnectorError(ENOSPC) fail fast with 1 attempt
    for tag, perm_exc in [
        ("einval", OSError(errno.EINVAL, "unrelated os error")),
        ("enospc_conn", aiohttp.ClientConnectorError(key, OSError(errno.ENOSPC, "disk full"))),
    ]:
        calls = 0

        async def perm_fail(*args: object, _e=perm_exc) -> None:
            nonlocal calls
            calls += 1
            raise _e

        with pytest.raises(TTSSynthesisError):
            synthesize_segments(
                [TranscriptSegment(index=0, start=0.0, end=2.0, original_text="O", english_text=f"Perm {tag}")],
                transcript_stem=f"perm_{tag}",
                cache_paths=paths,
                max_retries=3,
                retry_base_delay=0.0,
                ffmpeg_bin="ffmpeg",
                ffprobe_bin="ffprobe",
                voice_lister=fake_lister,
                synthesizer=perm_fail,
                sleep_fn=lambda _: None,
            )
        assert calls == 1


def test_repeated_dns_failures_trip_circuit_breaker_and_preserve_existing_wavs_and_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket
    import aiohttp

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)
    key = _make_connection_key()
    ckpt_dir = paths.chunks / "job_dns_breaker"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    segments = [
        TranscriptSegment(index=i, start=float(i * 2), end=float((i + 1) * 2), original_text=f"H{i}", english_text=f"Line {i}")
        for i in range(6)
    ]

    # Seed segment 0 via a healthy first run (valid WAV + completed checkpoint on disk)
    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def only_seg0(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        if text == "Line 0":
            out_mp3.write_bytes(b"mp3-ok")
            return
        raise aiohttp.ClientConnectorDNSError(key, socket.gaierror(11001, "getaddrinfo failed"))

    # Run 1 with threshold=2:
    # seg 0 -> generated (streak=0)
    # seg 1 -> DNS fail after retries -> streak=1
    # seg 2 -> DNS fail after retries -> streak=2 -> CIRCUIT BREAKER OPENS
    # segs 3,4,5 -> skipped with ZERO synthesizer requests!
    synth_calls: list[str] = []

    async def tracked_dns_fail(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        synth_calls.append(text)
        await only_seg0(text, voice, rate, volume, pitch, out_mp3)

    with pytest.raises(TTSSynthesisError, match="circuit breaker opened") as exc_info:
        synthesize_segments(
            segments,
            transcript_stem="dns_breaker",
            cache_paths=paths,
            chunk_checkpoint_dir=ckpt_dir,
            job_id="job_dns_breaker",
            max_retries=1,
            retry_base_delay=0.0,
            circuit_breaker_threshold=2,
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            voice_lister=fake_lister,
            synthesizer=tracked_dns_fail,
            sleep_fn=lambda _: None,
        )

    res = exc_info.value.result
    assert res is not None
    assert res.generated_count == 1
    assert res.failed_count == 5

    # seg 0: 1 call; seg 1: 2 calls (1+1 retry); seg 2: 2 calls; segs 3..5: ZERO calls!
    assert synth_calls.count("Line 0") == 1
    assert synth_calls.count("Line 1") == 2
    assert synth_calls.count("Line 2") == 2
    assert "Line 3" not in synth_calls
    assert "Line 4" not in synth_calls
    assert "Line 5" not in synth_calls
    assert "circuit breaker opened" in (res.segments[3].error or "").lower()

    seg0_wav = res.segments[0].audio_path
    assert seg0_wav is not None and seg0_wav.exists()
    seg0_bytes = seg0_wav.read_bytes()
    seg0_cp = ckpt_dir / "tts_seg_0000.json"
    assert seg0_cp.exists()
    assert json.loads(seg0_cp.read_text(encoding="utf-8"))["status"] == "completed"

    # Run 2: DNS recovers; seg 0 is cached (resets streak), segs 1..5 regenerate cleanly!
    recovered_calls: list[str] = []

    async def recovered_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        recovered_calls.append(text)
        out_mp3.write_bytes(b"mp3-ok")

    res2 = synthesize_segments(
        segments,
        transcript_stem="dns_breaker",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="job_dns_breaker",
        max_retries=1,
        retry_base_delay=0.0,
        circuit_breaker_threshold=2,
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        voice_lister=fake_lister,
        synthesizer=recovered_synth,
        sleep_fn=lambda _: None,
    )
    assert res2.cached_count == 1
    assert res2.generated_count == 5
    assert res2.failed_count == 0
    assert "Line 0" not in recovered_calls
    assert seg0_wav.read_bytes() == seg0_bytes


def test_default_edge_synthesize_uses_30s_receive_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    captured_kwargs: dict[str, object] = {}
    saved_paths: list[str] = []

    class FakeCommunicate:
        def __init__(self, **kwargs: object) -> None:
            captured_kwargs.update(kwargs)

        async def save(self, output_path: str) -> None:
            saved_paths.append(output_path)
            Path(output_path).write_bytes(b"mp3-ok")

    monkeypatch.setattr(tts.edge_tts, "Communicate", FakeCommunicate)
    out_mp3 = tmp_path / "seg_0000.mp3"

    asyncio.run(
        tts._default_edge_synthesize(
            "Hello world",
            "en-US-AndrewMultilingualNeural",
            "+0%",
            "+0%",
            "+0Hz",
            out_mp3,
        )
    )

    assert captured_kwargs == {
        "text": "Hello world",
        "voice": "en-US-AndrewMultilingualNeural",
        "rate": "+0%",
        "volume": "+0%",
        "pitch": "+0Hz",
        "connect_timeout": 10,
        "receive_timeout": 30,
        "max_retries": 0,
    }
    assert saved_paths == [str(out_mp3)]
    assert out_mp3.read_bytes() == b"mp3-ok"


def test_synthesize_from_transcript_json_propagates_ffmpeg_and_ffprobe_bins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    transcript_json = paths.transcripts / "bin_prop.transcript.json"
    transcript_json.write_text(
        json.dumps(
            {
                "transcription": {
                    "segments": [
                        {
                            "index": 0,
                            "start": 0.0,
                            "end": 1.5,
                            "original_text": "नमस्ते",
                            "english_text": "Hello binary check.",
                            "translation_status": "ok",
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    resolved: list[tuple[str, str | None]] = []
    seen_ffmpeg_cmds: list[list[str]] = []
    seen_ffprobe_bins: list[str | None] = []

    def fake_resolve(name: str, explicit: str | None = None) -> str:
        resolved.append((name, explicit))
        return explicit or f"PATH_{name}"

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen_ffmpeg_cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"RIFF_WAV_DATA")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def fake_probe(path: Path, ffprobe_bin: str | None = None) -> dict[str, object]:
        seen_ffprobe_bins.append(ffprobe_bin)
        return {
            "streams": [
                {
                    "index": 0,
                    "codec_type": "audio",
                    "codec_name": "pcm_s16le",
                    "sample_rate": "24000",
                    "channels": 1,
                    "duration": "1.2",
                }
            ],
            "format": {"duration": "1.2"},
        }

    async def fake_lister():
        return [{"ShortName": "en-US-AndrewMultilingualNeural"}]

    async def fake_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        out_mp3.write_bytes(b"mp3-bytes")

    monkeypatch.setattr(tts, "resolve_binary", fake_resolve)
    monkeypatch.setattr(tts.subprocess, "run", fake_run)
    monkeypatch.setattr(tts, "probe_media", fake_probe)
    orig_synth = tts.synthesize_segments
    monkeypatch.setattr(
        tts,
        "synthesize_segments",
        lambda *args, **kwargs: orig_synth(
            *args,
            voice_lister=fake_lister,
            synthesizer=fake_synth,
            sleep_fn=lambda _: None,
            **kwargs,
        ),
    )

    # Custom binary paths propagate cleanly.
    tts.synthesize_from_transcript_json(
        transcript_json,
        cache_paths=paths,
        ffmpeg_bin="C:/custom/ffmpeg.exe",
        ffprobe_bin="C:/custom/ffprobe.exe",
    )
    assert ("ffmpeg", "C:/custom/ffmpeg.exe") in resolved
    assert ("ffprobe", "C:/custom/ffprobe.exe") in resolved
    assert seen_ffmpeg_cmds[-1][0] == "C:/custom/ffmpeg.exe"
    assert seen_ffprobe_bins[-1] == "C:/custom/ffprobe.exe"

    # Default None preserves PATH resolution.
    resolved.clear()
    seen_ffmpeg_cmds.clear()
    seen_ffprobe_bins.clear()
    tts.synthesize_from_transcript_json(
        transcript_json,
        cache_paths=paths,
        force=True,
    )
    assert ("ffmpeg", None) in resolved
    assert ("ffprobe", None) in resolved
    assert seen_ffmpeg_cmds[-1][0] == "PATH_ffmpeg"
    assert seen_ffprobe_bins[-1] == "PATH_ffprobe"


def test_canonical_build_tts_config_fingerprint_preservation_and_cache_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert tts._build_tts_config_fingerprint is tts.build_tts_config_fingerprint

    default_fp = tts.build_tts_config_fingerprint(
        voice=RuntimeSettings.tts_voice,
        rate=RuntimeSettings.tts_rate,
        volume=RuntimeSettings.tts_volume,
        pitch=RuntimeSettings.tts_pitch,
        sample_rate=RuntimeSettings.tts_sample_rate,
        channels=RuntimeSettings.tts_channels,
    )
    assert default_fp == "12eca0fb14176b21248224a8cd55345e5df8990225da45f931feda13a51b8c30"

    assert default_fp != tts.build_tts_config_fingerprint(
        voice="en-GB-RyanNeural",
        rate=RuntimeSettings.tts_rate,
        volume=RuntimeSettings.tts_volume,
        pitch=RuntimeSettings.tts_pitch,
        sample_rate=RuntimeSettings.tts_sample_rate,
        channels=RuntimeSettings.tts_channels,
    )
    assert default_fp != tts.build_tts_config_fingerprint(
        voice=RuntimeSettings.tts_voice,
        rate="+15%",
        volume=RuntimeSettings.tts_volume,
        pitch=RuntimeSettings.tts_pitch,
        sample_rate=RuntimeSettings.tts_sample_rate,
        channels=RuntimeSettings.tts_channels,
    )
    assert default_fp != tts.build_tts_config_fingerprint(
        voice=RuntimeSettings.tts_voice,
        rate=RuntimeSettings.tts_rate,
        volume="+5%",
        pitch=RuntimeSettings.tts_pitch,
        sample_rate=RuntimeSettings.tts_sample_rate,
        channels=RuntimeSettings.tts_channels,
    )
    assert default_fp != tts.build_tts_config_fingerprint(
        voice=RuntimeSettings.tts_voice,
        rate=RuntimeSettings.tts_rate,
        volume=RuntimeSettings.tts_volume,
        pitch="+5Hz",
        sample_rate=RuntimeSettings.tts_sample_rate,
        channels=RuntimeSettings.tts_channels,
    )
    assert default_fp != tts.build_tts_config_fingerprint(
        voice=RuntimeSettings.tts_voice,
        rate=RuntimeSettings.tts_rate,
        volume=RuntimeSettings.tts_volume,
        pitch=RuntimeSettings.tts_pitch,
        sample_rate=16000,
        channels=RuntimeSettings.tts_channels,
    )
    assert default_fp != tts.build_tts_config_fingerprint(
        voice=RuntimeSettings.tts_voice,
        rate=RuntimeSettings.tts_rate,
        volume=RuntimeSettings.tts_volume,
        pitch=RuntimeSettings.tts_pitch,
        sample_rate=RuntimeSettings.tts_sample_rate,
        channels=2,
    )

    paths = CachePaths(root=tmp_path / "DubFlow_Cache")
    paths.ensure_dirs()
    _mock_ffmpeg_and_ffprobe(monkeypatch)
    synth_calls = 0

    async def fake_lister():
        return [{"ShortName": RuntimeSettings.tts_voice}]

    async def fake_synth(text: str, voice: str, rate: str, volume: str, pitch: str, out_mp3: Path) -> None:
        nonlocal synth_calls
        synth_calls += 1
        out_mp3.write_bytes(b"mp3-ok")

    segs = [TranscriptSegment(index=0, start=0.0, end=2.0, original_text="O0", english_text="Hello cache.")]
    ckpt_dir = paths.chunks / "tts_fp_reuse"

    res1 = tts.synthesize_segments(
        segs,
        transcript_stem="demo",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="tts_fp_reuse",
        config_fingerprint=default_fp,
        voice_lister=fake_lister,
        synthesizer=fake_synth,
        sleep_fn=lambda _: None,
    )
    assert synth_calls == 1
    assert res1.segments[0].status == "generated"

    # Re-running without explicit config_fingerprint uses build_tts_config_fingerprint and reuses cached WAV/checkpoint.
    res2 = tts.synthesize_segments(
        segs,
        transcript_stem="demo",
        cache_paths=paths,
        chunk_checkpoint_dir=ckpt_dir,
        job_id="tts_fp_reuse",
        voice_lister=fake_lister,
        synthesizer=fake_synth,
        sleep_fn=lambda _: None,
    )
    assert synth_calls == 1
    assert res2.segments[0].status == "cached"
    assert res2.segments[0].cache_key == res1.segments[0].cache_key
