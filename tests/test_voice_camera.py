import subprocess
import sys
import threading
import time
import types

import numpy as np
import pytest
from solarian.core.data import ImageData

from solarian_voice.config import VoiceConfig

from solarian_agibot_x2.camera import X2CameraBus
from solarian_agibot_x2.voice import (
    APM_FRAME,
    SAMPLE_RATE,
    VAD_BEGIN,
    VAD_END,
    VAD_PROCESSING,
    EchoCanceller,
    SilenceFill,
    StreamPlayer,
    UtteranceAssembler,
    X2AudioBackend,
    X2VoiceOptions,
    to_pcm,
    webrtc_canceller,
    webrtc_cleanup,
)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_an_utterance_runs_from_begin_to_end():
    assembler = UtteranceAssembler()
    tone = np.sin(np.linspace(0, 20, 1600)).astype(np.float32) * 0.5

    assert assembler.push(VAD_PROCESSING, to_pcm(tone)) == (False, None), "nothing before a start"
    assert assembler.push(VAD_BEGIN, to_pcm(tone[:800]))[0]
    assert assembler.push(VAD_PROCESSING, to_pcm(tone[800:1200]))[1] is None
    started, utterance = assembler.push(VAD_END, to_pcm(tone[1200:]))

    assert not started
    assert utterance == pytest.approx(tone, abs=1e-4)


def test_a_reset_drops_the_utterance_under_way():
    assembler = UtteranceAssembler()
    assembler.push(VAD_BEGIN, to_pcm(np.zeros(160)))
    assembler.reset()

    assert assembler.push(VAD_END, to_pcm(np.zeros(160))) == (False, None)


def test_silence_fills_the_stream_where_the_robot_sent_nothing():
    clock, sent = Clock(), []
    fill = SilenceFill(16_000, sent.append, clock)

    fill.tick()
    clock.now += 0.03125
    fill.tick()

    assert [pcm for pcm in sent if pcm] == [bytes(1000)], "500 samples of zeros"


def test_a_burst_of_speech_puts_the_stream_ahead_until_a_silence():
    clock, sent = Clock(), []
    fill = SilenceFill(16_000, sent.append, clock)
    fill.tick()
    speech = b"\x01\x00" * 16_000

    fill.push(speech)
    clock.now += 0.5
    fill.tick()
    assert sent[-2:] == [speech, b""], "a second of speech covers the next half second; the tick still reports in"

    clock.now += 0.5625
    fill.tick()
    assert sent[-1] == bytes(2000)


def test_the_player_holds_the_first_audio_then_passes_it_through():
    clock, published = Clock(), []
    player = StreamPlayer(16_000, 0.2, lambda pcm, token: published.append((pcm, token)), 0.3, clock)
    chunk = bytes(3200)  # 100 ms

    player.write(chunk)
    assert published == []
    assert player.buffered_s == pytest.approx(0.5), "waits for 0.1 s more, plays 0.1 s, then the speaker's latency"

    player.write(chunk)
    assert [len(pcm) for pcm, _ in published] == [6400]
    clock.now += 0.05
    player.write(chunk)
    assert [len(pcm) for pcm, _ in published] == [6400, 3200]
    assert player.buffered_s == pytest.approx(0.25 + 0.3)


def test_the_player_holds_again_after_running_dry():
    clock, published = Clock(), []
    player = StreamPlayer(16_000, 0.2, lambda pcm, token: published.append(pcm), 0.3, clock)
    player.write(bytes(6400))
    clock.now += 1.0

    player.write(bytes(3200))
    player.write(bytes(1600))

    assert len(published) == 1
    assert player.gaps == 1, "the speaker ran dry once"


def test_the_player_recentres_on_its_delay_in_silence():
    clock, published = Clock(), []
    player = StreamPlayer(16_000, 0.2, lambda pcm, token: published.append(pcm), 0.0, clock)
    player.write(bytes(6400))
    clock.now += 0.15

    assert player.write(bytes(3200), silent=True) == pytest.approx(0.1), "150 ms short: the pause doubles, no more"
    assert len(published[-1]) == 2 * (1600 + 1600)
    assert player.write(bytes(3200)) == 0.0, "speech is never stretched"
    assert player.write(bytes(3200), silent=True) == pytest.approx(-0.1), "too much queued: dropped"
    assert player.buffered_s == pytest.approx(0.35)


def test_the_player_sends_no_silence_once_the_speech_is_heard():
    clock, published = Clock(), []
    player = StreamPlayer(16_000, 0.2, lambda pcm, token: published.append(pcm), 0.0, clock)
    speech = b"\x01\x00" * 1600  # 100 ms
    assert player.write(bytes(3200), silent=True) == pytest.approx(-0.1), "nothing said yet"
    player.write(speech + speech)
    clock.now += 0.1
    player.write(bytes(3200), silent=True)
    assert len(published) == 2, "a pause while it still speaks is kept"

    clock.now += 1.0
    assert player.write(bytes(3200), silent=True) == pytest.approx(-0.1)
    player.write(speech)
    assert len(published) == 2 and player.gaps == 0, "the next turn is held again, and that is no gap"


def test_clearing_the_player_switches_the_token():
    clock, published = Clock(), []
    player = StreamPlayer(16_000, 0.0, lambda pcm, token: published.append((pcm, token)), 0.3, clock)
    player.write(bytes(3200))

    player.clear()
    player.write(bytes(3200))

    (_, first), (empty, cleared), (_, after) = published
    assert empty == b""
    assert first != cleared == after
    assert player.buffered_s == pytest.approx(0.4)


def capture(mics, refs):
    """One raw capture message's bytes: 4 microphone columns, then 2 reference columns."""
    return np.column_stack([*mics, *refs]).astype("<i2").tobytes()


def recording_canceller():
    calls = []

    def cancel(mic, ref):
        calls.append((np.frombuffer(mic, "<i2"), np.frombuffer(ref, "<i2")))
        return mic

    return calls, cancel


def test_the_canceller_takes_its_microphone_and_the_mean_of_the_references():
    calls, cancel = recording_canceller()
    out = []
    echo = EchoCanceller(out.append, 1, cancel)
    n = APM_FRAME
    mics = [np.full(n, 10 * (c + 1)) for c in range(4)]

    echo.push(4, 2, capture(mics, [np.full(n, 100), np.full(n, 300)]))

    (mic, ref), = calls
    assert (mic == 20).all() and (ref == 200).all()
    assert np.frombuffer(b"".join(out), "<i2").tolist() == [20] * n


def test_the_canceller_works_in_whole_10_ms_frames_across_messages():
    calls, cancel = recording_canceller()
    out = []
    echo = EchoCanceller(out.append, 0, cancel)
    sizes = [70, 2 * APM_FRAME, APM_FRAME + 30, 50]
    ramp = np.arange(sum(sizes))

    start = 0
    for size in sizes:
        part = ramp[start:start + size]
        echo.push(4, 2, capture([part] * 4, [np.zeros(size)] * 2))
        start += size

    assert all(len(mic) == APM_FRAME for mic, _ in calls)
    assert np.frombuffer(b"".join(out), "<i2").tolist() == ramp[: 3 * APM_FRAME].tolist(), "in order, none lost"


def test_a_changed_channel_layout_is_followed_and_an_impossible_one_refused(caplog):
    calls, cancel = recording_canceller()
    echo = EchoCanceller(lambda pcm: None, 1, cancel)
    echo.push(4, 2, capture([np.ones(APM_FRAME)] * 4, [np.zeros(APM_FRAME)] * 2))

    echo.push(2, 1, np.column_stack([np.full(APM_FRAME, 5), np.full(APM_FRAME, 7), np.zeros(APM_FRAME)])
              .astype("<i2").tobytes())
    assert "changed from 4+2 to 2+1" in caplog.text
    assert (calls[-1][0] == 7).all()

    with pytest.raises(ValueError, match="mic_channel 1"):
        echo.push(1, 1, np.zeros((APM_FRAME, 2), dtype="<i2").tobytes())


def test_webrtc_removes_the_robots_voice_and_keeps_a_persons():
    pytest.importorskip("livekit")
    rng = np.random.default_rng(0)
    seconds = 4
    n = seconds * SAMPLE_RATE
    # Speech-like: noise in 200 ms bursts. The echo arrives 1 ms after its reference, quieter.
    envelope = np.repeat(rng.random(n // 3200) > 0.4, 3200)
    robot = rng.normal(0, 3000, n) * envelope
    echo_path = np.concatenate([np.zeros(16), robot[:-16]]) * 0.1
    person = np.zeros(n)
    person[3 * SAMPLE_RATE:] = rng.normal(0, 600, n - 3 * SAMPLE_RATE)
    out = []
    echo = EchoCanceller(out.append, 0, webrtc_canceller(X2VoiceOptions(noise_suppression=False)))

    for i in range(0, n, 480):
        mic = (echo_path + person)[i:i + 480]
        echo.push(4, 2, capture([mic] * 4, [robot[i:i + 480]] * 2))

    cleaned = np.frombuffer(b"".join(out), "<i2").astype(float)
    level = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)
    robot_only = slice(SAMPLE_RATE, 3 * SAMPLE_RATE)
    both = slice(int(3.2 * SAMPLE_RATE), n - 480)
    assert level(cleaned[robot_only]) < level(echo_path[robot_only]) - 20
    assert level(cleaned[both]) > level(person[both]) - 12, "a person talking over the robot is still heard"


def test_without_the_aec_extra_raw_input_needs_half_duplex(monkeypatch):
    import importlib.util

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "livekit" else real_find_spec(name, *a)
    )

    with pytest.raises(RuntimeError, match="aec"):
        X2AudioBackend(VoiceConfig(backend="agibot-x2", engine="live"))._cancels()
    assert X2AudioBackend(VoiceConfig(engine="live", live={"duplex": "half"}))._cancels() is False


def test_localvqe_needs_its_library_and_model_on_disk(tmp_path):
    library, model = tmp_path / "liblocalvqe.so", tmp_path / "model.gguf"
    options = {"canceller": "localvqe", "localvqe_library": str(library), "localvqe_model": str(model)}
    library.touch()

    with pytest.raises(RuntimeError, match="localvqe_model"):
        X2AudioBackend(VoiceConfig(engine="live", backend_options=options))._cancels()
    model.touch()
    assert X2AudioBackend(VoiceConfig(engine="live", backend_options=options))._cancels() is True


def test_the_canceller_takes_localvqes_256_sample_frames():
    calls, cancel = recording_canceller()
    out = []
    echo = EchoCanceller(out.append, 0, cancel, frame=256)
    ramp = np.arange(3 * 480)

    for start in range(0, len(ramp), 480):
        part = ramp[start:start + 480]
        echo.push(4, 2, capture([part] * 4, [np.zeros(480)] * 2))

    assert [len(mic) for mic, _ in calls] == [256] * 5
    assert np.frombuffer(b"".join(out), "<i2").tolist() == ramp[: 5 * 256].tolist()


def test_the_cleanup_after_localvqe_works_in_10_ms_frames_and_holds_the_rest():
    pytest.importorskip("livekit")
    clean = webrtc_cleanup(X2VoiceOptions(noise_suppression=False, auto_gain_control=True))

    sizes = [len(clean(bytes(2 * 256))) // 2 for _ in range(8)]

    assert all(size % APM_FRAME == 0 for size in sizes)
    assert sum(sizes) == 8 * 256 // APM_FRAME * APM_FRAME, "only the last partial frame is held"
    assert webrtc_cleanup(X2VoiceOptions(noise_suppression=False, auto_gain_control=False)) is None


def test_the_capture_process_feeds_the_stream_and_its_warnings_reach_the_log(caplog):
    script = (
        "import sys; sys.stderr.write('WARNING:late\\nnoise\\n'); sys.stderr.flush();"
        "sys.stdout.buffer.write(b'\\x01\\x00' * 480); sys.stdout.flush(); sys.stdin.read()"
    )
    backend = X2AudioBackend(VoiceConfig(engine="live"))
    backend._capture = subprocess.Popen(
        [sys.executable, "-c", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    got = []
    reader = threading.Thread(target=backend._read_capture, args=(backend._capture, got.append))
    reader.start()
    deadline = time.monotonic() + 5
    while sum(map(len, got)) < 960 and time.monotonic() < deadline:
        time.sleep(0.01)

    backend.close()
    reader.join(timeout=5)
    assert b"".join(got) == b"\x01\x00" * 480
    assert [r.getMessage() for r in caplog.records if r.levelname == "WARNING"] == ["late"]
    assert not any(r.levelname == "ERROR" for r in caplog.records), "a stop asked for is no failure"


def test_the_chained_engine_needs_the_assistants_input():
    with pytest.raises(ValueError, match="input: assistant"):
        X2AudioBackend(VoiceConfig(backend_options={"input": "raw"})).start(lambda: None, lambda u, r: None)
    with pytest.raises(ValueError):
        X2VoiceOptions.model_validate({"input": "raw", "mic_chanel": 2})


def camera_bus(rotation=0, width=640, height=480):
    cfg = types.SimpleNamespace(
        rotation=rotation, width=width, height=height, color_mode="bgr", archive_width=None, archive_height=None,
        resize_width=None, resize_height=None,
    )
    return X2CameraBus("ros2:rgbd_head_front", {"camera": types.SimpleNamespace(cfg=cfg)})


def jpeg(height, width):
    import cv2

    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[: height // 2] = (255, 0, 0)
    return cv2.imencode(".jpg", frame)[1].tobytes()


def test_the_camera_decodes_and_rotates_the_latest_frame(monkeypatch):
    monkeypatch.setattr("solarian.core.optical_remap.finish_camera_frame", lambda frame, cfg: frame)
    bus = camera_bus(rotation=90)
    bus.latest.push(jpeg(48, 64))

    frame = bus.read(ImageData, ["camera"])["camera"]

    assert frame.shape == (64, 48, 3)


def test_a_large_frame_is_decoded_at_the_smallest_scale_that_covers_the_configured_size(monkeypatch):
    monkeypatch.setattr("solarian.core.optical_remap.finish_camera_frame", lambda frame, cfg: frame)
    bus = camera_bus(width=160, height=100)
    bus.latest.push(jpeg(480, 640))

    first = bus.read(ImageData, ["camera"])["camera"]
    second = bus.read(ImageData, ["camera"])["camera"]

    assert first.shape == (480, 640, 3)
    assert second.shape == (120, 160, 3)


def test_a_camera_that_stops_sending_shows_black_and_comes_back(monkeypatch, caplog):
    monkeypatch.setattr("solarian.core.optical_remap.finish_camera_frame", lambda frame, cfg: frame)
    caplog.set_level("INFO")
    bus = camera_bus(width=64, height=48)
    clock = types.SimpleNamespace(now=time.monotonic())
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    bus.latest.push(jpeg(48, 64))
    assert bus.read(ImageData, ["camera"])["camera"].any()

    for _ in range(3):
        clock.now += 2.0
        frame = bus.read(ImageData, ["camera"])["camera"]
        assert frame.shape == (48, 64, 3) and not frame.any()
    assert caplog.text.count("sent nothing") == 1, "one warning for a gap, not one per frame"

    bus.latest.push(jpeg(48, 64))
    assert bus.read(ImageData, ["camera"])["camera"].any()
    assert "sends images again, after 4.0 s" in caplog.text


@pytest.mark.parametrize("data", [b"", b"not a jpeg"])
def test_a_broken_image_shows_black(monkeypatch, data):
    monkeypatch.setattr("solarian.core.optical_remap.finish_camera_frame", lambda frame, cfg: frame)
    bus = camera_bus(width=64, height=48)
    bus.latest.push(data)
    assert not bus.read(ImageData, ["camera"])["camera"].any()
