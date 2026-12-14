import time
import types

import numpy as np
import pytest
from solarian.core.data import ImageData

from solarian_agibot_x2.camera import X2CameraBus
from solarian_agibot_x2.voice import (
    VAD_BEGIN,
    VAD_END,
    VAD_PROCESSING,
    SilenceFill,
    StreamPlayer,
    UtteranceAssembler,
    to_pcm,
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

    assert player.write(bytes(3200), silent=True) == pytest.approx(0.15), "50 ms left, 150 ms added"
    assert len(published[-1]) == 2 * (2400 + 1600)
    assert player.write(bytes(3200)) == 0.0, "speech is never stretched"
    assert player.write(bytes(3200), silent=True) == pytest.approx(-0.1), "too much queued: dropped"
    assert player.buffered_s == pytest.approx(0.4)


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
    bus.push(jpeg(48, 64))

    frame = bus.read(ImageData, ["camera"])["camera"]

    assert frame.shape == (64, 48, 3)


def test_a_large_frame_is_decoded_at_the_smallest_scale_that_covers_the_configured_size(monkeypatch):
    monkeypatch.setattr("solarian.core.optical_remap.finish_camera_frame", lambda frame, cfg: frame)
    bus = camera_bus(width=160, height=100)
    bus.push(jpeg(480, 640))

    first = bus.read(ImageData, ["camera"])["camera"]
    second = bus.read(ImageData, ["camera"])["camera"]

    assert first.shape == (480, 640, 3)
    assert second.shape == (120, 160, 3)


def test_a_camera_that_stopped_sending_fails_the_read(monkeypatch):
    bus = camera_bus()
    bus.push(jpeg(8, 8))
    monkeypatch.setattr(time, "monotonic", lambda: bus._jpeg_at + 5.0)

    with pytest.raises(ConnectionError, match="sent nothing"):
        bus.read(ImageData, ["camera"])
