"""The X2's microphones and speaker, as a solarian-voice backend (``backend: agibot-x2``).

Two inputs, chosen by ``backend_options.input``:

- ``raw`` (the default, live engine only): the microphones as the robot
  captures them, always on, with the speaker's own signal recorded beside
  them. Solarian removes that echo itself (WebRTC's audio processing, the
  ``aec`` extra) in a process of its own (``capture.py``), and turns
  Agibot's assistant off, so no wake word is ever listened for. Woken
  outside stable stand, that assistant starts an animation that never ends
  and locks the robot's mode changes until a power cycle.
- ``assistant``: what Agibot's assistant hears. Its interaction computer
  denoises the microphones and marks where speech starts and ends, at 16 kHz
  mono, but only after its wake word; in ``only_voice`` mode one wake word
  keeps it listening. For the live engine these segments become one stream,
  with silence where the robot sent nothing.

What the robot says goes to its speaker as a PCM stream.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from typing import Any, Callable, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from solarian_voice.backends import AudioBackend, AudioPlayer, OnAudio

logger = logging.getLogger(__name__)


class X2VoiceOptions(BaseModel):
    """``backend_options`` of ``backend: agibot-x2``."""

    model_config = ConfigDict(extra="forbid")

    input: Literal["raw", "assistant"] = "raw"
    #: Which of the robot's 4 microphones ``raw`` listens to. All four hear
    #: the same within 1 dB; channel 1 tracks the speaker's echo best.
    mic_channel: int = 1
    #: What removes the robot's voice. ``webrtc`` (the ``aec`` extra) also
    #: mutes the person while the robot talks, so they cannot interrupt it:
    #: the robot's voice reaches the microphones 25 dB louder than theirs.
    #: ``localvqe``, a small neural canceller, keeps them; it needs the two
    #: files below, which deploy/x2/install.sh builds and downloads.
    canceller: Literal["webrtc", "localvqe"] = "webrtc"
    #: LocalVQE's ``liblocalvqe.so`` and its echo-only model
    #: (``localvqe-v1.4-aec-200K-f32.gguf``).
    localvqe_library: str | None = None
    localvqe_model: str | None = None
    #: WebRTC's noise suppression after the echo is removed. After LocalVQE
    #: it garbles the speech, so turn it off there.
    noise_suppression: bool = True
    #: WebRTC's adaptive gain. Speech a metre away reaches the microphones at
    #: about -50 dBFS; this lifts it to about -30, and the room's noise with it.
    auto_gain_control: bool = False

#: ``audio_vad_state`` values on ``/agent/process_audio_output``.
VAD_BEGIN, VAD_PROCESSING, VAD_END = 1, 2, 3
SAMPLE_RATE = 16_000
#: Names this program to the robot's audio focus and playback.
PKG_NAME = "solarian"
FOCUS_PRIORITY = 6
#: Focus requests: 3 sends over about 3.5 s. The focus service answers one
#: request at a time, seconds each when busy, so more sends only queue up.
FOCUS_CALL = {"attempts": 3, "timeout_s": 0.5}
#: s between the last sample going out and it being heard.
PLAYBACK_LATENCY_S = 0.3
#: The audio processing module takes exactly 10 ms per call.
APM_FRAME = SAMPLE_RATE // 100
#: Agibot's assistant's run mode (``AgentPropertyIdType.AGENT_PROPERTY_RUN_MODE``).
RUN_MODE_KEY = 2
#: The raw capture's queue, in messages of 30 ms: audio read late is heard late.
CAPTURE_DEPTH = 10
#: s a capture message may wait before the capture says it is behind, and how often it says so.
CAPTURE_LATE_S = 0.5
CAPTURE_WARN_EVERY_S = 10.0
#: The capture's last stderr lines, logged if it dies.
CAPTURE_STDERR_LINES = 20
NO_AEC = (
    "The X2's raw microphones hear the robot's own voice: pip install 'solarian-agibot-x2[aec]' "
    "to cancel it, or set live.duplex: half, or backend_options.input: assistant."
)
NO_LOCALVQE = (
    "backend_options.canceller: localvqe needs backend_options.localvqe_library and localvqe_model, "
    "which deploy/x2/install.sh builds and downloads; or set canceller: webrtc."
)


class UtteranceAssembler:
    """Joins the robot's speech stream into utterances."""

    def __init__(self):
        self._chunks: list[bytes] | None = None

    def push(self, state: int, pcm: bytes) -> tuple[bool, np.ndarray | None]:
        """One message: whether speech just started, and the utterance if it just ended."""
        if state == VAD_BEGIN:
            self._chunks = [pcm]
            return True, None
        if self._chunks is None:
            return False, None
        self._chunks.append(pcm)
        if state != VAD_END:
            return False, None
        samples = np.frombuffer(b"".join(self._chunks), dtype="<i2").astype(np.float32) / 32768.0
        self._chunks = None
        return False, samples

    def reset(self) -> None:
        self._chunks = None


def to_pcm(chunk: np.ndarray) -> bytes:
    """Mono float samples in [-1, 1] as the S16LE bytes the speaker takes."""
    return (np.clip(chunk, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


class SilenceFill:
    """Makes the robot's speech segments one stream that keeps pace with real time.

    Speech goes out as it arrives; :meth:`tick` adds the zeros that keep the
    samples handed over level with the time passed. A burst (the robot sends
    the start of each utterance at once) puts the stream ahead, and the next
    silence lets real time catch up.
    """

    def __init__(self, rate: int, on_audio: OnAudio, clock: Callable[[], float] = time.monotonic):
        self.rate = rate
        self._on_audio = on_audio
        self._clock = clock
        self._lock = threading.Lock()
        self._started_at: float | None = None
        self._sent = 0

    def push(self, pcm: bytes) -> None:
        with self._lock:
            self._on_audio(pcm)
            self._sent += len(pcm) // 2

    def tick(self) -> None:
        with self._lock:
            now = self._clock()
            if self._started_at is None:
                self._started_at = now
            owed = int((now - self._started_at) * self.rate) - self._sent
            # Empty while a burst keeps the stream ahead: the session counts a
            # gap between calls as this process stalling, and it is not.
            self._on_audio(bytes(2 * max(owed, 0)))
            self._sent += max(owed, 0)


#: One frame of the microphone and of the speaker's reference in, the
#: microphone without the echo out; S16LE mono at 16 kHz.
Cancel = Callable[[bytes, bytes], bytes]


def _webrtc_apm(options: X2VoiceOptions, echo_cancellation: bool):
    try:
        from livekit import rtc
    except ImportError:
        raise RuntimeError(NO_AEC) from None
    return rtc, rtc.AudioProcessingModule(
        echo_cancellation=echo_cancellation,
        noise_suppression=options.noise_suppression,
        high_pass_filter=True,
        auto_gain_control=options.auto_gain_control,
    )


def webrtc_canceller(options: X2VoiceOptions) -> Cancel:
    """Cancels 10 ms frames (``APM_FRAME``)."""
    rtc, apm = _webrtc_apm(options, echo_cancellation=True)

    def cancel(mic: bytes, ref: bytes) -> bytes:
        apm.process_reverse_stream(rtc.AudioFrame(ref, SAMPLE_RATE, 1, APM_FRAME))
        apm.set_stream_delay_ms(0)
        near = rtc.AudioFrame(bytearray(mic), SAMPLE_RATE, 1, APM_FRAME)
        apm.process_stream(near)
        return bytes(near.data)

    return cancel


def localvqe_canceller(options: X2VoiceOptions) -> tuple[Cancel, int]:
    """LocalVQE's echo canceller, and the frame it takes in samples (256)."""
    import ctypes

    if not (options.localvqe_library and options.localvqe_model):
        raise RuntimeError(NO_LOCALVQE)
    lib = ctypes.CDLL(options.localvqe_library)
    handle = ctypes.c_void_p
    pcm = np.ctypeslib.ndpointer(np.int16, flags="C_CONTIGUOUS")
    lib.localvqe_options_new.restype = handle
    lib.localvqe_options_set_model_path.argtypes = [handle, ctypes.c_char_p]
    lib.localvqe_options_set_threads.argtypes = [handle, ctypes.c_int]
    lib.localvqe_options_free.argtypes = [handle]
    lib.localvqe_new_with_options.restype = handle
    lib.localvqe_new_with_options.argtypes = [handle]
    lib.localvqe_hop_length.argtypes = [handle]
    lib.localvqe_last_error.restype = ctypes.c_char_p
    lib.localvqe_last_error.argtypes = [handle]
    lib.localvqe_process_frame_s16.argtypes = [handle, pcm, pcm, ctypes.c_int, pcm]
    settings = lib.localvqe_options_new()
    lib.localvqe_options_set_model_path(settings, options.localvqe_model.encode())
    # More threads only add jitter on the robot's busy computer: 5 ms per
    # 16 ms frame on one core, a p99 of 70 ms on four.
    lib.localvqe_options_set_threads(settings, 1)
    ctx = lib.localvqe_new_with_options(settings)
    lib.localvqe_options_free(settings)
    if not ctx:
        raise RuntimeError(f"LocalVQE could not load {options.localvqe_model}")
    hop = lib.localvqe_hop_length(ctx)
    out = np.zeros(hop, dtype=np.int16)

    def cancel(mic: bytes, ref: bytes) -> bytes:
        if lib.localvqe_process_frame_s16(
            ctx, np.frombuffer(mic, dtype=np.int16), np.frombuffer(ref, dtype=np.int16), hop, out
        ):
            raise RuntimeError(f"LocalVQE: {lib.localvqe_last_error(ctx).decode()}")
        return out.tobytes()

    return cancel, hop


def webrtc_cleanup(options: X2VoiceOptions) -> Callable[[bytes], bytes] | None:
    """WebRTC's noise suppression and gain on audio whose echo is already
    removed; None when both are off. Holds back what does not fill 10 ms."""
    if not (options.noise_suppression or options.auto_gain_control):
        return None
    rtc, apm = _webrtc_apm(options, echo_cancellation=False)
    pending = b""

    def clean(pcm: bytes) -> bytes:
        nonlocal pending
        pcm = pending + pcm
        whole = len(pcm) - len(pcm) % (2 * APM_FRAME)
        out = []
        for start in range(0, whole, 2 * APM_FRAME):
            frame = rtc.AudioFrame(bytearray(pcm[start : start + 2 * APM_FRAME]), SAMPLE_RATE, 1, APM_FRAME)
            apm.process_stream(frame)
            out.append(bytes(frame.data))
        pending = pcm[whole:]
        return b"".join(out)

    return clean


class EchoCanceller:
    """One microphone of the robot's raw capture, with the robot's own voice removed.

    Each capture message interleaves the microphone channels and then the
    speaker's reference channels, sampled together: the echo reaches the
    microphones about 1 ms after its reference, so the delay is fixed and
    the canceller needs no alignment. The reference is the mean of its
    channels (the speaker's two, identical within 0.1 %).
    """

    def __init__(self, on_audio: OnAudio, mic_channel: int, cancel: Cancel, frame: int = APM_FRAME):
        self._on_audio = on_audio
        self.mic_channel = mic_channel
        self._cancel = cancel
        self.frame = frame
        self._layout: tuple[int, int] | None = None
        self._pending = np.zeros((0, 2), dtype=np.int16)

    def push(self, mic_channels: int, ref_channels: int, data: bytes) -> None:
        layout = (mic_channels, ref_channels)
        if layout != self._layout:
            if self._layout is not None:
                logger.warning("The X2's capture changed from %d+%d to %d+%d channels", *self._layout, *layout)
            if self.mic_channel >= mic_channels or ref_channels == 0:
                raise ValueError(
                    f"The X2 captures {mic_channels} microphones and {ref_channels} references; "
                    f"backend_options.mic_channel {self.mic_channel} cannot be cancelled"
                )
            self._layout = layout
            self._pending = self._pending[:0]
        width = mic_channels + ref_channels
        samples = np.frombuffer(data, dtype="<i2")
        samples = samples[: len(samples) - len(samples) % width].reshape(-1, width)
        pair = np.empty((len(samples), 2), dtype=np.int16)
        pair[:, 0] = samples[:, self.mic_channel]
        pair[:, 1] = samples[:, mic_channels:].astype(np.int32).mean(axis=1)
        pending = np.concatenate([self._pending, pair])
        whole = len(pending) - len(pending) % self.frame
        if whole:
            frames = pending[:whole].reshape(-1, self.frame, 2)
            self._on_audio(b"".join(self._cancel(f[:, 0].tobytes(), f[:, 1].tobytes()) for f in frames))
        self._pending = pending[whole:]


class StreamPlayer(AudioPlayer):
    """A continuous stream to a speaker that queues what it is sent.

    The speaker does not say how much it holds, so that is counted from what
    was published: it plays in real time from the first sample on. One token
    for the whole stream; a new one makes the speaker drop the old.
    """

    def __init__(
        self,
        rate: int,
        delay_s: float,
        publish: Callable[[bytes, str], None],
        latency_s: float = PLAYBACK_LATENCY_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        super().__init__(rate, delay_s)
        self._publish = publish
        self.latency_s = latency_s
        self._clock = clock
        self._lock = threading.Lock()
        self._token = uuid.uuid4().hex
        self._held: list[bytes] = []
        self._held_s = 0.0
        #: When what was published runs out, on the clock.
        self._plays_until = 0.0
        #: When the last speech published has been heard.
        self._voiced_until = 0.0

    def write(self, pcm: bytes, silent: bool = False) -> float:
        if not pcm:
            return 0.0
        with self._lock:
            now = self._clock()
            if silent and not self._held and self._voiced_until <= now:
                # Between turns. The speaker falls behind a little on every
                # message, so a stream of silence would build a backlog that
                # the next turn waits behind, unseen by this count.
                if self._plays_until <= now:
                    self._plays_until = 0.0
                return -len(pcm) / 2 / self.rate
            if self._plays_until > now:
                shift = 0.0
                if silent:
                    shift = self._recentre(self._plays_until - now, len(pcm) / 2 / self.rate)
                    if shift < 0:
                        return shift
                    pcm = bytes(2 * round(shift * self.rate)) + pcm
                self._send(pcm, now)
                if not silent:
                    self._voiced_until = self._plays_until
                return shift
            if self._plays_until and not self._held:
                self.gaps += 1
            self._held.append(pcm)
            self._held_s += len(pcm) / 2 / self.rate
            if self._held_s >= self.delay_s:
                self._send(b"".join(self._held), now)
                self._held, self._held_s = [], 0.0
                self._voiced_until = self._plays_until
        return 0.0

    def _send(self, pcm: bytes, now: float) -> None:
        self._publish(pcm, self._token)
        self._plays_until = max(self._plays_until, now) + len(pcm) / 2 / self.rate

    def clear(self) -> None:
        with self._lock:
            self._held, self._held_s = [], 0.0
            self._plays_until = self._voiced_until = 0.0
            self._token = uuid.uuid4().hex
            self._publish(b"", self._token)

    @property
    def buffered_s(self) -> float:
        with self._lock:
            ahead = max(0.0, self._plays_until - self._clock())
            held = 0.0 if ahead else max(0.0, self.delay_s - self._held_s)
            return held + self._held_s + ahead + self.latency_s


class X2AudioBackend(AudioBackend):
    streams = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.options = X2VoiceOptions.model_validate(cfg.backend_options)
        self._subscription = None
        self._capture: subprocess.Popen | None = None
        self._on_message: Callable[[Any], None] = lambda msg: None
        self._playback = None
        self._quiet = threading.Event()
        self._clock_thread: threading.Thread | None = None
        self._holds_focus = False

    def start(self, on_speech_start, on_utterance) -> None:
        if self.options.input == "raw":
            raise ValueError(
                "The X2's raw microphones stream to the live engine only; the chained engine "
                "needs backend_options.input: assistant, which marks where speech starts and ends."
            )
        assembler = UtteranceAssembler()

        def on_audio(msg) -> None:
            if not self.listening:
                assembler.reset()
                return
            started, utterance = assembler.push(msg.audio_vad_state.value, bytes(msg.audio_data))
            if started:
                on_speech_start()
            if utterance is not None:
                on_utterance(utterance, SAMPLE_RATE)

        self._subscribe(on_audio)
        self._open_speaker()

    def start_stream(self, rate, on_audio) -> None:
        if rate != SAMPLE_RATE:
            raise ValueError(f"The X2's microphones stream at {SAMPLE_RATE} Hz; set live.audio_rate to {SAMPLE_RATE}.")
        if self.options.input == "raw":
            settings = {"options": self.options.model_dump(), "cancel": self._cancels()}
            self._turn_off_assistant()
            self._capture = subprocess.Popen(
                [sys.executable, "-m", "solarian_agibot_x2.capture", json.dumps(settings)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            threading.Thread(
                target=self._read_capture, args=(self._capture, on_audio), name="x2-voice-capture", daemon=True
            ).start()
            return
        fill = SilenceFill(rate, on_audio)
        self._subscribe(lambda msg: fill.push(bytes(msg.audio_data)))

        def keep_pace() -> None:
            while not self._quiet.wait(0.02):
                fill.tick()

        self._quiet.clear()
        self._clock_thread = threading.Thread(target=keep_pace, name="x2-voice-stream", daemon=True)
        self._clock_thread.start()

    def _cancels(self) -> bool:
        """Whether the capture removes the robot's voice: webrtc needs the aec extra, localvqe its two files."""
        if self.options.canceller == "localvqe":
            files = (self.options.localvqe_library, self.options.localvqe_model)
            available, missing = all(path and os.path.exists(path) for path in files), NO_LOCALVQE
        else:
            available, missing = importlib.util.find_spec("livekit") is not None, NO_AEC
        if available:
            return True
        if self.cfg.live.duplex != "half":
            raise RuntimeError(missing)
        # Half duplex mutes the input while the robot talks: the echo is not heard either way.
        logger.info("No echo cancellation (%s is missing); half duplex keeps the echo out.", self.options.canceller)
        return False

    def _read_capture(self, capture: subprocess.Popen, on_audio: OnAudio) -> None:
        stderr: deque[str] = deque(maxlen=CAPTURE_STDERR_LINES)

        def relay_stderr() -> None:
            for raw in capture.stderr:
                line = raw.decode(errors="replace").rstrip()
                if line.startswith("WARNING:"):
                    logger.warning(line.removeprefix("WARNING:"))
                stderr.append(line)

        relay = threading.Thread(target=relay_stderr, name="x2-voice-capture-log", daemon=True)
        relay.start()
        # read1: whatever the pipe holds, so a late read catches up in one call.
        while pcm := capture.stdout.read1(65536):
            on_audio(pcm)
        code = capture.wait()
        relay.join(timeout=1.0)
        if code and capture is self._capture:
            logger.error("The X2's microphone capture stopped (exit %d):\n%s", code, "\n".join(stderr))

    def open_player(self, rate, delay_s) -> AudioPlayer:
        self._open_speaker()
        self._request_speaker()
        return StreamPlayer(rate, delay_s, lambda pcm, token: self._publish(pcm, rate, token))

    def _subscribe(self, on_message) -> None:
        from aimdk_msgs.msg import ProcessedAudioOutput

        from solarian_agibot_x2 import ros

        self._on_message = on_message
        # Kept once made, across reopens: see ros.shared_node. A deep queue:
        # the assistant sends the start of each utterance in one burst.
        if self._subscription is None:
            self._subscription = ros.shared_node().create_subscription(
                ProcessedAudioOutput,
                "/agent/process_audio_output",
                lambda msg: self._on_message(msg),
                ros.qos(reliable=False, depth=500),
            )

    def _turn_off_assistant(self) -> None:
        """Put Agibot's assistant in ``no_voice``: it stops listening for its wake word.

        The robot saves the mode, but there is no call to read it back, so it
        is set on every start in case a reset put it back.
        """
        from aimdk_msgs.msg import AgentPropertiesValue
        from aimdk_msgs.srv import SetAgentPropertiesRequest

        from solarian_agibot_x2 import ros

        client = ros.shared_node().create_client(
            SetAgentPropertiesRequest, "/aimdk_5Fmsgs/srv/SetAgentPropertiesRequest"
        )
        request = SetAgentPropertiesRequest.Request()
        prop = AgentPropertiesValue()
        prop.key.value = RUN_MODE_KEY
        prop.value = "no_voice"
        request.contents.properties = [prop]
        try:
            response = ros.call(client, request, request.header.header)
        except TimeoutError as exc:
            logger.warning(
                "Could not turn off Agibot's assistant (%s): its wake word, said outside stable stand, "
                "locks the robot's modes until a power cycle.",
                exc,
            )
            return
        if response.header.header.code:
            logger.warning("Agibot's assistant refused to turn off (code %d).", response.header.header.code)

    def _open_speaker(self) -> None:
        from aimdk_msgs.msg import AudioPlayback
        from aimdk_msgs.srv import AbandonAudioFocus, RequestAudioFocus

        from solarian_agibot_x2 import ros

        if self._playback is not None:
            return
        node = ros.shared_node()
        self._playback = node.create_publisher(AudioPlayback, "/aima/hal/audio/playback", ros.qos(reliable=True))
        self._request_focus = node.create_client(RequestAudioFocus, "/aimdk_5Fmsgs/srv/RequestAudioFocus")
        self._abandon_focus = node.create_client(AbandonAudioFocus, "/aimdk_5Fmsgs/srv/AbandonAudioFocus")

    def _request_speaker(self) -> None:
        from aimdk_msgs.srv import RequestAudioFocus

        from solarian_agibot_x2 import ros

        request = RequestAudioFocus.Request()
        request.focus_requester.pkg_name = PKG_NAME
        request.focus_requester.priority = FOCUS_PRIORITY
        try:
            response = ros.call(self._request_focus, request, request.request.header, **FOCUS_CALL)
        except TimeoutError as exc:
            # Focus only ranks who plays; the speaker plays without it.
            logger.warning("The X2 did not answer about its speaker (%s); playing anyway.", exc)
        else:
            if not response.focus_response.focus_gain:
                logger.warning("The X2 did not give Solarian the speaker; something with higher priority is playing.")
        self._holds_focus = True

    def _release_speaker(self, wait: bool = True) -> None:
        from aimdk_msgs.srv import AbandonAudioFocus

        from solarian_agibot_x2 import ros

        release = AbandonAudioFocus.Request()
        # Matched against the request field by field.
        release.focus_requester.pkg_name = PKG_NAME
        release.focus_requester.priority = FOCUS_PRIORITY
        if not wait:
            release.request.header.stamp = ros.now_msg()
            self._abandon_focus.call_async(release)
        else:
            try:
                ros.call(self._abandon_focus, release, release.request.header, **FOCUS_CALL)
            except TimeoutError as exc:
                logger.warning("The X2 did not answer when Solarian released its speaker (%s).", exc)
        self._holds_focus = False

    def play(self, chunks, sample_rate, stop: threading.Event) -> None:
        self._request_speaker()
        token = uuid.uuid4().hex
        first_at, seconds = None, 0.0
        try:
            for chunk in chunks:
                if stop.is_set():
                    self._interrupt(sample_rate)
                    return
                self._publish(to_pcm(chunk), sample_rate, token)
                first_at = time.monotonic() if first_at is None else first_at
                seconds += len(chunk) / sample_rate
            if first_at is not None:
                done_at = max(first_at + seconds, time.monotonic()) + PLAYBACK_LATENCY_S
                if stop.wait(max(0.0, done_at - time.monotonic())):
                    self._interrupt(sample_rate)
        finally:
            self._release_speaker()

    def _publish(self, pcm: bytes, sample_rate: int, token: str) -> None:
        from aimdk_msgs.msg import AudioPlayback

        from solarian_agibot_x2 import ros

        msg = AudioPlayback()
        msg.stamps = ros.now_msg()
        msg.info.channels = 1
        msg.info.sample_rate = sample_rate
        msg.data.data = pcm
        msg.pkg_name = PKG_NAME
        msg.token_id = token
        self._playback.publish(msg)

    def _interrupt(self, sample_rate: int) -> None:
        """A new token clears what the speaker still holds."""
        self._publish(b"", sample_rate, uuid.uuid4().hex)

    def close(self) -> None:
        if self._clock_thread is not None:
            self._quiet.set()
            self._clock_thread.join(timeout=1.0)
            self._clock_thread = None
        if self._capture is not None:
            capture, self._capture = self._capture, None
            capture.stdin.close()
            try:
                capture.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                capture.kill()
        self._on_message = lambda msg: None
        if self._holds_focus:
            # Sent once, unanswered: shutdown does not wait seconds on the focus service.
            self._release_speaker(wait=False)
