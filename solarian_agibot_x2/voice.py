"""The X2's microphones and speaker, as a solarian-voice backend (``backend: agibot-x2``).

The robot cuts utterances itself: its interaction computer denoises the
microphones and marks where speech starts and ends, at 16 kHz mono. It only
listens after its wake word. In ``only_voice`` mode (its built-in
conversation off) one wake word keeps it listening, which is the mode to use
with Solarian. What the robot says goes to its speaker as a PCM stream.

For the live engine the same speech segments become one continuous stream,
with silence where the robot sent nothing.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Any, Callable

import numpy as np

from solarian_voice.backends import AudioBackend, AudioPlayer, OnAudio

logger = logging.getLogger(__name__)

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

    def write(self, pcm: bytes, silent: bool = False) -> float:
        if not pcm:
            return 0.0
        with self._lock:
            now = self._clock()
            if self._plays_until > now:
                shift = 0.0
                if silent:
                    shift = self._recentre(self._plays_until - now, len(pcm) / 2 / self.rate)
                    if shift < 0:
                        return shift
                    pcm = bytes(2 * round(shift * self.rate)) + pcm
                self._send(pcm, now)
                return shift
            if self._plays_until and not self._held:
                self.gaps += 1
            self._held.append(pcm)
            self._held_s += len(pcm) / 2 / self.rate
            if self._held_s >= self.delay_s:
                self._send(b"".join(self._held), now)
                self._held, self._held_s = [], 0.0
        return 0.0

    def _send(self, pcm: bytes, now: float) -> None:
        self._publish(pcm, self._token)
        self._plays_until = max(self._plays_until, now) + len(pcm) / 2 / self.rate

    def clear(self) -> None:
        with self._lock:
            self._held, self._held_s = [], 0.0
            self._plays_until = 0.0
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
        self._subscription = None
        self._on_message: Callable[[Any], None] = lambda msg: None
        self._playback = None
        self._quiet = threading.Event()
        self._clock_thread: threading.Thread | None = None
        self._holds_focus = False

    def start(self, on_speech_start, on_utterance) -> None:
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
        fill = SilenceFill(rate, on_audio)
        self._subscribe(lambda msg: fill.push(bytes(msg.audio_data)))

        def keep_pace() -> None:
            while not self._quiet.wait(0.02):
                fill.tick()

        self._quiet.clear()
        self._clock_thread = threading.Thread(target=keep_pace, name="x2-voice-stream", daemon=True)
        self._clock_thread.start()

    def open_player(self, rate, delay_s) -> AudioPlayer:
        self._open_speaker()
        self._request_speaker()
        return StreamPlayer(rate, delay_s, lambda pcm, token: self._publish(pcm, rate, token))

    def _subscribe(self, on_message) -> None:
        from aimdk_msgs.msg import ProcessedAudioOutput

        from solarian_agibot_x2 import ros

        self._on_message = on_message
        # Kept once made, across reopens: see ros.shared_node. A deep queue:
        # the robot sends the start of each utterance in one burst.
        if self._subscription is None:
            self._subscription = ros.shared_node().create_subscription(
                ProcessedAudioOutput,
                "/agent/process_audio_output",
                lambda msg: self._on_message(msg),
                ros.qos(reliable=False, depth=500),
            )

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
        self._on_message = lambda msg: None
        if self._holds_focus:
            # Sent once, unanswered: shutdown does not wait seconds on the focus service.
            self._release_speaker(wait=False)
