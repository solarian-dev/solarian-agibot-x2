"""The X2's raw microphones without the robot's own voice, as S16LE mono on stdout.

The voice backend runs this as a process of its own. In the robot's process,
busy with the joint states and the control loop, the capture's callbacks ran
about 8 times a second against the 33 messages the robot sends, and the rest
was lost. Here nothing else competes, and the pipe holds about 2 s of sound
for the backend to read at whatever pace it gets.

Runs until stdin closes, which happens when the backend stops or dies.
Lines on stderr that start with ``WARNING:`` are for the backend's log.
"""

from __future__ import annotations

import json
import os
import sys

from solarian_agibot_x2.voice import (
    APM_FRAME,
    CAPTURE_DEPTH,
    CAPTURE_LATE_S,
    CAPTURE_WARN_EVERY_S,
    EchoCanceller,
    X2VoiceOptions,
    localvqe_canceller,
    webrtc_canceller,
    webrtc_cleanup,
)


def warn(text: str) -> None:
    print(f"WARNING:{text}", file=sys.stderr, flush=True)


def main() -> None:
    # The pipe gets the sound and nothing else: LocalVQE and Fast DDS print
    # to file descriptor 1, and one odd byte shifts every sample after it.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    settings = json.loads(sys.argv[1])
    options = X2VoiceOptions.model_validate(settings["options"])
    clean = None
    if not settings["cancel"]:
        cancel, frame = (lambda mic, ref: mic), APM_FRAME
    elif options.canceller == "localvqe":
        (cancel, frame), clean = localvqe_canceller(options), webrtc_cleanup(options)
    else:
        cancel, frame = webrtc_canceller(options), APM_FRAME

    def write(pcm: bytes) -> None:
        try:
            out.write(clean(pcm) if clean else pcm)
            out.flush()
        except BrokenPipeError:
            os._exit(0)

    echo = EchoCanceller(write, options.mic_channel, cancel, frame)

    from aimdk_msgs.msg import AudioCapture

    from solarian_agibot_x2 import ros

    node = ros.shared_node()
    clock = node.get_clock()
    warned_at = None

    def on_capture(msg) -> None:
        nonlocal warned_at
        now_s = clock.now().nanoseconds * 1e-9
        late_s = now_s - (msg.stamps.sec + msg.stamps.nanosec * 1e-9)
        if late_s > CAPTURE_LATE_S and (warned_at is None or now_s - warned_at > CAPTURE_WARN_EVERY_S):
            warned_at = now_s
            warn(f"The X2's microphones reached Solarian {late_s:.1f} s late; the voice hears the person that much later.")
        try:
            echo.push(msg.mic_channels, msg.ref_channels, bytes(msg.data.data))
        except (ValueError, RuntimeError) as exc:
            warn(str(exc))
            os._exit(1)

    node.create_subscription(
        AudioCapture, "/aima/hal/audio/capture", on_capture, ros.qos(reliable=False, depth=CAPTURE_DEPTH)
    )
    sys.stdin.buffer.read()
    # Not a normal exit: tearing down ROS and the audio processing at
    # interpreter exit can abort.
    os._exit(0)


if __name__ == "__main__":
    main()
