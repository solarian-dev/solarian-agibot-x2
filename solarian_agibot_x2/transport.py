"""What the bridge needs from the X2's SDK, over ROS 2 or in memory.

:class:`RclpyTransport` is the robot. :class:`FakeTransport` stands in for it
in the tests and with ``x2_transport: fake``: it accepts the same commands,
and its joints go where the active mode lets them be commanded.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

#: The motion modes the SDK documents (``SetMcAction``'s ``action_desc``).
PASSIVE = "PASSIVE_DEFAULT"
DAMPING = "DAMPING_DEFAULT"
JOINT_STAND = "JOINT_DEFAULT"
STAND = "STAND_DEFAULT"
LOCOMOTION = "LOCOMOTION_DEFAULT"
HEAD_ONLY = "HEAD_ONLY"
UPPER_BODY = "UPPERBODY_REMOTE_SPLIT"

#: The modes above. The robot reporting any other is playing something of its
#: own: ``motion_status`` is documented for the upper limbs only, so a
#: full-body motion may show nowhere but here.
MODES = {PASSIVE, DAMPING, JOINT_STAND, STAND, LOCOMOTION, HEAD_ONLY, UPPER_BODY}

#: ``SetMcAction`` result codes worth naming in a log line.
MODE_REJECTIONS = {
    2: "invalid request",
    3: "unknown mode",
    4: "the posture does not allow it",
    5: "the robot is recovering",
    6: "safety protection is on (a fall?)",
    7: "the robot is starting up",
    8: "the robot is moving",
    9: "a motion is playing",
    10: "no transition from the current mode",
    # The SDK calls it data collection; the X2 answers it during a LinkCraft dance.
    109: "a motion is playing",
}

#: ``McPlayerState`` values while a preset motion runs: about to play, playing,
#: interrupting one motion for the next.
MOTION_PLAYING = {1, 2, 3}
#: ``McMotionType`` of an animation, which moves the arms, head or waist while
#: the robot keeps its balance. The others (mimic, foundation) are full-body.
ANIMATION = 1
#: ``McActionStatus`` of a mode change that must not be interrupted.
UNINTERRUPTIBLE = 300
#: ``McBodyPoseStatus`` of unknown and of standing; the others are lying,
#: sitting, squatting and falling.
POSTURE_UNKNOWN = 0
POSTURE_STANDING = 1
#: Sitting and squatting. A dance is reported as these for seconds at a time
#: with the robot on its feet, so during one they do not mean it is down.
POSTURES_DANCED = {4, 5}
#: The mode the robot goes through by itself, for under 2 s, from the end of a
#: LinkCraft dance (``BMIMIC``) to stable stand. Seen on the robot, undocumented.
DANCE_ENDING = "BMIMIC_STEP"
#: ``McPresetMotion``: the robot's own animations, which its app and its
#: assistant play, by the id ``McMotionStatus.motion`` reports.
PRESET_MOTIONS = {
    "1001": "raise hand",
    "1002": "wave",
    "1003": "handshake",
    "1004": "flying kiss",
    "1008": "clap",
    "2001": "turn and wave",
    "3001": "bow",
    "3002": "thumbs up",
    "3003": "V sign",
}


@dataclass
class JointState:
    """One joint group's latest state: radians, rad/s, and when it arrived."""

    positions: np.ndarray
    velocities: np.ndarray
    at: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class ControlState:
    """Who holds walking and which motion mode is in effect, as the robot reports them.

    ``input_source`` is the source whose walking commands the robot obeys
    (``rc`` for its remote, ``app_proxy`` for its app, ...). It stays the
    last one that moved the robot, even once that one has gone quiet.
    ``motion`` is the id of the preset motion playing (``1002`` for a wave),
    or empty while none is. ``playing`` is whether one plays, its id known or
    not, ``motion_type`` its ``McMotionType``, ``posture`` the
    ``McBodyPoseStatus`` and ``uninterruptible`` whether the robot is in a
    change of mode that must not be cut. ``at`` is when the report arrived.
    """

    input_source: str
    mode: str
    motion: str = ""
    playing: bool = False
    motion_type: int = 0
    posture: int = POSTURE_UNKNOWN
    uninterruptible: bool = False
    at: float = field(default_factory=time.monotonic, compare=False)

    @property
    def full_body(self) -> bool:
        """Whether the robot plays a motion of its own that may move its legs."""
        return (self.playing and self.motion_type != ANIMATION) or self.mode not in MODES


class X2Transport(ABC):
    @abstractmethod
    def open(self, source: str, priority: int, timeout_ms: int) -> None:
        """Connect, and register ``source`` as an input source for walking."""

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def mode(self) -> str:
        """The motion mode now in effect, e.g. ``STAND_DEFAULT``."""

    @abstractmethod
    def set_mode(self, mode: str, source: str, attempts: int = 8) -> int:
        """Ask for a motion mode; 0 if accepted, else the SDK's rejection code.

        Unanswered, it is asked again up to ``attempts`` times in all.
        """

    @abstractmethod
    def send_upper_body(self, source: str, head: Sequence[float], arms: Sequence[float]) -> None:
        """Head (yaw, pitch) and arm (left 7, right 7) targets, in radians."""

    @abstractmethod
    def send_velocity(self, source: str, forward: float, lateral: float, angular: float) -> None:
        """Body twist for the walking controller: m/s forward and left, rad/s counter-clockwise."""

    @abstractmethod
    def arm_state(self) -> JointState | None:
        """The 14 arm joints, left first, or None before the first message."""

    @abstractmethod
    def head_state(self) -> JointState | None: ...

    @abstractmethod
    def control_state(self) -> ControlState | None:
        """The robot's latest :class:`ControlState`, or None before the first report."""


class FakeTransport(X2Transport):
    """An X2 in memory: commands are recorded, and joints follow them at once."""

    def __init__(self, mode: str = STAND):
        self.current_mode = mode
        #: Rejection code to answer a request for a mode with, by mode.
        self.refuse: dict[str, int] = {}
        self.mode_requests: list[str] = []
        self.sources: list[tuple[str, int, int]] = []
        self.upper_body: list[tuple[np.ndarray, np.ndarray]] = []
        self.velocities: list[tuple[float, float, float]] = []
        self.arms = JointState(np.zeros(14), np.zeros(14))
        self.head = JointState(np.zeros(2), np.zeros(2))
        #: Who holds walking; set it to ``rc`` to have the remote take over.
        self.input_source = ""
        #: The preset motion playing; set it to ``1002`` to have the app wave.
        self.motion = ""
        #: The rest of its reports, as :class:`ControlState` has them.
        self.motion_type = ANIMATION
        self.posture = POSTURE_STANDING
        self.uninterruptible = False
        #: Whether the reports stopped arriving.
        self.silent = False
        self.is_open = False

    def open(self, source, priority, timeout_ms) -> None:
        self.sources.append((source, priority, timeout_ms))
        self.is_open = True

    def close(self) -> None:
        self.is_open = False

    def mode(self) -> str:
        return self.current_mode

    def set_mode(self, mode, source, attempts=8) -> int:
        self.mode_requests.append(mode)
        code = self.refuse.get(mode, 0)
        if code == 0:
            self.current_mode = mode
        return code

    def send_upper_body(self, source, head, arms) -> None:
        head, arms = np.array(head, dtype=float), np.array(arms, dtype=float)
        self.upper_body.append((head, arms))
        now = time.monotonic()
        if self.current_mode == UPPER_BODY:
            self.arms = JointState(arms, np.zeros(14), now)
        if self.current_mode == HEAD_ONLY:
            self.head = JointState(head, np.zeros(2), now)

    def send_velocity(self, source, forward, lateral, angular) -> None:
        self.velocities.append((forward, lateral, angular))

    def arm_state(self) -> JointState | None:
        return JointState(self.arms.positions.copy(), self.arms.velocities.copy(), time.monotonic())

    def head_state(self) -> JointState | None:
        return JointState(self.head.positions.copy(), self.head.velocities.copy(), time.monotonic())

    def control_state(self) -> ControlState | None:
        return ControlState(
            self.input_source, self.current_mode, self.motion, playing=bool(self.motion),
            motion_type=self.motion_type if self.motion else 0, posture=self.posture,
            uninterruptible=self.uninterruptible, at=-math.inf if self.silent else time.monotonic(),
        )


class RclpyTransport(X2Transport):
    """The X2's motion controller, through ``aimdk_msgs`` topics and services."""

    def __init__(self):
        self._lock = threading.Lock()
        self._arms: JointState | None = None
        self._head: JointState | None = None
        self._control: ControlState | None = None
        self._node = None

    def open(self, source, priority, timeout_ms) -> None:
        from aimdk_msgs.msg import JointStateArray, McCommonState, McLocomotionVelocity, UpperBodyCommandArray
        from aimdk_msgs.srv import GetMcAction, SetMcAction, SetMcInputSource

        from solarian_agibot_x2 import ros

        # Kept once made, across reopens: see ros.shared_node.
        if self._node is None:
            node = ros.shared_node()
            self._node = node
            command = ros.qos(reliable=False)
            state = ros.qos(reliable=False, transient_local=True)
            self._upper_body = node.create_publisher(UpperBodyCommandArray, "/mc/upper_body_command", command)
            self._velocity = node.create_publisher(McLocomotionVelocity, "/aima/mc/locomotion/velocity", command)
            for message, topic, on_message in (
                (JointStateArray, "/aima/hal/joint/arm/state", self._on_arm_state),
                (JointStateArray, "/aima/hal/joint/head/state", self._on_head_state),
                (McCommonState, "/aima/mc/common/state", self._on_common_state),
            ):
                node.create_subscription(message, topic, on_message, state)
            self._get_mode = node.create_client(GetMcAction, "/aimdk_5Fmsgs/srv/GetMcAction")
            self._set_mode = node.create_client(SetMcAction, "/aimdk_5Fmsgs/srv/SetMcAction")
            self._input_source = node.create_client(SetMcInputSource, "/aimdk_5Fmsgs/srv/SetMcInputSource")
        self._register_input_source(source, priority, timeout_ms)

    def _register_input_source(self, source: str, priority: int, timeout_ms: int) -> None:
        """ADD the source, or ENABLE it if an earlier run already added it."""
        from aimdk_msgs.msg import McInputAction
        from aimdk_msgs.srv import SetMcInputSource

        from solarian_agibot_x2 import ros

        for action in (McInputAction.INPUTACTION_ADD, McInputAction.INPUTACTION_ENABLE):
            request = SetMcInputSource.Request()
            request.action.value = action
            request.input_source.name = source
            request.input_source.priority = priority
            request.input_source.timeout = timeout_ms
            response = ros.call(self._input_source, request, request.request.header)
            if response.response.header.code == 0:
                return
        raise ConnectionError(f"the X2 would not register the input source '{source}' for walking")

    def close(self) -> None:
        """Nothing to release: the topics and services stay open with the process's node."""

    def mode(self) -> str:
        from aimdk_msgs.srv import GetMcAction

        from solarian_agibot_x2 import ros

        request = GetMcAction.Request()
        return ros.call(self._get_mode, request, request.request.header).info.action_desc

    def set_mode(self, mode, source, attempts=8) -> int:
        from aimdk_msgs.msg import McActionCommand
        from aimdk_msgs.srv import SetMcAction

        from solarian_agibot_x2 import ros

        request = SetMcAction.Request()
        request.source = source
        request.command = McActionCommand()
        request.command.action_desc = mode
        return int(ros.call(self._set_mode, request, request.header, attempts=attempts).response.header.code)

    def send_upper_body(self, source, head, arms) -> None:
        from aimdk_msgs.msg import UpperBodyCommandArray

        msg = UpperBodyCommandArray()
        # Stamp 0: the motion controller stamps it on arrival. It discards a
        # command stamped more than 200 ms from its own clock, on PC1, and
        # nothing keeps PC2's that close.
        msg.source = source
        # The motion controller drops a command with no hand sub-mode, arms
        # included. Claw at 0 is a no-op on an X2 without hands; with claws
        # fitted it would hold them at 0.
        msg.hand_sub_mode = UpperBodyCommandArray.HAND_CLAW_OPEN_CLOSE
        msg.hand_pos = [0.0, 0.0]
        msg.head_pos = [float(v) for v in head]
        msg.arm_pos = [float(v) for v in arms]
        self._upper_body.publish(msg)

    def send_velocity(self, source, forward, lateral, angular) -> None:
        from aimdk_msgs.msg import McLocomotionVelocity

        from solarian_agibot_x2 import ros

        msg = McLocomotionVelocity()
        msg.header.stamp = ros.now_msg()
        msg.source = source
        msg.forward_velocity = float(forward)
        msg.lateral_velocity = float(lateral)
        msg.angular_velocity = float(angular)
        self._velocity.publish(msg)

    def _on_arm_state(self, msg) -> None:
        state = _joint_state(msg)
        with self._lock:
            self._arms = state

    def _on_head_state(self, msg) -> None:
        state = _joint_state(msg)
        with self._lock:
            self._head = state

    def _on_common_state(self, msg) -> None:
        motion = msg.motion_status
        playing = motion.player_state.value in MOTION_PLAYING
        # The two the SDK on the robot may lack, being older than the docs they
        # come from: an error here would end the thread every report arrives on.
        motion_type, posture = getattr(motion, "type", None), getattr(msg, "body_status", None)
        state = ControlState(
            msg.input_source.name, msg.action_info.action_desc, motion.motion if playing else "", playing=playing,
            motion_type=0 if motion_type is None else motion_type.value,
            posture=POSTURE_UNKNOWN if posture is None else posture.value,
            uninterruptible=msg.action_info.status.value == UNINTERRUPTIBLE,
        )
        with self._lock:
            self._control = state

    def arm_state(self) -> JointState | None:
        with self._lock:
            return self._arms

    def head_state(self) -> JointState | None:
        with self._lock:
            return self._head

    def control_state(self) -> ControlState | None:
        with self._lock:
            return self._control


def _joint_state(msg) -> JointState:
    return JointState(
        np.array([joint.position for joint in msg.joints]),
        np.array([joint.velocity for joint in msg.joints]),
    )


def make_transport(name: str) -> X2Transport:
    if name == "ros2":
        return RclpyTransport()
    if name == "fake":
        return FakeTransport()
    raise ValueError(f"X2: no transport '{name}'; use 'ros2' on the robot or 'fake' without one")
