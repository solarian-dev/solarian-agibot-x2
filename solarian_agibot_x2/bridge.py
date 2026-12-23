"""The robot process's one link to the X2's motion controller.

The X2 takes both arms and the head in one message, and the modules that
command them are separate. So every X2 bus in the robot process attaches to
one bridge, which:

- publishes the arms' and head's targets together at 50 Hz, low-passed and
  rate-limited behind each module's own limits, starting from where the
  joints are;
- streams the walking twist while there is one, and zeros for a second after,
  so the controller hears the stop;
- keeps the robot in the motion mode the commands need. The head only takes
  commands in ``HEAD_ONLY`` and the arms only in ``UPPERBODY_REMOTE_SPLIT``,
  and walking asks for stable stand, which the robot turns into
  ``LOCOMOTION_DEFAULT`` and back by itself. A group asks for its mode when its
  module gives it a new target, not while it holds an old one, so an arm
  left raised before a walk does not pull the robot back out of walking;
- reports the base's pose by integrating the twist it sent, since the SDK
  publishes no odometry for the walking controller;
- keeps the robot in Solarian mode or app mode. In Solarian mode the app's
  walking is no takeover: Solarian's input source outranks the app's while
  it walks, and the app cannot walk the robot in an arm or head mode (it
  still can while Solarian leaves it idle in stable stand). The app still
  changes the mode (stand, sit, lie down), which the X2 does not arbitrate.
  :meth:`X2Bridge.hand_over` enters app mode: the bridge leaves the robot in
  stable stand for the app and commands nothing until it has stood still
  there for ``HANDBACK_IDLE_S`` or :meth:`X2Bridge.resume`.
- yields to a person otherwise. When the remote (or another source but the
  app) takes walking, or the mode changes outside Solarian, the bridge stops
  commanding the arms, head and base and stops switching modes (but for
  stable stand, when the remote takes walking in an arm or head mode it
  cannot walk in), until :meth:`X2Bridge.resume`, until the robot has stood
  still in stable stand for ``HANDBACK_IDLE_S``, or until a person puts the
  robot in stable stand, which hands it back: that is how it is stood up
  after a boot or damping. Mode switches are not arbitrated: without this,
  the next gesture would switch the mode back under the operator.
- yields to the robot's own animations. While a preset motion the app or
  Agibot's assistant started plays (a wave, a handshake), the bridge
  commands nothing and asks for no mode, and takes the robot back when it
  ends. A wave from the app while arm targets streamed has left the robot
  refusing every mode change until a power cycle.
- stops the robot when told to (:meth:`X2Bridge.stop_motion`), whoever moves
  it: it drops Solarian's own movements, asks for stable stand, and then
  commands nothing until :meth:`X2Bridge.resume` or :meth:`X2Bridge.hand_over`.
  Stable stand is the only mode it asks for: damping and zero torque would
  drop the robot.

The modules therefore run as threads of the robot process; a second process
attaching to the robot is refused.
"""

from __future__ import annotations

import concurrent.futures
import logging
import math
import os
import threading
import time

import numpy as np

from solarian_agibot.bridge import slow_down
from solarian_agibot.operator import (
    STOP_FULL_BODY,
    STOP_NOT_UPRIGHT,
    STOP_REFUSED,
    STOP_UNCONFIRMED,
    STOPPED,
    StopOutcome,
)
from solarian_agibot_x2.transport import (
    DAMPING,
    HEAD_ONLY,
    JOINT_STAND,
    LOCOMOTION,
    MODE_REJECTIONS,
    PASSIVE,
    DANCE_ENDING,
    POSTURE_STANDING,
    POSTURE_UNKNOWN,
    POSTURES_DANCED,
    PRESET_MOTIONS,
    STAND,
    UPPER_BODY,
    ControlState,
    JointState,
    X2Transport,
    make_transport,
)

logger = logging.getLogger(__name__)

#: Actuator ids. 0-13 index the SDK's arm array (left first), 14-15 its head
#: array, and 16-18 are the base's x, y and yaw.
GROUP_IDS = {
    "left_arm": range(0, 7),
    "right_arm": range(7, 14),
    "head": range(14, 16),
}
BASE_IDS = range(16, 19)

#: Agibot asks third-party input sources for an ``sdk_`` prefix. Priority 65
#: sits over the app (60) and under the remote (80), so the remote takes
#: walking from Solarian at any time and the app only once Solarian's last
#: non-zero twist is ``SOURCE_TIMEOUT_MS`` old. 70 is Agibot's, for VR.
SOURCE = "sdk_solarian"
SOURCE_PRIORITY = 65
SOURCE_TIMEOUT_MS = 1000
#: The Agibot Go app's input source.
APP = "app_proxy"
PERIOD_S = 0.02
#: rad/s a published target may move, whatever the modules ask.
MAX_JOINT_SPEED = 2.0
#: s, the time constant of the low-pass on published targets.
SMOOTHING_S = 0.04
#: rad a target must change by for its group to ask for its mode.
MOVE_RAD = 1e-4
#: s since the arms last moved during which they keep the robot in
#: upper-body mode against the head asking for head-only.
ARMS_BUSY_S = 5.0
#: s a twist lasts without a new one. The SDK zeroes its own after 0.2 s.
TWIST_TIMEOUT_S = 0.3
#: s zeros keep streaming after the twist stops.
STOP_STREAM_S = 1.0
#: s the robot stands still in stable stand, after a person took it, before
#: Solarian takes it back: their walk is over.
HANDBACK_IDLE_S = 60.0
#: m/s (forward and sideways, each) and rad/s the X2 steps for; it shifts its
#: weight for less but does not move.
MIN_STEP_TWIST = np.array([0.2, 0.2, 0.1])
#: s the X2 keeps walking after the last velocity command before it goes back
#: to stable stand by itself.
WALK_SETTLE_S = 2.0
#: s a joint state may age before a read fails.
STATE_MAX_AGE_S = 0.5
#: s between requests for the same mode, and between reads of the mode.
MODE_RETRY_S = 2.0
MODE_READ_S = 1.0
#: How many times a stop asks for stable stand, and s between them. Few: a
#: robot that keeps refusing needs a person, not more requests.
STOP_ASKS = 3
STOP_RETRY_S = 1.0
#: s the robot is seen standing with nothing playing before a stop is said to
#: be done, and s after which it is given up on. A walk of Solarian's own takes
#: up to 0.6 s to brake and WALK_SETTLE_S to reach stable stand.
STOP_STEADY_S = 0.5
STOP_CONFIRM_S = 8.0
#: s a report of the robot's (10 Hz) may age before a stop is not judged on it.
REPORT_MAX_AGE_S = 0.5
#: SetMcAction's "a motion is playing". Refused this many times in a row, with
#: no mode change between, the robot is locked: an animation that never ends
#: holds the motion controller until a power cycle.
MOTION_BUSY = 9
LOCKED_AFTER = 3
#: The modes the bridge switches between on its own. From any other (lying,
#: hanging, damping, position stand) a person stands the robot up first.
AUTO_MODES = {STAND, LOCOMOTION, UPPER_BODY, HEAD_ONLY}
WALKING_MODES = {STAND, LOCOMOTION}
#: Agibot's docs say motion control keeps walking in upper-body mode; until
#: that is seen in their sim, walking asks for stable stand.
WALKS_IN_UPPER_BODY_MODE = False

_SERVED_BY = {"left_arm": UPPER_BODY, "right_arm": UPPER_BODY, "head": HEAD_ONLY}
_LOCK_PATH = "/tmp/solarian-x2-bridge.lock"


class X2Bridge:
    def __init__(self, transport: X2Transport):
        self.transport = transport
        self._lock = threading.Lock()
        #: The motion mode in effect, as last read from the robot.
        self.mode = ""
        self._mode_read_at = -math.inf
        self._mode_asked: dict[str, float] = {}
        #: Consecutive "a motion is playing" refusals since the mode last changed.
        self._busy_refusals = 0
        self._mode_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="x2-mode")
        #: The mode switch or mode read under way, if any.
        self.pending_mode_switch: concurrent.futures.Future | None = None
        #: rad, by group: where its module wants it, and what was last
        #: published for it (None until it is published).
        self._targets: dict[str, np.ndarray | None] = dict.fromkeys(GROUP_IDS)
        self._sent: dict[str, np.ndarray | None] = dict.fromkeys(GROUP_IDS)
        #: Groups whose module holds them; a released group is not commanded.
        self._held: set[str] = set()
        #: Groups given a new target that their mode has not yet served.
        self._moved: set[str] = set()
        #: Moves and twists are stamped on the cycle's clock, at the next step.
        self._moved_now: set[str] = set()
        self._moved_at: dict[str, float] = dict.fromkeys(GROUP_IDS, -math.inf)
        self._twist = np.zeros(3)
        self._twist_now = False
        self._twist_at = -math.inf
        self._streaming_until = -math.inf
        #: The base's x, y (m) and yaw (rad), integrated from the twist sent.
        self.odometry = np.zeros(3)
        self._stepped_at: float | None = None
        self._warned_at: dict[str, float] = {}
        #: Who has the robot instead of Solarian: an input source (``rc``,
        #: ...), ``mode`` for a mode change, ``motion`` for a preset motion,
        #: ``hand_over`` for app mode, or ``stopped`` after :meth:`stop_motion`.
        self.operator: str | None = None
        #: The input source and mode last seen in the robot's state, and the
        #: modes this bridge asked for that the robot has not yet shown.
        self._seen: ControlState | None = None
        self._own_modes: set[str] = set()
        #: Since when the robot has stood in stable stand while a person has it.
        self._idle_since: float | None = None
        #: How the last stop ended; None while it is under way.
        self.stop_outcome: StopOutcome | None = None
        self._stop_full_body = False
        #: Cycle time the stop started, None until its first cycle.
        self._stopped_at: float | None = None
        self._stop_ask_at = -math.inf
        self._stop_asks = 0
        self._stop_code = 0
        self._steady_since: float | None = None
        #: rad, by group and index: what its module wanted when the robot was
        #: stopped, or asked since. It may go on writing it, which after a
        #: resume is not a request to go back there.
        self._dropped: dict[str, dict[int, float]] = {group: {} for group in GROUP_IDS}
        # Its own thread: a mode change waiting for its answer must not hold up a stop.
        self._stop_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="x2-stop")
        #: The stop's request for stable stand under way, if any.
        self.pending_stop: concurrent.futures.Future | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---- lifecycle -----------------------------------------------------------
    def open(self, run: bool = True) -> None:
        """Connect; with ``run``, start publishing at 50 Hz on a thread of its own."""
        self.transport.open(SOURCE, SOURCE_PRIORITY, SOURCE_TIMEOUT_MS)
        self.mode = self.transport.mode()
        logger.info("X2 connected, in %s", self.mode)
        if run:
            self._thread = threading.Thread(target=self._run, name="x2-bridge", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._streaming_until > -math.inf:
            self.transport.send_velocity(SOURCE, 0.0, 0.0, 0.0)
        self._mode_pool.shutdown(wait=True)
        self._stop_pool.shutdown(wait=True)
        self.transport.close()

    def _run(self) -> None:
        next_at = time.monotonic()
        while not self._stop.is_set():
            try:
                self.step(time.monotonic())
            except Exception:  # noqa: BLE001 - one bad cycle must not end the stream
                logger.exception("X2 bridge cycle failed")
            next_at += PERIOD_S
            self._stop.wait(max(0.0, next_at - time.monotonic()))

    # ---- what the buses call ------------------------------------------------
    def hold(self, group: str) -> None:
        """Take ``group`` under command, from where it stands."""
        with self._lock:
            self._held.add(group)

    def release(self, group: str) -> None:
        """Stop commanding ``group``; the motion controller keeps it."""
        with self._lock:
            self._held.discard(group)
            self._targets[group] = None
            self._sent[group] = None
            self._moved.discard(group)

    def set_targets(self, group: str, targets: dict[int, float]) -> None:
        """Joint targets in radians, by index within the group."""
        measured = self.positions(group)
        with self._lock:
            dropped = self._dropped[group]
            if self.operator == STOPPED:
                dropped.update(targets)
                return
            if dropped:
                if all(abs(value - dropped.get(index, math.inf)) <= MOVE_RAD for index, value in targets.items()):
                    return
                dropped.clear()
            current = measured if self._targets[group] is None else self._targets[group]
            new = current.copy()
            for index, value in targets.items():
                new[index] = value
            if np.max(np.abs(new - current)) > MOVE_RAD:
                self._moved.add(group)
                self._moved_now.add(group)
            self._targets[group] = new

    def set_twist(self, forward: float, lateral: float, angular: float) -> None:
        with self._lock:
            if self.operator == STOPPED:
                return
            self._twist = np.array([forward, lateral, angular], dtype=float)
            self._twist_now = True

    def hand_over(self) -> None:
        """Enter app mode: leave the robot to its app (and remote), in stable stand."""
        with self._lock:
            if self.operator == STOPPED:
                self.operator = None
            self._yield_to("hand_over", "app mode, the app drives the robot")

    def stop_motion(self, full_body: bool = False) -> None:
        """Stop the robot, whoever moves it, and keep it standing until :meth:`resume` or :meth:`hand_over`.

        :attr:`stop_outcome` says how it ended. ``full_body`` also asks for
        stable stand during a full-body motion, which Agibot does not say
        ends standing; without it such a motion plays to its end. Someone at
        the remote or app can still walk the robot afterwards.
        """
        with self._lock:
            logger.warning("X2: told to stop (%s had it); it stays still until resumed or handed over", self.operator or "Solarian")
            for group, target in self._targets.items():
                if target is not None:
                    self._dropped[group] = dict(enumerate(target))
                self._targets[group] = None
                self._sent[group] = None
            self.operator = STOPPED
            self.stop_outcome = None
            self._stop_full_body = full_body
            self._stopped_at = None

    def resume(self) -> None:
        """Command the robot again after a person took it over.

        Each group waits for its module's next target, from where it stands.
        """
        with self._lock:
            self._take_back("resumed")

    def positions(self, group: str) -> np.ndarray:
        return self._state(group).positions[list(self._slice(group))]

    def velocities(self, group: str) -> np.ndarray:
        return self._state(group).velocities[list(self._slice(group))]

    def _state(self, group: str) -> JointState:
        state = self.transport.head_state() if group == "head" else self.transport.arm_state()
        if state is None:
            raise ConnectionError(f"no joint state from the X2's {group} yet")
        age = time.monotonic() - state.at
        if age > STATE_MAX_AGE_S:
            raise ConnectionError(f"the X2's {group} joint state is {age:.1f} s old")
        return state

    @staticmethod
    def _slice(group: str) -> range:
        return range(0, 2) if group == "head" else GROUP_IDS[group]

    # ---- the cycle ----------------------------------------------------------
    def step(self, now: float) -> None:
        """One cycle: keep the mode, publish the upper body and the twist."""
        dt = 0.0 if self._stepped_at is None else min(now - self._stepped_at, 2 * PERIOD_S)
        self._stepped_at = now
        arms, head = self.transport.arm_state(), self.transport.head_state()
        control = self.transport.control_state()
        with self._lock:
            if control is not None:
                if control != self._seen:
                    logger.info(
                        "X2 reports %s: %s; motion %r type %d, posture %d, uninterruptible %s, walking input %r",
                        control.mode,
                        "a full-body motion" if control.full_body else "an arm motion" if control.playing else "no motion",
                        control.motion, control.motion_type, control.posture, control.uninterruptible,
                        control.input_source,
                    )
                self._watch(control, now)
                # The robot's own report, every cycle: a switch's reply comes
                # before the mode has changed, and nothing reads the mode again
                # while a group still waits for it.
                if control.mode and control.mode != self.mode:
                    self._mode_changed(control.mode, now)
            playing = control is not None and bool(control.motion)
            if self.operator in (None, STOPPED) or self.mode != STAND or playing:
                self._idle_since = None
            elif self._idle_since is None:
                self._idle_since = now
            elif now - self._idle_since >= HANDBACK_IDLE_S:
                self._take_back(f"stood still {HANDBACK_IDLE_S:.0f} s after {self.operator} had it")
            for group in self._moved_now:
                self._moved_at[group] = now
            self._moved_now.clear()
            if self._twist_now:
                self._twist_at, self._twist_now = now, False
            if self.operator == STOPPED:
                if now - self._twist_at > TWIST_TIMEOUT_S:
                    self._twist = np.zeros(3)
                self._twist = slow_down(self._twist, dt)
                self._twist_at = now
                self._moved.clear()
            elif self.operator is not None:
                self._twist = np.zeros(3)
                self._moved.clear()
                self._streaming_until = -math.inf
            twist = self._twist if now - self._twist_at <= TWIST_TIMEOUT_S else np.zeros(3)
            walking = bool(np.any(twist))
            if self.operator is None:
                wanted = self._wanted_mode(now, walking)
            elif self.operator == STOPPED:
                wanted = None
                if self.stop_outcome is None:
                    self._judge_stop(control, now)
            elif playing:
                # It refuses every mode while it plays, and those refusals
                # would be taken for the robot locking.
                wanted = None
            elif self.operator != "mode" and self.mode in _SERVED_BY.values():
                # The app in app mode, or a remote that took walking, cannot
                # walk the robot in the arm or head mode Solarian left it in.
                # Stable stand is a mode of Solarian's asking, so its arrival
                # hands nothing back.
                wanted = STAND
            else:
                wanted = None
            upper_body = None if self.operator is not None else self._upper_body(arms, head, dt)
            if walking:
                self._streaming_until = now + STOP_STREAM_S
            stream = now <= self._streaming_until
            if stream and not self._walks_in(self.mode):
                twist = np.zeros(3)
            if stream:
                # What the robot does not step for is not walked, so the
                # odometry integrated from the twist leaves it out. The
                # margin keeps a twist at the minimum, rounded, steppable.
                twist = np.where(np.abs(twist) >= MIN_STEP_TWIST - 1e-3, twist, 0.0)
                self._integrate(twist, dt)
        pending = self.pending_mode_switch
        idle = pending is None or pending.done()
        if wanted is not None:
            self._request_mode(wanted, now)
        elif now - self._mode_read_at > MODE_READ_S and idle:
            self._mode_read_at = now
            self.pending_mode_switch = self._mode_pool.submit(self._read_mode)
        if upper_body is not None:
            self.transport.send_upper_body(SOURCE, *upper_body)
        if stream:
            self.transport.send_velocity(SOURCE, *twist)

    def _watch(self, control: ControlState, now: float) -> None:
        """Yield when a source but Solarian's and the app's takes walking,
        the mode changes outside Solarian or a preset motion plays, and take
        the robot back when a person puts it in stable stand (outside app
        mode) or the motion ends."""
        seen, self._seen = self._seen, control
        if control.motion:
            if self.operator is None:
                logger.warning(
                    "X2: it plays its %s animation; Solarian leaves the robot alone until it ends.",
                    PRESET_MOTIONS.get(control.motion, f"motion {control.motion}"),
                )
                self.operator = "motion"
            return
        if self.operator == "motion":
            self._take_back("its animation ended")
        if seen is None:
            return
        if control.input_source != seen.input_source and control.input_source not in ("", SOURCE, APP):
            self._yield_to(control.input_source, f"{control.input_source} took walking")
        elif control.mode and control.mode != seen.mode:
            if control.mode in self._own_modes:
                self._own_modes.discard(control.mode)
            elif control.mode == LOCOMOTION and seen.mode == STAND and (
                now <= self._streaming_until or control.input_source == APP
            ):
                # The robot's own switch: since SDK v0.8 stable stand starts
                # walking by itself on a twist. The input source may still name
                # a remote that went quiet, so only Solarian's twist explains
                # it, or the app's, which is not a takeover.
                pass
            elif control.mode == STAND:
                # From walking it is the robot's own, 2 s after the stick
                # goes quiet: the person may walk it again. App mode ends
                # only when the robot stands still or is resumed.
                if seen.mode != LOCOMOTION and self.operator not in ("hand_over", STOPPED):
                    self._take_back(f"put in {STAND}")
            else:
                self._yield_to("mode", f"the mode changed to {control.mode} outside Solarian")

    def _judge_stop(self, control: ControlState | None, now: float) -> None:
        """One cycle of a stop: ask for stable stand if that is safe, and settle its outcome. Call under ``_lock``."""
        if self._stopped_at is None:
            self._stopped_at = now
            self._stop_asks, self._stop_code, self._steady_since = 0, 0, None
            # Solarian's own walk brakes and ends in stable stand by itself;
            # asking for it sooner would cut the last step short.
            own_walk = now <= self._streaming_until
            self._stop_ask_at = now + (WALK_SETTLE_S + STOP_RETRY_S if own_walk else 0.0)
        late = now - self._stopped_at > STOP_CONFIRM_S
        if control is None or time.monotonic() - control.at > REPORT_MAX_AGE_S:
            # Not asked blind: the robot may be on the floor.
            self._steady_since = None
            if late:
                self._end_stop(STOP_UNCONFIRMED)
            return
        full_body = control.full_body
        on_its_feet = {POSTURE_STANDING, POSTURE_UNKNOWN} | (POSTURES_DANCED if full_body else set())
        if control.posture not in on_its_feet or control.mode in (PASSIVE, DAMPING):
            self._end_stop(STOP_NOT_UPRIGHT)
            return
        ending = control.mode == DANCE_ENDING
        if full_body and not ending and not self._stop_full_body:
            self._end_stop(STOP_FULL_BODY)
            return
        busy = control.playing or full_body or control.uninterruptible
        if control.posture == POSTURE_STANDING and control.mode in (STAND, JOINT_STAND) and not busy:
            if self._steady_since is None:
                self._steady_since = now
            elif now - self._steady_since >= STOP_STEADY_S:
                logger.info("X2: stopped, standing in %s", control.mode)
                self.stop_outcome = StopOutcome(standing=True)
            return
        self._steady_since = None
        if late:
            self._end_stop(STOP_REFUSED if self._stop_code else STOP_UNCONFIRMED)
            return
        if control.uninterruptible or ending:
            return
        if control.posture != POSTURE_STANDING and (full_body or control.mode not in AUTO_MODES):
            # It may be hanging from its frame, or off balance mid-motion.
            return
        asking = self.pending_stop is not None and not self.pending_stop.done()
        if asking or self._stop_asks >= STOP_ASKS or now < self._stop_ask_at:
            return
        self._stop_asks += 1
        self._stop_ask_at = now + STOP_RETRY_S
        self.pending_stop = self._stop_pool.submit(self._ask_to_stand)

    def _end_stop(self, reason: str) -> None:
        logger.warning("X2: not seen standing still after the stop: %s", reason)
        self.stop_outcome = StopOutcome(standing=False, reason=reason)

    def _ask_to_stand(self) -> None:
        # Two attempts, not eight: one re-sent for seconds could land after
        # the robot stopped being upright.
        logger.info("X2: asking for %s to stop it", STAND)
        try:
            code = self._ask_mode(STAND, attempts=2)
        except Exception as exc:  # noqa: BLE001 - the stop asks again, and says so if it never gets through
            logger.warning("X2: no answer to the stop's request for %s: %s", STAND, exc)
            return
        self._stop_code = code
        if code:
            logger.warning(
                "X2 refused %s for a stop: %s (code %d)", STAND, MODE_REJECTIONS.get(code, "see the SDK docs"), code
            )
        else:
            logger.info("X2 accepted %s for a stop", STAND)

    def _yield_to(self, operator: str, why: str) -> None:
        if self.operator is not None:
            return
        until = "" if operator == "hand_over" else f"a person puts it in {STAND}, "
        logger.warning(
            "X2: %s; Solarian stops moving the robot until %sit stands still in %s for %.0f s, "
            "or it is resumed (`t` in agibot-ti).",
            why, until, STAND, HANDBACK_IDLE_S,
        )
        self.operator = operator

    def _take_back(self, why: str) -> None:
        """Command the robot again, each group from where it stands. Call under ``_lock``."""
        if self.operator is None:
            return
        logger.info("X2: %s; Solarian has the robot again", why)
        self.operator = None
        for group in GROUP_IDS:
            self._targets[group] = None
            self._sent[group] = None

    def _walks_in(self, mode: str) -> bool:
        return mode in WALKING_MODES or (mode == UPPER_BODY and WALKS_IN_UPPER_BODY_MODE)

    def _wanted_mode(self, now: float, walking: bool) -> str | None:
        mode = self.mode
        if mode not in AUTO_MODES:
            if walking or self._moved:
                self._warn("mode", f"The X2 is in {mode}; stand it up with its remote or app before Solarian moves it.")
            return None
        if walking:
            return None if self._walks_in(mode) else STAND
        if mode == LOCOMOTION and (
            now <= self._streaming_until + WALK_SETTLE_S or (self._seen is not None and self._seen.input_source == APP)
        ):
            # Still stepping after Solarian's walk, or the app walks it: the
            # robot goes back to stable stand by itself, and refuses the arm
            # and head modes until then (code 8); asking for stand would cut
            # the last step short.
            return None
        arms_moved = bool(self._moved & {"left_arm", "right_arm"})
        if arms_moved and mode != UPPER_BODY:
            return UPPER_BODY
        if "head" in self._moved and mode != HEAD_ONLY:
            arms_busy = now - max(self._moved_at["left_arm"], self._moved_at["right_arm"]) < ARMS_BUSY_S
            if mode == UPPER_BODY and arms_busy:
                self._warn("head", "The X2 takes no head commands while its arms are under command; the head waits.")
                return None
            return HEAD_ONLY
        return None

    def _upper_body(
        self, arms: JointState | None, head: JointState | None, dt: float,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """The head and arm targets to publish, or None when no group is under command."""
        if arms is None or head is None:
            return None
        out = {"head": head.positions[:2].copy(), "arms": arms.positions[:14].copy()}
        commanded = False
        for group, indices in GROUP_IDS.items():
            target = self._targets[group]
            if _SERVED_BY[group] != self.mode or group not in self._held or target is None:
                self._sent[group] = None
                continue
            self._moved.discard(group)
            measured = head.positions[:2] if group == "head" else arms.positions[list(indices)]
            sent = measured if self._sent[group] is None else self._sent[group]
            step = (target - sent) * (dt / (SMOOTHING_S + dt) if dt else 0.0)
            limit = MAX_JOINT_SPEED * dt
            sent = sent + np.clip(step, -limit, limit)
            self._sent[group] = sent
            if group == "head":
                out["head"] = sent
            else:
                out["arms"][list(indices)] = sent
            commanded = True
        return (out["head"], out["arms"]) if commanded else None

    def _integrate(self, twist: np.ndarray, dt: float) -> None:
        x, y, yaw = self.odometry
        forward, lateral, angular = twist
        c, s = math.cos(yaw), math.sin(yaw)
        self.odometry = np.array([
            x + (c * forward - s * lateral) * dt,
            y + (s * forward + c * lateral) * dt,
            yaw + angular * dt,
        ])

    # ---- mode -----------------------------------------------------------------
    def _request_mode(self, mode: str, now: float) -> None:
        pending = self.pending_mode_switch
        if pending is not None and not pending.done():
            return
        if now - self._mode_asked.get(mode, -math.inf) < MODE_RETRY_S:
            return
        self._mode_asked[mode] = now
        self.pending_mode_switch = self._mode_pool.submit(self._switch_mode, mode)

    def _switch_mode(self, mode: str) -> None:
        current = self.mode
        locked = self._busy_refusals >= LOCKED_AFTER
        if not locked:
            logger.info("X2: %s -> %s", current, mode)
        code = self._ask_mode(mode)
        # A mode with no path from the current one may have one from stable stand.
        if code == 10 and current != STAND and self._ask_mode(STAND) == 0:
            code = self._ask_mode(mode)
        self._busy_refusals = self._busy_refusals + 1 if code == MOTION_BUSY else 0
        if self._busy_refusals == LOCKED_AFTER:
            logger.error(
                "The X2 refuses every mode change (\"a motion is playing\"), so the %s stays as it is: "
                "the robot is locked, which waking Agibot's assistant outside stable stand does. "
                "Stop Solarian, power cycle the robot, stand it up and say the wake word, then start Solarian.",
                "head" if current == UPPER_BODY else "arms" if current == HEAD_ONLY else "upper body",
            )
        elif code and not locked:
            logger.warning("X2 refused %s: %s (code %d)", mode, MODE_REJECTIONS.get(code, "see the SDK docs"), code)
        self._read_mode()

    def _ask_mode(self, mode: str, attempts: int = 8) -> int:
        """Request ``mode``, marked as Solarian's so its arrival is not taken for a person's."""
        with self._lock:
            self._own_modes.add(mode)
        code = self.transport.set_mode(mode, SOURCE, attempts=attempts)
        if code:
            with self._lock:
                self._own_modes.discard(mode)
        return code

    def _read_mode(self) -> None:
        mode = self.transport.mode()
        with self._lock:
            if mode != self.mode:
                self._mode_changed(mode, time.monotonic())

    def _mode_changed(self, mode: str, now: float) -> None:
        asked = self._mode_asked.get(mode)
        if asked is not None and now - asked < 10.0:
            logger.info("X2 now in %s, %.2f s after Solarian asked", mode, now - asked)
        else:
            logger.info("X2 now in %s", mode)
        self.mode = mode
        self._busy_refusals = 0

    def _warn(self, key: str, message: str) -> None:
        now = time.monotonic()
        if now - self._warned_at.get(key, -math.inf) > 10.0:
            self._warned_at[key] = now
            logger.warning(message)


_registry_lock = threading.Lock()
_bridges: dict[str, tuple[X2Bridge, int]] = {}
_process_lock_fd: int | None = None


def attach(transport_name: str) -> X2Bridge:
    """This process's bridge over ``transport_name``, opened on first use."""
    global _process_lock_fd
    with _registry_lock:
        if transport_name in _bridges:
            bridge, users = _bridges[transport_name]
            _bridges[transport_name] = (bridge, users + 1)
            return bridge
        if transport_name == "ros2":
            _process_lock_fd = _lock_robot()
        bridge = X2Bridge(make_transport(transport_name))
        try:
            bridge.open()
        except Exception:
            _unlock_robot()
            raise
        _bridges[transport_name] = (bridge, 1)
        return bridge


def detach(transport_name: str) -> None:
    with _registry_lock:
        bridge, users = _bridges[transport_name]
        if users > 1:
            _bridges[transport_name] = (bridge, users - 1)
            return
        del _bridges[transport_name]
        bridge.close()
        if transport_name == "ros2":
            _unlock_robot()


def _lock_robot() -> int:
    import fcntl

    fd = os.open(_LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise RuntimeError(
            "Another process already commands the X2. Its arms and head share one "
            "command, so the X2 modules run as threads of the robot process: remove "
            "any `execution: process` from their conf/modules/*.yaml, and stop any "
            "other Solarian robot running on this computer."
        ) from None
    return fd


def _unlock_robot() -> None:
    global _process_lock_fd
    if _process_lock_fd is not None:
        os.close(_process_lock_fd)
        _process_lock_fd = None
