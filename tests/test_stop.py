"""X2Bridge.stop_motion: what it asks of the robot for each kind of movement, and what it says came of it."""

import types

import pytest

from solarian_agibot.operator import (
    STOP_FULL_BODY,
    STOP_NOT_UPRIGHT,
    STOP_REFUSED,
    STOP_UNCONFIRMED,
    STOPPED,
    StopOutcome,
)
from solarian_agibot_x2.bridge import APP, HANDBACK_IDLE_S, PERIOD_S, STOP_ASKS, STOP_CONFIRM_S, X2Bridge
from solarian_agibot_x2.transport import (
    DAMPING,
    LOCOMOTION,
    MOTION_PLAYING,
    PASSIVE,
    STAND,
    UPPER_BODY,
    FakeTransport,
    RclpyTransport,
)

STANDING = StopOutcome(standing=True)
MIMIC = 2
FALLING = 6
DANCE = "dance.onnx"


class Robot(FakeTransport):
    """Refuses every mode while a motion plays, unless ``cuts`` it."""

    cuts = False

    def set_mode(self, mode, source, attempts=8):
        if self.motion and not self.cuts:
            self.mode_requests.append(mode)
            return 9
        code = super().set_mode(mode, source, attempts)
        if code == 0:
            self.motion = ""
        return code


@pytest.fixture
def robot():
    return Robot()


@pytest.fixture
def bridge(robot):
    bridge = X2Bridge(robot)
    bridge.open(run=False)
    for group in ("left_arm", "right_arm", "head"):
        bridge.hold(group)
    yield bridge
    bridge.close()


class Cycle:
    """Steps the bridge as its thread would, letting each request finish."""

    def __init__(self, bridge):
        self.bridge, self.t = bridge, 0.0

    def __call__(self, seconds):
        for _ in range(round(seconds / PERIOD_S)):
            self.t += PERIOD_S
            self.bridge.step(self.t)
            for job in (self.bridge.pending_mode_switch, self.bridge.pending_stop):
                if job is not None:
                    job.result(timeout=2.0)


@pytest.fixture
def run(bridge):
    return Cycle(bridge)


def app_plays(robot, run, motion, motion_type):
    robot.motion, robot.motion_type = motion, motion_type
    run(0.2)


def test_a_gesture_stops_and_the_robot_goes_to_stable_stand(bridge, robot, run):
    bridge.set_targets("right_arm", {3: 1.0})
    run(0.3)
    assert robot.current_mode == UPPER_BODY
    sent = len(robot.upper_body)

    bridge.stop_motion()
    run(1.0)

    assert len(robot.upper_body) == sent, "no arm command after the stop"
    assert robot.current_mode == STAND
    assert bridge.stop_outcome == STANDING


def test_solarians_walk_brakes_to_zero_without_cutting_the_step(bridge, robot, run):
    for _ in range(10):
        bridge.set_twist(0.6, 0.0, 0.0)
        run(PERIOD_S)
    robot.current_mode = LOCOMOTION
    bridge.set_twist(0.6, 0.0, 0.0)
    run(PERIOD_S)
    before = len(robot.velocities)

    bridge.stop_motion()
    bridge.set_twist(0.6, 0.0, 0.0)
    run(1.5)

    forward = [v[0] for v in robot.velocities[before:]]
    assert forward[0] > 0.5 and forward[-1] == 0.0, "it slows down, then hears the stop"
    assert all(a >= b for a, b in zip(forward, forward[1:]))
    assert robot.mode_requests == [], "the robot goes back to stable stand by itself"

    robot.current_mode = STAND
    run(1.0)
    assert bridge.stop_outcome == STANDING


def test_the_apps_walk_is_stopped_by_asking_for_stable_stand(bridge, robot, run):
    robot.input_source, robot.current_mode = APP, LOCOMOTION
    run(0.2)
    bridge.stop_motion()
    run(1.0)
    assert robot.mode_requests == [STAND]
    assert robot.velocities == []
    assert bridge.stop_outcome == STANDING


def test_someone_still_walking_it_is_not_locked_out_and_not_said_to_be_stopped(bridge, robot, run, monkeypatch):
    robot.input_source, robot.current_mode = APP, LOCOMOTION
    monkeypatch.setattr(robot, "set_mode", lambda mode, source, attempts: robot.mode_requests.append(mode) or 0)
    bridge.stop_motion()
    run(STOP_CONFIRM_S + 1.0)
    assert robot.mode_requests == [STAND] * STOP_ASKS
    assert bridge.stop_outcome == StopOutcome(False, STOP_UNCONFIRMED)


def test_an_arm_motion_the_robot_agrees_to_cut_is_stopped(bridge, robot, run):
    robot.cuts = True
    app_plays(robot, run, "arm_motion", 1)
    assert bridge.operator == "motion"
    bridge.stop_motion()
    run(1.0)
    assert robot.motion == "" and bridge.stop_outcome == STANDING


def test_an_arm_motion_it_refuses_to_cut_is_asked_a_few_times_and_reported(bridge, robot, run):
    app_plays(robot, run, "arm_motion", 1)
    bridge.stop_motion()
    run(STOP_CONFIRM_S + 1.0)
    assert robot.mode_requests == [STAND] * STOP_ASKS
    assert bridge.stop_outcome == StopOutcome(False, STOP_REFUSED)
    assert bridge._busy_refusals == 0, "a robot refusing a stop is not taken for a locked one"


@pytest.mark.parametrize("shown_as", ["motion", "mode"])
def test_a_full_body_motion_is_not_touched_by_default(bridge, robot, run, shown_as):
    robot.cuts = True
    if shown_as == "motion":
        app_plays(robot, run, DANCE, MIMIC)
    else:
        robot.current_mode = "LINKCRAFT_DANCE"
        run(0.2)

    bridge.stop_motion()
    run(1.0)
    assert bridge.stop_outcome == StopOutcome(False, STOP_FULL_BODY)

    robot.motion, robot.current_mode = "", STAND
    run(HANDBACK_IDLE_S + 1.0)
    assert robot.mode_requests == [] and robot.velocities == [] and robot.upper_body == []
    assert bridge.operator == STOPPED, "once it ends, the robot stays still"


def test_a_full_body_motion_is_cut_only_when_enabled(bridge, robot, run):
    robot.cuts = True
    app_plays(robot, run, DANCE, MIMIC)
    bridge.stop_motion(full_body=True)
    run(1.0)
    assert robot.mode_requests == [STAND] and bridge.stop_outcome == STANDING


@pytest.mark.parametrize("posture", [0, FALLING])
def test_a_full_body_motion_is_never_cut_unless_the_robot_reports_it_is_upright(bridge, robot, run, posture):
    robot.cuts, robot.posture = True, posture
    app_plays(robot, run, DANCE, MIMIC)
    bridge.stop_motion(full_body=True)
    run(STOP_CONFIRM_S + 1.0)
    assert robot.mode_requests == []
    assert bridge.stop_outcome is not None and not bridge.stop_outcome.standing


@pytest.mark.parametrize("mode, posture", [(LOCOMOTION, FALLING), (STAND, 4), (PASSIVE, 1), (DAMPING, 1)])
def test_a_robot_off_its_feet_is_never_asked_to_stand(bridge, robot, run, mode, posture):
    robot.current_mode, robot.posture = mode, posture
    run(0.1)
    bridge.stop_motion(full_body=True)
    run(3.0)
    assert robot.mode_requests == []
    assert bridge.stop_outcome == StopOutcome(False, STOP_NOT_UPRIGHT)


@pytest.mark.parametrize("mode, asked", [("JOINT_DEFAULT", []), (UPPER_BODY, [STAND])])
def test_with_no_posture_reported_only_a_mode_solarian_moves_it_in_is_left(bridge, robot, run, mode, asked):
    robot.current_mode, robot.posture = mode, 0
    run(0.1)
    bridge.stop_motion()
    run(STOP_CONFIRM_S + 1.0)
    assert robot.mode_requests[:1] == asked
    assert bridge.stop_outcome == StopOutcome(False, STOP_UNCONFIRMED), "never said to stand unless it says so"


def test_an_uninterruptible_transition_is_waited_out(bridge, robot, run):
    robot.current_mode, robot.uninterruptible = LOCOMOTION, True
    bridge.stop_motion()
    run(2.0)
    assert robot.mode_requests == [] and bridge.stop_outcome is None
    robot.uninterruptible = False
    run(1.0)
    assert robot.mode_requests == [STAND] and bridge.stop_outcome == STANDING


def test_without_reports_nothing_is_asked_or_claimed(bridge, robot, run):
    robot.current_mode = LOCOMOTION
    run(0.1)
    robot.silent = True
    bridge.stop_motion()
    run(STOP_CONFIRM_S + 1.0)
    assert robot.mode_requests == []
    assert bridge.stop_outcome == StopOutcome(False, STOP_UNCONFIRMED)


def test_a_request_the_robot_does_not_answer_is_asked_again(bridge, robot, run, monkeypatch):
    robot.input_source, robot.current_mode = APP, LOCOMOTION
    run(0.1)
    answer, asked = robot.set_mode, []

    def set_mode(mode, source, attempts):
        asked.append(attempts)
        if len(asked) == 1:
            raise TimeoutError("no answer")
        return answer(mode, source, attempts)

    monkeypatch.setattr(robot, "set_mode", set_mode)
    bridge.stop_motion()
    run(2.5)
    assert asked == [2, 2] and bridge.stop_outcome == STANDING


def test_it_stays_stopped_until_resumed(bridge, robot, run):
    app_plays(robot, run, "1002", 1)
    bridge.stop_motion()
    run(0.5)
    robot.motion = ""
    run(HANDBACK_IDLE_S + 1.0)
    robot.current_mode = "JOINT_DEFAULT"
    run(0.2)
    robot.current_mode = STAND
    run(0.2)
    robot.input_source = "rc"
    run(0.2)
    assert bridge.operator == STOPPED, "not the motion's end, stable stand, a minute, nor the remote"

    bridge.resume()
    assert bridge.operator is None


def test_what_was_wanted_before_or_during_the_stop_is_not_done_after_it(bridge, robot, run):
    bridge.set_targets("right_arm", {3: 1.0})
    run(0.2)
    bridge.stop_motion()
    bridge.set_targets("right_arm", {3: 0.4})
    run(1.0)
    bridge.resume()
    sent = len(robot.upper_body)

    bridge.set_targets("right_arm", {3: 0.4})
    run(0.5)
    assert len(robot.upper_body) == sent and robot.current_mode == STAND, "the held target is not a new request"

    bridge.set_targets("right_arm", {3: 0.2})
    run(1.0)
    assert robot.arms.positions[10] == pytest.approx(0.2, abs=0.01)


def test_app_mode_ends_a_stop_and_a_stop_ends_app_mode(bridge, run):
    bridge.hand_over()
    run(0.1)
    bridge.stop_motion()
    run(1.0)
    assert bridge.operator == STOPPED and bridge.stop_outcome == STANDING
    bridge.hand_over()
    run(0.1)
    assert bridge.operator == "hand_over"


def test_a_second_stop_starts_over(bridge, robot, run):
    app_plays(robot, run, "arm_motion", 1)
    bridge.stop_motion()
    run(STOP_CONFIRM_S + 1.0)
    robot.cuts = True
    bridge.stop_motion()
    assert bridge.stop_outcome is None
    run(1.0)
    assert bridge.stop_outcome == STANDING


def test_the_robots_state_message_is_read():
    def value(v):
        return types.SimpleNamespace(value=v)

    transport = RclpyTransport()
    transport._on_common_state(types.SimpleNamespace(
        input_source=types.SimpleNamespace(name="rc"),
        action_info=types.SimpleNamespace(action_desc=STAND, status=value(300)),
        motion_status=types.SimpleNamespace(player_state=value(max(MOTION_PLAYING)), motion="", type=value(MIMIC)),
        body_status=value(1),
    ))
    state = transport.control_state()
    assert (state.playing, state.motion_type, state.posture, state.uninterruptible) == (True, MIMIC, 1, True)


def test_the_log_says_what_the_robot_plays_once_per_change(bridge, robot, caplog):
    caplog.set_level("INFO")
    cycle = Cycle(bridge)

    def reported():
        lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("X2 reports")]
        caplog.clear()
        return lines

    cycle(0.5)
    [line] = reported()
    assert "no motion" in line
    robot.motion = "1002"
    cycle(0.5)
    [line] = reported()
    assert "an arm motion" in line and "'1002'" in line
    robot.motion, robot.motion_type = DANCE, MIMIC
    cycle(0.5)
    [line] = reported()
    assert "a full-body motion" in line and DANCE in line


def test_the_log_has_each_request_to_stand_and_its_answer(bridge, robot, caplog):
    caplog.set_level("INFO")
    cycle = Cycle(bridge)
    robot.cuts = True
    robot.motion = "1002"
    cycle(0.1)
    bridge.stop_motion()
    cycle(2.0)
    assert bridge.stop_outcome == STANDING
    assert "asking for STAND_DEFAULT to stop it" in caplog.text and "accepted STAND_DEFAULT" in caplog.text


@pytest.mark.parametrize("posture", [4, 5])
def test_a_dance_reported_as_sitting_or_squatting_is_a_dance_not_a_robot_off_its_feet(bridge, robot, run, posture):
    robot.current_mode, robot.motion, robot.motion_type, robot.posture = "BMIMIC", DANCE, MIMIC, posture
    run(0.1)
    bridge.stop_motion()
    run(0.5)
    assert bridge.stop_outcome == StopOutcome(False, STOP_FULL_BODY)
    assert robot.mode_requests == []


def test_cutting_a_dance_waits_for_it_to_be_reported_standing(bridge, robot, run):
    robot.cuts = True
    robot.current_mode, robot.motion, robot.motion_type, robot.posture = "BMIMIC", DANCE, MIMIC, 5
    run(0.1)
    bridge.stop_motion(full_body=True)
    run(2.0)
    assert robot.mode_requests == [] and bridge.stop_outcome is None
    robot.posture = 1
    run(1.5)
    assert robot.mode_requests == [STAND] and bridge.stop_outcome == STANDING


@pytest.mark.parametrize("full_body", [False, True])
def test_a_dance_that_is_ending_is_left_to_reach_stable_stand(bridge, robot, run, full_body):
    robot.current_mode = "BMIMIC_STEP"
    run(0.1)
    bridge.stop_motion(full_body=full_body)
    run(1.5)
    assert robot.mode_requests == [] and bridge.stop_outcome is None
    robot.current_mode = STAND
    run(1.5)
    assert robot.mode_requests == [] and bridge.stop_outcome == STANDING
