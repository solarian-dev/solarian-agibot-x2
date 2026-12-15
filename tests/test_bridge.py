import math
import multiprocessing
import os

import numpy as np
import pytest

from solarian_agibot_x2 import bridge as bridge_module
from solarian_agibot_x2.bridge import MAX_JOINT_SPEED, PERIOD_S, STOP_STREAM_S, X2Bridge
from solarian_agibot_x2.transport import DAMPING, HEAD_ONLY, LOCOMOTION, STAND, UPPER_BODY, FakeTransport


@pytest.fixture
def robot():
    return FakeTransport()


@pytest.fixture
def bridge(robot):
    bridge = X2Bridge(robot)
    bridge.open(run=False)
    for group in ("left_arm", "right_arm", "head"):
        bridge.hold(group)
    yield bridge
    bridge.close()


def run(bridge, seconds, start=0.0):
    """Step the bridge as its thread would, letting each mode switch finish."""
    t = start
    for _ in range(round(seconds / PERIOD_S)):
        t += PERIOD_S
        bridge.step(t)
        if bridge.pending_mode_switch is not None:
            bridge.pending_mode_switch.result(timeout=2.0)
    return t


def test_moving_an_arm_switches_to_upper_body_mode_and_sends_both_arms(bridge, robot):
    bridge.set_targets("right_arm", {3: 0.5})

    run(bridge, 1.0)

    assert robot.mode_requests == [UPPER_BODY]
    head, arms = robot.upper_body[-1]
    assert arms[10] == pytest.approx(0.5, abs=0.01)
    assert np.allclose(arms[:7], 0.0), "the left arm is held where it stands"


def test_the_arms_move_once_the_robot_reports_the_mode_not_at_the_next_retry(bridge, robot, monkeypatch):
    """The switch is answered before the mode has changed, as on the X2."""
    monkeypatch.setattr(robot, "mode", lambda: STAND)
    bridge.set_targets("right_arm", {3: 0.5})

    run(bridge, 0.2)

    assert robot.mode_requests == [UPPER_BODY]
    assert bridge.mode == UPPER_BODY, "taken from the robot's state, though a read still says stand"
    assert robot.upper_body, "the arm is sent well within the 2 s before a switch is asked again"


def test_published_targets_start_from_the_joints_and_obey_the_rate_limit(bridge, robot):
    robot.arms.positions[0] = -0.4
    bridge.set_targets("left_arm", {0: 1.0})

    run(bridge, 2.0)

    left = np.array([arms[0] for _, arms in robot.upper_body])
    assert left[0] == pytest.approx(-0.4, abs=MAX_JOINT_SPEED * PERIOD_S)
    assert np.max(np.abs(np.diff(left))) <= MAX_JOINT_SPEED * PERIOD_S + 1e-9
    assert left[-1] == pytest.approx(1.0, abs=0.01)


def test_nothing_is_published_until_a_group_moves(bridge, robot):
    bridge.set_targets("left_arm", {0: 0.0})

    run(bridge, 0.5)

    assert robot.upper_body == []
    assert robot.mode_requests == []


def test_the_head_waits_while_the_arms_are_busy_then_gets_head_only(bridge, robot):
    bridge.set_targets("right_arm", {3: 0.5})
    t = run(bridge, 0.5)
    bridge.set_targets("head", {0: 0.3})

    t = run(bridge, 1.0, t)
    assert robot.current_mode == UPPER_BODY

    t = run(bridge, bridge_module.ARMS_BUSY_S, t)
    assert robot.current_mode == HEAD_ONLY
    run(bridge, 1.0, t)
    head, _ = robot.upper_body[-1]
    assert head[0] == pytest.approx(0.3, abs=0.01)


def test_walking_asks_for_stable_stand_and_a_held_arm_does_not_pull_back(bridge, robot):
    bridge.set_targets("right_arm", {3: 0.5})
    t = run(bridge, 1.0)
    assert robot.current_mode == UPPER_BODY

    for _ in range(25):
        bridge.set_twist(0.2, 0.0, 0.0)
        t = run(bridge, PERIOD_S, t)
    bridge.set_targets("right_arm", {3: 0.5})
    t = run(bridge, 2.0, t)

    assert robot.mode_requests == [UPPER_BODY, STAND]
    assert robot.current_mode == STAND
    assert any(v == (0.2, 0.0, 0.0) for v in robot.velocities)


def test_the_twist_times_out_and_zeros_stream_for_a_while(bridge, robot):
    bridge.set_twist(0.2, 0.0, 0.3)
    run(bridge, 0.1)
    assert robot.velocities[-1] == (0.2, 0.0, 0.3)

    t = run(bridge, 0.5, 0.1)
    assert robot.velocities[-1] == (0.0, 0.0, 0.0)
    sent = len(robot.velocities)

    run(bridge, STOP_STREAM_S + 0.5, t)
    assert len(robot.velocities) < sent + round(STOP_STREAM_S / PERIOD_S)
    tail = len(robot.velocities)
    run(bridge, 0.5, t + STOP_STREAM_S + 0.5)
    assert len(robot.velocities) == tail, "streaming ends after the stop"


def test_odometry_integrates_the_twist_sent(bridge):
    t = 0.0
    for _ in range(50):
        bridge.set_twist(0.2, 0.0, math.pi / 2)
        t = run(bridge, PERIOD_S, t)

    x, y, yaw = bridge.odometry
    assert yaw == pytest.approx(math.pi / 2, abs=0.05)
    assert math.hypot(x, y) == pytest.approx(0.2 * 2 / math.pi * math.sqrt(2), abs=0.02)


def test_nothing_moves_a_robot_that_is_not_standing(bridge, robot, caplog):
    robot.current_mode = DAMPING
    bridge.mode = DAMPING
    bridge.set_targets("right_arm", {3: 0.5})
    bridge.set_twist(0.2, 0.0, 0.0)

    run(bridge, 0.5)

    assert robot.mode_requests == []
    assert robot.upper_body == []
    assert all(v == (0.0, 0.0, 0.0) for v in robot.velocities)
    assert "stand it up" in caplog.text


def test_a_refused_mode_is_logged_and_retried_later(bridge, robot, caplog):
    robot.refuse[UPPER_BODY] = 9
    bridge.set_targets("right_arm", {3: 0.5})

    run(bridge, 1.0)
    assert robot.mode_requests == [UPPER_BODY]
    assert "a motion is playing" in caplog.text

    del robot.refuse[UPPER_BODY]
    run(bridge, bridge_module.MODE_RETRY_S + 0.5, 1.0)
    assert robot.current_mode == UPPER_BODY


def test_a_locked_robot_is_reported_once_with_the_way_out(bridge, robot, caplog):
    robot.refuse[UPPER_BODY] = 9
    bridge.set_targets("right_arm", {3: 0.5})

    run(bridge, (bridge_module.LOCKED_AFTER + 3) * bridge_module.MODE_RETRY_S)

    assert len(robot.mode_requests) > bridge_module.LOCKED_AFTER + 1, "it keeps asking"
    assert caplog.text.count("power cycle") == 1
    assert caplog.text.count("refused") == bridge_module.LOCKED_AFTER - 1


def test_a_released_group_is_left_to_the_robot(bridge, robot):
    bridge.set_targets("right_arm", {3: 0.5})
    t = run(bridge, 1.0)
    bridge.release("right_arm")
    published = len(robot.upper_body)

    run(bridge, 0.5, t)

    assert len(robot.upper_body) == published


def test_the_remote_taking_walking_stops_solarian_until_resumed(bridge, robot, caplog):
    bridge.set_targets("right_arm", {3: 0.5})
    t = run(bridge, 1.0)
    assert robot.current_mode == UPPER_BODY

    robot.input_source = "rc"
    t = run(bridge, 0.1, t)
    published, requests = len(robot.upper_body), list(robot.mode_requests)
    robot.current_mode = LOCOMOTION
    bridge.set_targets("right_arm", {3: -0.5})
    bridge.set_twist(0.2, 0.0, 0.0)
    t = run(bridge, bridge_module.MODE_RETRY_S + 1.0, t)

    assert bridge.operator == "rc"
    assert "rc took walking" in caplog.text
    assert len(robot.upper_body) == published
    assert robot.mode_requests == requests, "the operator's mode is left alone"
    assert all(v == (0.0, 0.0, 0.0) for v in robot.velocities[-10:])

    bridge.resume()
    bridge.set_targets("right_arm", {3: -0.5})
    run(bridge, 2.0, t)

    assert bridge.operator is None
    assert robot.current_mode == UPPER_BODY
    _, arms = robot.upper_body[-1]
    assert arms[10] == pytest.approx(-0.5, abs=0.01)


def test_a_mode_changed_outside_solarian_stops_it(bridge, robot):
    bridge.set_targets("right_arm", {3: 0.5})
    t = run(bridge, 1.0)

    robot.current_mode = LOCOMOTION
    bridge.set_targets("right_arm", {3: -0.5})
    run(bridge, bridge_module.MODE_RETRY_S + 1.0, t)

    assert bridge.operator == "mode"
    assert robot.mode_requests == [UPPER_BODY]


def test_standing_the_robot_up_is_not_a_takeover(bridge, robot):
    robot.current_mode = DAMPING
    bridge.mode = DAMPING
    t = run(bridge, 0.1)

    robot.current_mode = STAND
    t = run(bridge, 0.1, t)
    bridge.set_targets("right_arm", {3: 0.5})
    run(bridge, 1.0, t)

    assert bridge.operator is None
    assert robot.mode_requests == [UPPER_BODY]
    _, arms = robot.upper_body[-1]
    assert arms[10] == pytest.approx(0.5, abs=0.01)


def test_a_person_putting_the_robot_in_stable_stand_hands_it_back(bridge, robot):
    bridge.set_targets("right_arm", {3: 0.5})
    t = run(bridge, 1.0)
    robot.input_source = "rc"
    robot.current_mode = LOCOMOTION
    t = run(bridge, 0.5, t)
    assert bridge.operator == "rc"

    robot.current_mode = STAND
    t = run(bridge, 0.1, t)
    bridge.set_targets("right_arm", {3: -0.5})
    run(bridge, 2.0, t)

    assert bridge.operator is None, "the remote stays the input source, and does not take the robot again"
    assert robot.current_mode == UPPER_BODY
    _, arms = robot.upper_body[-1]
    assert arms[10] == pytest.approx(-0.5, abs=0.01)


def test_solarian_s_own_mode_switches_and_walking_source_are_not_a_takeover(bridge, robot):
    bridge.set_targets("right_arm", {3: 0.5})
    t = run(bridge, 1.0)
    robot.input_source = bridge_module.SOURCE
    for _ in range(25):
        bridge.set_twist(0.2, 0.0, 0.0)
        t = run(bridge, PERIOD_S, t)
    bridge.set_targets("head", {0: 0.3})
    run(bridge, bridge_module.ARMS_BUSY_S + 1.0, t)

    assert robot.mode_requests == [UPPER_BODY, STAND, HEAD_ONLY]
    assert bridge.operator is None


def _attach_ros_bridge(queue):
    try:
        bridge_module._lock_robot()
        queue.put("locked")
    except RuntimeError as exc:
        queue.put(str(exc))


def test_a_second_process_cannot_command_the_robot(tmp_path, monkeypatch):
    monkeypatch.setattr(bridge_module, "_LOCK_PATH", str(tmp_path / "x2.lock"))
    fd = bridge_module._lock_robot()
    try:
        queue = multiprocessing.get_context("fork").Queue()
        child = multiprocessing.get_context("fork").Process(target=_attach_ros_bridge, args=(queue,))
        child.start()
        child.join(timeout=10)
        assert "run as threads" in queue.get(timeout=1)
    finally:
        os.close(fd)
