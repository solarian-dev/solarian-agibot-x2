import math
import time
import types

import numpy as np
import pytest
from solarian.core.data import PosData, SpeedData

from solarian_agibot_x2 import bridge as bridge_module
from solarian_agibot_x2.bridge import PERIOD_S
from solarian_agibot_x2.bus import X2Bus, joint_limits


def component(actuator_id, mode="range_m100_100"):
    return types.SimpleNamespace(cfg=types.SimpleNamespace(id=actuator_id, mode=mode))


@pytest.fixture
def buses():
    right = X2Bus("fake:right_arm", {"shoulder_pitch": component(7), "elbow": component(10)})
    head = X2Bus("fake:head", {"yaw": component(14), "pitch": component(15)})
    base = X2Bus("fake:base", {name: component(16 + i, "raw") for i, name in enumerate(("x", "y", "yaw"))})
    for bus in (right, head, base):
        bus.connect()
    yield right, head, base
    for bus in (right, head, base):
        bus.disconnect()
    assert bridge_module._bridges == {}


def test_buses_on_one_transport_share_one_bridge(buses):
    right, head, base = buses
    assert right.bridge is head.bridge is base.bridge
    assert right.bridge.transport.sources == [("sdk_solarian", bridge_module.SOURCE_PRIORITY, 1000)]


def test_normalized_values_map_onto_the_model_limits(buses):
    right, _, _ = buses
    low, high = joint_limits()[10]

    right.write({"elbow": PosData(value=100.0)})

    assert right.bridge._targets["right_arm"][3] == pytest.approx(high)
    right.write({"elbow": PosData(value=-100.0)})
    assert right.bridge._targets["right_arm"][3] == pytest.approx(low)


def test_raw_writes_are_radians_clamped_to_the_limits(buses):
    right, _, _ = buses
    low, high = joint_limits()[7]

    right.write({"shoulder_pitch": PosData(value=high + 1.0)}, normalize=False)

    assert right.bridge._targets["right_arm"][0] == pytest.approx(high)


def test_reads_normalize_the_measured_angles(buses):
    right, _, _ = buses
    low, high = joint_limits()[10]
    right.bridge.transport.arms.positions[10] = (low + high) / 2

    values = right.read(PosData, ["elbow", "shoulder_pitch"])

    assert values["elbow"] == pytest.approx(0.0, abs=1e-6)
    assert right.read(PosData, ["elbow"], normalize=False)["elbow"] == pytest.approx((low + high) / 2)


def test_the_base_turns_world_rates_into_a_body_twist(buses):
    _, _, base = buses
    base.bridge.odometry = np.array([0.0, 0.0, math.pi / 2])

    base.write({"x": SpeedData(value=0.0), "y": SpeedData(value=0.2), "yaw": SpeedData(value=0.1)})

    forward, lateral, angular = base.bridge._twist
    assert (forward, lateral, angular) == pytest.approx((0.2, 0.0, 0.1))
    assert base.read(PosData, ["yaw"])["yaw"] == pytest.approx(math.pi / 2, abs=0.02)


def test_an_arm_write_reaches_the_robot_through_the_bridge_thread(buses):
    right, _, _ = buses
    right.write({"elbow": PosData(value=50.0)})
    wanted = joint_limits()[10][0] + 0.75 * (joint_limits()[10][1] - joint_limits()[10][0])

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if right.read(PosData, ["elbow"], normalize=False)["elbow"] == pytest.approx(wanted, abs=0.01):
            break
        time.sleep(PERIOD_S)

    head_sent, arms_sent = right.bridge.transport.upper_body[-1]
    assert len(head_sent) == 2 and len(arms_sent) == 14
    assert arms_sent[10] == pytest.approx(wanted, abs=0.01)


def test_disabling_torque_releases_the_group_and_stops_the_base(buses):
    right, _, base = buses
    base.write({"x": SpeedData(value=0.2), "y": SpeedData(value=0.0), "yaw": SpeedData(value=0.0)})

    right.disable_torque(["elbow"])
    base.disable_torque(["x"])

    assert "right_arm" not in right.bridge._held
    assert not np.any(base.bridge._twist)


def test_there_is_nothing_to_calibrate(buses):
    right, _, _ = buses
    assert right.is_calibrated()
    with pytest.raises(NotImplementedError, match="nothing to calibrate"):
        right.reset_calibration(["elbow"])
