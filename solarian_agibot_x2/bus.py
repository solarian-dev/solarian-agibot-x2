"""
One X2 module's joints or base axes, through the robot process's bridge.

The port is ``<transport>:<module>``: ``ros2:left_arm`` on the robot,
``fake:left_arm`` without one. Every bus on a transport shares one
:class:`~solarian_agibot_x2.bridge.X2Bridge`, which is what actually talks to
the robot. Normalized joint values map onto the joint limits of the same
models the sim and the IK use, so a pose means the same on both.
"""

from __future__ import annotations

import functools
import logging
import math
import time
from typing import Any, Dict

from solarian.core.actuator_bus import ActuatorBus
from solarian.core.calibration import MotorCalibration
from solarian.core.component import Component
from solarian.core.data import Data, PosData, SpeedData

from solarian_agibot_x2 import ARM_JOINTS, HEAD_JOINTS, X2_HEAD_MJCF, X2_LEFT_ARM_MJCF, X2_RIGHT_ARM_MJCF
from solarian_agibot_x2.bridge import BASE_IDS, GROUP_IDS, X2Bridge, attach, detach

logger = logging.getLogger(__name__)


@functools.cache
def joint_limits() -> dict[int, tuple[float, float]]:
    """Each joint's (low, high) in radians, by actuator id, from the X2 models."""
    import mujoco

    limits = {}
    for mjcf, ids, names in (
        (X2_LEFT_ARM_MJCF, GROUP_IDS["left_arm"], ARM_JOINTS),
        (X2_RIGHT_ARM_MJCF, GROUP_IDS["right_arm"], ARM_JOINTS),
        (X2_HEAD_MJCF, GROUP_IDS["head"], HEAD_JOINTS),
    ):
        model = mujoco.MjModel.from_xml_path(mjcf)
        for actuator_id, name in zip(ids, names):
            low, high = model.jnt_range[model.joint(name).id]
            limits[actuator_id] = (float(low), float(high))
    return limits


def _group_of(actuator_id: int) -> str:
    if actuator_id in BASE_IDS:
        return "base"
    for group, ids in GROUP_IDS.items():
        if actuator_id in ids:
            return group
    raise ValueError(f"X2: no joint has id {actuator_id}; arms are 0-13, the head 14-15, the base 16-18")


class X2Bus(ActuatorBus):
    """Actuator bus for the X2 Ultra's arms, head and walking base."""

    def __init__(
        self,
        port: str,
        components: Dict[str, Component],
        calibration: Dict[str, MotorCalibration] | None = None,
    ):
        super().__init__(port, components, calibration)
        self.transport_name = port.split(":", 1)[0]
        self._ids = {name: int(component.cfg.id) for name, component in components.items()}
        self._groups = {name: _group_of(actuator_id) for name, actuator_id in self._ids.items()}
        self._bridge: X2Bridge | None = None

    @property
    def is_connected(self) -> bool:
        return self._bridge is not None

    def connect(self):
        self._bridge = attach(self.transport_name)
        self.enable_torque(list(self.components))

    def disconnect(self):
        if self._bridge is None:
            return
        self.disable_torque(list(self.components))
        self._bridge = None
        detach(self.transport_name)

    @property
    def bridge(self) -> X2Bridge:
        if self._bridge is None:
            raise ConnectionError(f"X2 bus on {self.port} is not connected")
        return self._bridge

    def _index(self, name: str) -> int:
        actuator_id = self._ids[name]
        group = self._groups[name]
        return actuator_id - (BASE_IDS if group == "base" else GROUP_IDS[group]).start

    # ---- reads and writes ---------------------------------------------------
    def read(self, data_type: type[Data], component_names: list[str], normalize: bool = True) -> Dict[str, Any]:
        bridge = self.bridge
        values: Dict[str, float] = {}
        by_group: dict[str, Any] = {}
        for name in component_names:
            group = self._groups[name]
            if group == "base":
                if data_type is not PosData:
                    raise ValueError(f"X2 base axes report PosData only, not {data_type.__name__}")
                values[name] = float(bridge.odometry[self._index(name)])
                continue
            if group not in by_group:
                if data_type is PosData:
                    by_group[group] = bridge.positions(group)
                elif data_type is SpeedData:
                    by_group[group] = bridge.velocities(group)
                else:
                    raise ValueError(f"X2 joints report PosData and SpeedData, not {data_type.__name__}")
            values[name] = float(by_group[group][self._index(name)])
        now = time.monotonic()
        self.sample_times = dict.fromkeys(values, now)
        if normalize and data_type is PosData:
            return {name: self._to_norm(name, value) for name, value in values.items()}
        return values

    def write(self, values: Dict[str, Data], normalize: bool = True):
        bridge = self.bridge
        targets: dict[str, dict[int, float]] = {}
        speeds: dict[int, float] = {}
        for name, data in values.items():
            group = self._groups[name]
            if group == "base":
                if not isinstance(data, SpeedData):
                    raise ValueError(f"X2 base axes take SpeedData, not {type(data).__name__}")
                speeds[self._index(name)] = float(data.value)
                continue
            if not isinstance(data, PosData):
                raise ValueError(f"X2 joints take PosData, not {type(data).__name__}")
            value = self._from_norm(name, float(data.value)) if normalize else float(data.value)
            low, high = joint_limits()[self._ids[name]]
            targets.setdefault(group, {})[self._index(name)] = min(high, max(low, value))
        for group, group_targets in targets.items():
            bridge.set_targets(group, group_targets)
        if speeds:
            # The base writes world-frame rates of its pose; the walking controller takes a body twist.
            x_rate, y_rate, yaw_rate = (speeds.get(i, 0.0) for i in range(3))
            yaw = float(bridge.odometry[2])
            c, s = math.cos(yaw), math.sin(yaw)
            bridge.set_twist(c * x_rate + s * y_rate, -s * x_rate + c * y_rate, yaw_rate)

    def _mode(self, name: str) -> str:
        return self.components[name].cfg.mode

    def _to_norm(self, name: str, rad: float) -> float:
        mode = self._mode(name)
        if mode == "raw" or self._groups[name] == "base":
            return rad
        low, high = joint_limits()[self._ids[name]]
        fraction = (min(high, max(low, rad)) - low) / (high - low)
        return fraction * 200.0 - 100.0 if mode == "range_m100_100" else fraction * 100.0

    def _from_norm(self, name: str, value: float) -> float:
        mode = self._mode(name)
        if mode == "raw" or self._groups[name] == "base":
            return value
        low, high = joint_limits()[self._ids[name]]
        fraction = (value + 100.0) / 200.0 if mode == "range_m100_100" else value / 100.0
        return low + min(1.0, max(0.0, fraction)) * (high - low)

    # ---- torque: whether the bridge commands the group ----------------------
    def enable_torque(self, component_names: list[str]):
        """Take the joints' groups under command, from where they stand."""
        for group in {self._groups[name] for name in component_names} - {"base"}:
            self.bridge.hold(group)

    def disable_torque(self, component_names: list[str]):
        """Leave the joints to the X2's own controller, which keeps them standing.

        A humanoid's arm never goes limp from here: the robot holds it.
        """
        groups = {self._groups[name] for name in component_names}
        for group in groups - {"base"}:
            self.bridge.release(group)
        if "base" in groups:
            self.bridge.set_twist(0.0, 0.0, 0.0)

    # ---- nothing to calibrate -----------------------------------------------
    def is_calibrated(self) -> bool:
        return True

    def read_calibration(self) -> dict[str, MotorCalibration]:
        return {}

    def reset_calibration(self, component_names: list[str]):
        raise NotImplementedError("The X2 reports joint angles in radians; there is nothing to calibrate.")

    def set_half_turn_homings(self, component_names: list[str]) -> Dict[str, int]:
        raise NotImplementedError("The X2 reports joint angles in radians; there is nothing to calibrate.")

    def drive_to_encoder_center(self, component_names: list[str]) -> Dict[str, int]:
        raise NotImplementedError("The X2 reports joint angles in radians; there is nothing to calibrate.")
