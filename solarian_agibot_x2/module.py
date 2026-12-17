"""X2 Ultra modules: two 7-joint arms with Cartesian IK, the head, and the walking base.

They run as threads of the robot process: the robot takes both arms and the
head in one command, so their buses share one bridge to it
(:mod:`solarian_agibot_x2.bridge`), and a bridge lives in one process.
"""

from __future__ import annotations

from solarian.core.action import ModuleAction, action_handler
from solarian.core.arm_module import ArmModule
from solarian.core.execution import ExecutionMode
from solarian.core.ik import CartesianIKActuator, MinkIK
from solarian_agibot.action import AgibotAction
from solarian_agibot.base import AgibotBaseModule
from solarian_agibot.event import AgibotEvent
from solarian_agibot_x2 import (
    ARM_JOINTS,
    HEAD_JOINTS,
    X2_HEAD_MJCF,
    X2_LEFT_ARM_MJCF,
    X2_RIGHT_ARM_MJCF,
)
from solarian_agibot_x2.actuator import X2BaseAxis, X2Joint
from solarian_agibot_x2.bridge import X2Bridge
from solarian_agibot_x2.bus import X2Bus


def _arm_ik(mjcf: str) -> MinkIK:
    return MinkIK(
        mjcf=mjcf,
        joints=dict(zip(ARM_JOINTS, ARM_JOINTS)),
        frame="flange",
        position_cost=1.0,
        orientation_cost=0.5,
    )


class X2ArmModule(ArmModule):
    """One X2 arm: seven joints, and IK in the torso frame (x forward, y left, z up).

    The concrete sides differ only in the model their IK solves on, whose
    joint limits mirror each other.
    """

    execution_mode = ExecutionMode.THREAD

    shoulder_pitch = X2Joint()
    shoulder_roll = X2Joint()
    shoulder_yaw = X2Joint()
    elbow = X2Joint()
    wrist_yaw = X2Joint()
    wrist_pitch = X2Joint()
    wrist_roll = X2Joint()

    x = CartesianIKActuator()
    y = CartesianIKActuator()
    z = CartesianIKActuator()
    rx = CartesianIKActuator()
    ry = CartesianIKActuator()
    rz = CartesianIKActuator()


class X2LeftArmModule(X2ArmModule):
    ik_backend = _arm_ik(X2_LEFT_ARM_MJCF)


class X2RightArmModule(X2ArmModule):
    ik_backend = _arm_ik(X2_RIGHT_ARM_MJCF)


class X2HeadModule(ArmModule):
    """The head's yaw and pitch, moved with joint moves (``MOVE_J``).

    It declares no Cartesian axes; the IK backend is there for the joint
    limits, which normalized values map onto.
    """

    kind: str = "head"
    execution_mode = ExecutionMode.THREAD

    yaw = X2Joint()
    pitch = X2Joint()

    ik_backend = MinkIK(
        mjcf=X2_HEAD_MJCF,
        joints=dict(zip(HEAD_JOINTS, HEAD_JOINTS)),
        frame="camera",
    )


class X2BaseModule(AgibotBaseModule):
    """The X2's walking base: its planar pose in the odometry frame, commanded by twist.

    It also speaks for the whole robot about who has it: it emits
    :attr:`AgibotEvent.OPERATOR_TOOK_OVER` when a person takes the X2 with its
    remote or changes its mode (and the bridge stops moving the arms, head
    and base), and :attr:`AgibotEvent.CONTROL_RESUMED` after
    :attr:`AgibotAction.RESUME_CONTROL`, or once a person puts the X2 in
    stable stand. :attr:`AgibotAction.HAND_OVER` enters app mode, giving the
    X2 to its app until it stands still. In sim nobody takes over.
    """

    execution_mode = ExecutionMode.THREAD

    x = X2BaseAxis()
    y = X2BaseAxis()
    yaw = X2BaseAxis()

    def __init__(self, cfg=None, name=None, observation_buffer=None, action_queue=None):
        super().__init__(cfg, name, observation_buffer, action_queue)
        #: The bridge's ``operator`` as last reported in an event.
        self.reported_operator: str | None = None

    def _bridge(self) -> X2Bridge | None:
        """The X2's bridge, or None in sim, where the axes are on another bus."""
        for bus in self.module_bus.component_bus_by_port.values():
            if isinstance(bus, X2Bus) and bus.is_connected:
                return bus.bridge
        return None

    @action_handler(AgibotAction.RESUME_CONTROL)
    def _handle_resume_control(self, action: ModuleAction, t_now: float) -> bool:
        if (bridge := self._bridge()) is not None:
            bridge.resume()
        return True

    @action_handler(AgibotAction.HAND_OVER)
    def _handle_hand_over(self, action: ModuleAction, t_now: float) -> bool:
        if (bridge := self._bridge()) is not None:
            bridge.hand_over()
        return True

    def control_step(self):
        super().control_step()
        bridge = self._bridge()
        if bridge is None or bridge.operator == self.reported_operator:
            return
        operator, self.reported_operator = bridge.operator, bridge.operator
        if operator is None:
            self.emit(AgibotEvent.CONTROL_RESUMED)
        else:
            self.emit(AgibotEvent.OPERATOR_TOOK_OVER, by=operator)
