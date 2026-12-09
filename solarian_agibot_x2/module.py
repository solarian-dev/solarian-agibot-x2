"""X2 Ultra modules: two 7-joint arms with Cartesian IK, the head, and the walking base.

They run as threads of the robot process: the robot takes both arms and the
head in one command, so their buses share one bridge to it
(:mod:`solarian_agibot_x2.bridge`), and a bridge lives in one process.
"""

from __future__ import annotations

from solarian.core.arm_module import ArmModule
from solarian.core.execution import ExecutionMode
from solarian.core.ik import CartesianIKActuator, MinkIK
from solarian_agibot.base import AgibotBaseModule
from solarian_agibot_x2 import (
    ARM_JOINTS,
    HEAD_JOINTS,
    X2_HEAD_MJCF,
    X2_LEFT_ARM_MJCF,
    X2_RIGHT_ARM_MJCF,
)
from solarian_agibot_x2.actuator import X2BaseAxis, X2Joint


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
    """The X2's walking base: its planar pose in the odometry frame, commanded by twist."""

    execution_mode = ExecutionMode.THREAD

    x = X2BaseAxis()
    y = X2BaseAxis()
    yaw = X2BaseAxis()
