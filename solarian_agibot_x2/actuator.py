"""The X2's joints and base axes, as Solarian actuators on the X2 bus."""

from solarian.core.data import PosData, SpeedData
from solarian.core.servo import Servo
from solarian_agibot_x2.bus import X2Bus


class X2Joint(Servo):
    """A joint the X2's motion controller positions: an arm or head joint.

    Its ``id`` is where it sits in the SDK's command arrays (see
    :data:`solarian_agibot_x2.bridge.GROUP_IDS`). The robot reports radians against
    its own zero, so there is no travel to calibrate: normalized values map
    onto the model's joint limits.
    """

    bus_class = X2Bus
    default_mode = "range_m100_100"
    uses_motor_calibration = False

    pos = PosData()
    speed = SpeedData()


class X2BaseAxis(X2Joint):
    """One axis of the base's planar pose (m, or rad for yaw), commanded by speed."""

    default_mode = "raw"
