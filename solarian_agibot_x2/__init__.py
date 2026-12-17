"""
solarian-agibot-x2

Agibot X2 Ultra humanoid for Solarian: arms, head and walking base modules,
the per-module MuJoCo models they attach in simulation, and the bus that
drives the real robot through its ROS 2 SDK.
"""

from pathlib import Path

__version__ = "0.2.1"

ASSETS = Path(__file__).resolve().parent / "assets"
#: Pelvis, legs, waist and torso on planar base joints; ``torso`` site.
X2_BODY_MJCF = str(ASSETS / "x2_body.xml")
#: One arm in the torso frame; ``mount`` and ``flange`` sites.
X2_LEFT_ARM_MJCF = str(ASSETS / "x2_left_arm.xml")
X2_RIGHT_ARM_MJCF = str(ASSETS / "x2_right_arm.xml")
#: The head in the torso frame; ``mount`` and ``camera`` sites.
X2_HEAD_MJCF = str(ASSETS / "x2_head.xml")

#: Arm joints from the shoulder out, in the SDK's array order; the same names
#: in both arms' models.
ARM_JOINTS = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_yaw",
    "wrist_pitch",
    "wrist_roll",
)
HEAD_JOINTS = ("yaw", "pitch")
