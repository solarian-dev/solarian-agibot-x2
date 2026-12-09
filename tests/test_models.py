"""The split models put back together are the vendor's X2 Ultra."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from solarian.sim import ModuleAttachment, SceneConfig
from solarian.sim.scene import compose_scene

from solarian_agibot_x2 import ASSETS, X2_BODY_MJCF, X2_HEAD_MJCF, X2_LEFT_ARM_MJCF, X2_RIGHT_ARM_MJCF
from solarian_agibot_x2 import ARM_JOINTS, HEAD_JOINTS

VENDOR_MJCF = str(ASSETS / "x2_ultra_vendor.xml")
PARTS = {"left/": X2_LEFT_ARM_MJCF, "right/": X2_RIGHT_ARM_MJCF, "head/": X2_HEAD_MJCF}


@pytest.fixture(scope="module")
def composed():
    scene = SceneConfig(
        backdrop=False,
        attachments=[ModuleAttachment(module="base", mjcf=X2_BODY_MJCF, prefix="body/")]
        + [
            ModuleAttachment(module=prefix.strip("/"), mjcf=mjcf, parent_site="body/torso", child_site="mount", prefix=prefix)
            for prefix, mjcf in PARTS.items()
        ],
    )
    model = compose_scene(scene)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    return model, data


@pytest.fixture(scope="module")
def vendor():
    model = mujoco.MjModel.from_xml_path(VENDOR_MJCF)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    return model, data


def _composed_name(vendor_body: str) -> str:
    for side in ("left", "right"):
        if vendor_body.startswith(f"{side}_") and any(j in vendor_body for j in ARM_JOINTS):
            return f"{side}/{vendor_body}"
    if vendor_body.startswith("head_"):
        return f"head/{vendor_body}"
    return f"body/{vendor_body}"


def _relative_to_pelvis(model, data, name):
    pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name("pelvis"))
    origin, frame = data.xpos[pelvis], data.xmat[pelvis].reshape(3, 3)
    poses = {}
    for body in range(1, model.nbody):
        key = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body)
        if key:
            poses[key] = (frame.T @ (data.xpos[body] - origin), frame.T @ data.xmat[body].reshape(3, 3))
    return poses


def test_every_vendor_link_is_where_the_vendor_puts_it(composed, vendor):
    want = _relative_to_pelvis(*vendor, name=lambda n: n)
    got = _relative_to_pelvis(*composed, name=lambda n: f"body/{n}")
    for body, (pos, rot) in want.items():
        assert body != "pelvis" or np.allclose(pos, 0)
        g_pos, g_rot = got[_composed_name(body)]
        assert np.allclose(g_pos, pos, atol=1e-5), body
        assert np.allclose(g_rot, rot, atol=1e-5), body


def test_the_robot_weighs_what_the_vendor_model_does(composed, vendor):
    assert composed[0].body_subtreemass[0] == pytest.approx(vendor[0].body_subtreemass[0], rel=1e-6)


@pytest.mark.parametrize(("prefix", "vendor_prefix", "joints"), [
    ("left/", "left_", ARM_JOINTS),
    ("right/", "right_", ARM_JOINTS),
    ("head/", "head_", HEAD_JOINTS),
])
def test_joint_limits_are_the_vendors(composed, vendor, prefix, vendor_prefix, joints):
    model, vendor_model = composed[0], vendor[0]
    for joint in joints:
        ours = model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + joint)]
        theirs = vendor_model.jnt_range[
            mujoco.mj_name2id(vendor_model, mujoco.mjtObj.mjOBJ_JOINT, f"{vendor_prefix}{joint}_joint")
        ]
        assert np.allclose(ours, theirs), joint


@pytest.mark.parametrize("mjcf", [X2_LEFT_ARM_MJCF, X2_RIGHT_ARM_MJCF, X2_HEAD_MJCF])
def test_each_part_loads_on_its_own_for_ik(mjcf):
    model = mujoco.MjModel.from_xml_path(mjcf)
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "mount") >= 0
