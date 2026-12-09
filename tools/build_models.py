"""Split Agibot's X2 Ultra MJCF into the per-module models the scene attaches.

    python tools/build_models.py /path/to/agibot_x2_urdf/X2_URDF-v1.4.0

Reads ``X2-Ultra.xml`` from Agibot's model repository
(https://github.com/AgibotTech/agibot_x2_urdf, Mulan PSL v2) and writes, into
``solarian_agibot_x2/assets/``:

``x2_body.xml``
    Pelvis, legs, waist and torso. The free joint becomes planar joints on the
    pelvis (``base_x``, ``base_y``, ``base_yaw``) driven by velocity actuators,
    so the sim walks by gliding: balance and footsteps are the real robot's
    controller's job, not the model's. Legs and waist hold their pose with
    position actuators, and the feet clear the floor. A ``torso`` site marks the
    torso link's origin, which the arms and head mate to.
``x2_left_arm.xml`` / ``x2_right_arm.xml``
    One arm's subtree in the torso frame, so IK poses are torso-frame (x
    forward, y left, z up). A ``mount`` site at the origin mates with
    ``torso``; a ``flange`` site sits on the wrist roll link.
``x2_head.xml``
    The head, the same way, with a ``camera`` site on the RGB-D camera looking
    forward in MuJoCo's camera convention (-z forward, +y up).

Joints lose their side prefix and ``_joint`` suffix (``left_shoulder_pitch_joint``
is ``shoulder_pitch`` in the left arm's model), so both arms share component
names; the scene's attach prefix tells them apart. Every joint has a position
actuator of the same name, which is what ``sim_joint`` addresses.

Robot geoms collide with the world but not with each other: the vendor
collision meshes overlap at the zero pose.

Copies the meshes the models use into ``assets/meshes/`` and the vendor file
to ``assets/x2_ultra_vendor.xml``, which the equivalence test compares against.
"""

from __future__ import annotations

import argparse
import copy
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "solarian_agibot_x2" / "assets"
VENDOR_FILE = "X2-Ultra.xml"

#: Clearance between the lowest foot geom and the floor, m.
FOOT_CLEARANCE = 0.01
#: Position actuator stiffness per N m of the joint's effort limit, and the
#: damping per unit stiffness (s).
KP_PER_NM = 5.0
KV_PER_KP = 0.05
#: Planar base velocity actuator gains: N per m/s, N m per rad/s.
BASE_KV_LINEAR = 4000.0
BASE_KV_ANGULAR = 400.0

ARM_ROOTS = {"left": "left_shoulder_pitch_link", "right": "right_shoulder_pitch_link"}
HEAD_ROOT = "head_yaw_link"
RGBD_MESH = "rgbd_head_front_link"


def fmt(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def short_joint_name(name: str, strip: str) -> str:
    name = name.removesuffix("_joint")
    return name.removeprefix(strip)


def mesh_names(element: ET.Element) -> set[str]:
    return {geom.get("mesh") for geom in element.iter("geom") if geom.get("mesh")}


def model_skeleton(source: ET.Element, model: str, meshes: set[str]) -> ET.Element:
    """A new ``<mujoco>`` with the vendor's compiler and defaults and only ``meshes``."""
    root = ET.Element("mujoco", model=model)
    compiler = copy.deepcopy(source.find("compiler"))
    compiler.set("meshdir", "meshes/")
    root.append(compiler)
    root.append(copy.deepcopy(source.find("option")))
    default = copy.deepcopy(source.find("default"))
    collision = default.find(".//default[@class='collision']/geom")
    collision.set("contype", "2")
    collision.set("conaffinity", "1")
    root.append(default)
    asset = ET.SubElement(root, "asset")
    for mesh in source.find("asset").findall("mesh"):
        if mesh.get("name") in meshes:
            asset.append(copy.deepcopy(mesh))
    return root


def effort_limits(source: ET.Element) -> dict[str, float]:
    return {
        joint.get("name"): float(joint.get("actuatorfrcrange").split()[1])
        for joint in source.iter("joint")
        if joint.get("actuatorfrcrange")
    }


def add_position_actuators(root: ET.Element, joints: list[tuple[str, float]]) -> None:
    actuator = root.find("actuator")
    if actuator is None:
        actuator = ET.SubElement(root, "actuator")
    for name, effort in joints:
        kp = KP_PER_NM * effort
        ET.SubElement(
            actuator,
            "position",
            name=name,
            joint=name,
            kp=f"{kp:g}",
            kv=f"{KV_PER_KP * kp:g}",
            forcerange=f"{-effort:g} {effort:g}",
            inheritrange="1",
        )


def rename_joints(subtree: ET.Element, strip: str, efforts: dict[str, float]) -> list[tuple[str, float]]:
    """Shorten every joint name under ``subtree``; ``(new name, effort)`` in tree order."""
    renamed = []
    for joint in subtree.iter("joint"):
        old = joint.get("name")
        new = short_joint_name(old, strip)
        joint.set("name", new)
        renamed.append((new, efforts[old]))
    return renamed


def camera_quat() -> list[float]:
    """Camera frame looking along the head's +x, image up along its +z."""
    # Columns: camera x (right) = head -y, camera y (up) = head +z, camera z
    # (backward, since a MuJoCo camera looks down -z) = head -x.
    mat = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat.flatten())
    return quat.tolist()


def write(root: ET.Element, name: str) -> Path:
    ET.indent(root, space="  ")
    path = ASSETS / name
    path.write_text(ET.tostring(root, encoding="unicode") + "\n")
    return path


def build_part(source, efforts, subtree_name: str, model: str, strip: str, sites) -> tuple[ET.Element, set[str]]:
    """``subtree_name``'s body moved to a model of its own, in the torso frame."""
    torso = source.find(".//body[@name='torso_link']")
    subtree = copy.deepcopy(torso.find(f"body[@name='{subtree_name}']"))
    meshes = mesh_names(subtree)
    root = model_skeleton(source, model, meshes)
    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(worldbody, "site", name="mount", pos="0 0 0", group="5")
    subtree.set("childclass", "x2")
    worldbody.append(subtree)
    joints = rename_joints(subtree, strip, efforts)
    for body_name, site in sites:
        subtree.find(f".//body[@name='{body_name}']").append(site)
    add_position_actuators(root, joints)
    return root, meshes


def foot_lift(path: Path) -> float:
    """How far the body model has to rise for its feet to clear the floor by ``FOOT_CLEARANCE``."""
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    lowest = math.inf
    for g in range(model.ngeom):
        if model.geom_contype[g] == 0:
            continue
        center, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
        rot = data.geom_xmat[g].reshape(3, 3)
        for corner in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3):
            z = (data.geom_xpos[g] + rot @ (center + corner * half))[2]
            lowest = min(lowest, z)
    return FOOT_CLEARANCE - lowest


def build_body(source, efforts) -> tuple[ET.Element, set[str]]:
    body_tree = copy.deepcopy(source.find("worldbody"))
    pelvis = body_tree.find("body[@name='pelvis']")
    torso = pelvis.find(".//body[@name='torso_link']")
    for name in (*ARM_ROOTS.values(), HEAD_ROOT):
        torso.remove(torso.find(f"body[@name='{name}']"))
    ET.SubElement(torso, "site", name="torso", pos="0 0 0", group="5")

    free = pelvis.find("freejoint")
    index = list(pelvis).index(free)
    pelvis.remove(free)
    planar = [
        ET.Element("joint", name="base_x", type="slide", axis="1 0 0", damping="0", armature="0", frictionloss="0"),
        ET.Element("joint", name="base_y", type="slide", axis="0 1 0", damping="0", armature="0", frictionloss="0"),
        ET.Element("joint", name="base_yaw", type="hinge", axis="0 0 1", damping="0", armature="0", frictionloss="0"),
    ]
    for offset, joint in enumerate(planar):
        pelvis.insert(index + offset, joint)

    meshes = mesh_names(body_tree)
    root = model_skeleton(source, "x2_ultra_body", meshes)
    root.append(body_tree)
    actuator = ET.SubElement(root, "actuator")
    ET.SubElement(actuator, "velocity", name="base_x", joint="base_x", kv=f"{BASE_KV_LINEAR:g}")
    ET.SubElement(actuator, "velocity", name="base_y", joint="base_y", kv=f"{BASE_KV_LINEAR:g}")
    ET.SubElement(actuator, "velocity", name="base_yaw", joint="base_yaw", kv=f"{BASE_KV_ANGULAR:g}")
    held = [
        (joint.get("name"), efforts[joint.get("name")])
        for joint in body_tree.iter("joint")
        if joint.get("name") in efforts
    ]
    add_position_actuators(root, held)
    return root, meshes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="Agibot's X2_URDF-v1.4.0 folder")
    args = parser.parse_args()

    source_file = args.source / VENDOR_FILE
    source = ET.parse(source_file).getroot()
    efforts = effort_limits(source)
    ASSETS.mkdir(parents=True, exist_ok=True)

    used: set[str] = set()
    body, meshes = build_body(source, efforts)
    used |= meshes
    body_path = write(body, "x2_body.xml")
    # The pelvis height is the vendor's plus whatever lifts the feet clear.
    meshes_dir = ASSETS / "meshes"
    meshes_dir.mkdir(exist_ok=True)
    for mesh in source.find("asset").findall("mesh"):
        shutil.copy2(args.source / "meshes" / mesh.get("file"), meshes_dir / mesh.get("file"))
    pelvis = body.find(".//body[@name='pelvis']")
    pos = [float(v) for v in pelvis.get("pos").split()]
    pos[2] += foot_lift(body_path)
    pelvis.set("pos", fmt(pos))
    write(body, "x2_body.xml")

    for side, root_name in ARM_ROOTS.items():
        flange = ET.Element("site", name="flange", pos="0 0 0", group="5")
        arm, meshes = build_part(
            source, efforts, root_name, f"x2_ultra_{side}_arm", f"{side}_",
            [(f"{side}_wrist_roll_link", flange)],
        )
        used |= meshes
        write(arm, f"x2_{side}_arm.xml")

    head_pitch = source.find(".//body[@name='head_pitch_link']")
    rgbd = next(g for g in head_pitch.findall("geom") if g.get("mesh") == RGBD_MESH)
    camera = ET.Element("site", name="camera", pos=rgbd.get("pos"), quat=fmt(camera_quat()), group="5")
    head, meshes = build_part(
        source, efforts, HEAD_ROOT, "x2_ultra_head", "head_", [("head_pitch_link", camera)]
    )
    used |= meshes
    write(head, "x2_head.xml")

    # Only the meshes some model uses ship with the plugin.
    files = {m.get("file") for m in source.find("asset").findall("mesh") if m.get("name") in used}
    for path in meshes_dir.iterdir():
        if path.name not in files:
            path.unlink()
    shutil.copy2(source_file, ASSETS / "x2_ultra_vendor.xml")
    shutil.copy2(args.source.parent / "LICENSE", ASSETS / "LICENSE-agibot-x2-model")
    print(f"Wrote x2_body, x2_left_arm, x2_right_arm and x2_head into {ASSETS}")


if __name__ == "__main__":
    main()
