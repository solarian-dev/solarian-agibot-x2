# solarian-agibot-x2

The [Agibot X2 Ultra](https://www.agibot.com/) humanoid for the Solarian
robotics framework: both arms with IK, the head, and the walking base, in
MuJoCo and on the robot, with its head camera, microphones and speaker.

## Installation

```bash
pip install solarian-agibot-x2
```

Or from source, next to `solarian-agibot`, `solarian-move` and `solarian-voice`:

```bash
pip install -e ../solarian-move -e ../solarian-voice -e ../solarian-agibot -e .
```

## Modules

| Module | Class | Components |
| --- | --- | --- |
| Left / right arm | `X2LeftArmModule`, `X2RightArmModule` | `shoulder_pitch`, `shoulder_roll`, `shoulder_yaw`, `elbow`, `wrist_yaw`, `wrist_pitch`, `wrist_roll`; IK axes `x` to `rz` in the torso frame |
| Head | `X2HeadModule` | `yaw`, `pitch` |
| Base | `X2BaseModule` | `x`, `y`, `yaw`: the planar pose in the odometry frame, commanded by a body twist |
| Head camera | `X2CameraModule` (`solarian_agibot_x2.camera`) | `camera` |

```python
from solarian.core import Robot
from solarian.sim import ModuleAttachment, SceneConfig
from solarian_agibot_x2 import X2_BODY_MJCF, X2_HEAD_MJCF, X2_LEFT_ARM_MJCF, X2_RIGHT_ARM_MJCF
from solarian_agibot_x2.module import X2BaseModule, X2HeadModule, X2LeftArmModule, X2RightArmModule


class MyX2(Robot):
    base = X2BaseModule()
    left_arm = X2LeftArmModule()
    right_arm = X2RightArmModule()
    head = X2HeadModule()

    scene = SceneConfig(
        world_mjcf="assets/sim_scene.xml",  # must set <option integrator="implicitfast"/>
        attachments=[
            ModuleAttachment(module="base", mjcf=X2_BODY_MJCF, prefix="body/"),
            ModuleAttachment(module="left_arm", mjcf=X2_LEFT_ARM_MJCF,
                             parent_site="body/torso", child_site="mount", prefix="left/"),
            ModuleAttachment(module="right_arm", mjcf=X2_RIGHT_ARM_MJCF,
                             parent_site="body/torso", child_site="mount", prefix="right/"),
            ModuleAttachment(module="head", mjcf=X2_HEAD_MJCF,
                             parent_site="body/torso", child_site="mount", prefix="head/"),
        ],
    )
```

`solarian install agibot-x2` seeds the module configs and the arm and head
poses and gestures from `solarian_agibot_x2/templates/`: `conf/skills/move.yaml`
and `conf/skills/gesture.yaml`, for `MoveSkill` and `GestureSkill` from
solarian-move.

## Simulation

The models are split from Agibot's X2 Ultra URDF (v1.4.0) by
`tools/build_models.py`. Each module owns its own model, mated at the torso.
`tests/test_models.py` checks that the parts put back together match the
vendor's robot link for link. In sim the body glides on planar joints instead
of walking: balance and footsteps are the robot's own locomotion controller's
job, and what Solarian commands is a velocity.

The meshes and models are Agibot's, under the Mulan Permissive Software
License v2 (`solarian_agibot_x2/assets/LICENSE-agibot-x2-model`).

## Hardware

On the robot, the modules talk to Agibot's SDK (AimDK X2 1.1.0), which is
ROS 2 Humble with Agibot's `aimdk_msgs` messages. Run the robot process on
the X2's development computer (PC2), inside Agibot's `aimdk-dev` container,
in a virtual environment on Ubuntu's Python 3.10 rather than conda, so that
`rclpy` and `aimdk_msgs` load. Agibot's own ROS 2 nodes already run on the
robot's other computers; the robot process joins them as a client.

```bash
podman exec -it aimdk-dev bash                  # ROS is sourced in its shells
source ~/aimdk/install/local_setup.bash
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install "solarian-agibot-x2[hardware,voice]"
solarian run-robot --deployment x2
```

The agibot-ti project's README walks through the whole setup: connecting,
building the container, and installing.

Each module's port is `<transport>:<module>`. The transport comes from the
deployment's `x2_transport`: `ros2` on the robot, `fake` for an X2 in memory
that takes the same commands. With `fake`, the whole hardware path runs on a
laptop with no robot and no ROS, and the camera sees black.

- **One bridge per robot process.** The X2 takes both arms and the head in
  one command, so every X2 bus in the process shares one bridge
  (`solarian_agibot_x2.bridge`). It publishes that command at 50 Hz, low-passed
  and limited to 2 rad/s. The modules therefore run as threads of the robot
  process, which is their default. A second process that tries to command the
  robot is refused.
- **Motion modes are switched for you.** The arms move only in
  `UPPERBODY_REMOTE_SPLIT`, the head only in `HEAD_ONLY`, and walking asks for
  stable stand. The bridge asks for the mode the latest command needs. The
  head waits while the arms have moved in the last 5 s. Nothing is switched
  while the robot is lying, hanging or damping: stand it up with its remote
  or app first.
- **Solarian mode or app mode.** Walking commands go out as the input
  source `sdk_solarian` at priority 65, over the app (60) and under the
  remote (80).
  - In Solarian mode the app's walking is not a takeover. The app cannot
    walk the robot while Solarian walks it, nor in the arm and head modes
    Solarian's gestures use. It still can while Solarian leaves the robot
    idle in stable stand, since the X2 arbitrates walking only between
    sources still sending, and Solarian does not react. The app's mode
    changes (stand, sit, lie down) and animations still work: the X2 does
    not rank those by source.
  - `AgibotAction.HAND_OVER` (the voice's "modo app" in agibot-ti) enters
    app mode: the bridge puts the robot in stable stand and commands
    nothing (`OPERATOR_TOOK_OVER` with `by`: `hand_over`) until it has stood
    still there for a minute (`HANDBACK_IDLE_S`), or the base module gets
    `AgibotAction.RESUME_CONTROL`; then `CONTROL_RESUMED`. Sitting it down
    and standing it up again keeps app mode.
- **Stopping it.** `AgibotAction.STOP_MOTION` to the base module stops the
  robot, whoever moves it. The bridge drops the arm and head targets, brakes
  its own walk, and asks for `STAND_DEFAULT` up to 3 times. It then commands
  nothing (`OPERATOR_TOOK_OVER` with `by`: `stopped`) until `RESUME_CONTROL` or
  `HAND_OVER`: not a motion ending, stable stand nor a minute of standing. It
  never asks for damping or zero torque, and asks for nothing when the robot
  reports it is not upright or in an uninterruptible transition.
  `AgibotEvent.MOTION_STOPPED` says how it ended: `standing` once the robot
  reports standing with nothing playing for 0.5 s, else a `reason`
  (`full_body_motion`, `not_upright`, `refused`, `unconfirmed`, the last two
  after 8 s). A full-body motion (LinkCraft's `onnx` ones) is left to end unless
  `stop_full_body_motion: true`, since Agibot documents no way to cut one that
  is sure to end standing. The log has each change in what the robot reports
  ("X2 reports ...") and each request with its answer. On the robot, a
  LinkCraft dance refused stable stand every time (code 109), so the setting
  did not cut it; the other stops are not tested there. Not an emergency stop.
- **The remote comes first.** When the remote takes walking (another input
  source but the app), or the mode changes without Solarian asking, the
  bridge stops commanding the arms, head and base and stops switching
  modes, except to put the robot in stable stand when the remote takes
  walking in an arm or head mode, where it cannot walk. Since v0.8 the
  robot moves between stable stand and `LOCOMOTION_DEFAULT` by itself as it
  starts and stops walking; that is not a takeover. The base module emits
  `AgibotEvent.OPERATOR_TOOK_OVER` (`by`: `rc`, ... or `mode`). A person
  putting the robot in stable stand (`STAND_DEFAULT`) with the remote or
  app gives Solarian the robot back, as does the robot standing still there
  for a minute after their walk, and so does `AgibotAction.RESUME_CONTROL`. So
  standing it up after a boot or damping needs nothing on Solarian's side.
- **The robot's own animations come first too.** While a preset motion plays
  (a wave or handshake from the app, or one of Agibot's assistant), the
  bridge sends nothing and asks for no mode, and takes the robot back when
  it ends (`OPERATOR_TOOK_OVER` with `by`: `motion`, then
  `CONTROL_RESUMED`). A wave from the app while Solarian streamed arm
  commands has left the robot refusing every mode change, even from the
  app, until a power cycle.
- **Torque off does not go limp.** Disabling a module's torque stops
  Solarian commanding it, and the robot's own controller holds the joints.
- **Base odometry is dead reckoning** from the twist sent, because the SDK
  publishes no pose for its walking controller.
- **Camera.** `X2CameraModule` reads the JPEG streams the SDK publishes, and
  its port names the sensor, e.g. `ros2:rgbd_head_front`. The raw streams are
  too heavy to cross between the robot's computers. When the stream stops for
  1 s the module sends black frames and the log says so, and how long it
  lasted once images come back; the rest of the robot carries on.
- **Voice.** `backend: agibot-x2` in solarian-voice uses the robot's
  microphones and speaker, and plays the session's voice as one stream that
  `STOP_SPEAKING` cuts off. `backend_options` in `conf/modules/voice.yaml`
  picks the microphones:

  ```yaml
  backend_options:
    input: raw              # or assistant
    mic_channel: 1          # 0-3, the robot's four microphones
    canceller: webrtc       # or localvqe
    localvqe_library: null  # liblocalvqe.so, for canceller: localvqe
    localvqe_model: null    # localvqe-v1.4-aec-200K-f32.gguf
    noise_suppression: true
    auto_gain_control: false
  ```

  - `raw` (the default; live engine at `live.audio_rate: 16000`) reads
    `/aima/hal/audio/capture`, which is always on: 4 microphones and 2
    channels of what the speaker plays. Solarian removes the robot's own voice
    in a process of its own, so the robot's busy process cannot starve it.
    - `canceller: webrtc` needs the `aec` extra
      (`pip install 'solarian-agibot-x2[aec]'`). The echo drops from -29 to
      about -62 dBFS, but while the robot talks the customer is muted too:
      its echo reaches the microphones 25 dB louder than they do, so they
      cannot interrupt it.
    - `canceller: localvqe` runs [LocalVQE](https://github.com/localai-org/LocalVQE)'s
      echo-only model, which keeps the customer's voice over the robot's
      (5 ms per 16 ms frame on one of PC2's cores). Build the library and
      download the model as the agibot-ti project's `deploy/x2/install.sh`
      does. Set `noise_suppression: false` and `auto_gain_control: true`:
      it leaves speech at about -47 dBFS, and WebRTC's noise suppression
      after it garbles the speech.
    - Without either, `live.duplex: half` mutes the input while the robot
      talks instead.
    On start the backend puts Agibot's assistant in `no_voice`
    (`SetAgentPropertiesRequest`, property 2), so it never listens for its
    wake word. Said outside stable stand, the wake word starts an animation
    that never ends, and the robot refuses every mode change until a power
    cycle.
  - `assistant` reads what Agibot's assistant hears: denoised, cut into
    utterances, and only after its wake word. Set property 2 to `only_voice`
    so one wake word keeps it listening, and wake it in stable stand. The
    chained engine needs this input. For the live engine the backend fills
    the gaps between utterances with silence.

Still to confirm on Agibot's simulator or the robot:
- whether the X2 walks in upper-body mode (`WALKS_IN_UPPER_BODY_MODE` in
  `bridge.py`);
- whether `hand_sub_mode` 0 with no hand targets leaves the hands alone.

## Development

```bash
pip install -e ".[dev]"
pytest tests
```
