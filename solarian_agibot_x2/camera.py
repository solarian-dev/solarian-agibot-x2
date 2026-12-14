"""The X2's head cameras, from the JPEG streams its SDK publishes.

The camera's ``port`` is ``<transport>:<sensor>``, like the joints'. The
sensor is its name under ``/aima/hal/sensor/``: ``rgb_head_front_center`` (the
forehead, 2688x1944), ``rgbd_head_front`` (the front RGB-D camera's colour
image, 1280x720 at 30 Hz, upside down), ``stereo_head_front_left`` (fisheye)
or ``rgb_head_rear`` (10 Hz). Only the compressed stream is read: Agibot warns
that the raw ones (about 90 MB/s) must not cross between the robot's
computers. On the ``fake`` transport the camera sees black. In sim the module
renders its ``sim:`` camera like any other.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict

import numpy as np

from solarian.core.camera import Camera
from solarian.core.camera_bus import CameraBus
from solarian.core.configs import ModuleConfig
from solarian.core.data import Data, ImageData
from solarian.core.execution import ExecutionMode
from solarian.core.module import Module

#: s a read waits for the first frame before it fails.
FIRST_FRAME_TIMEOUT_S = 3.0
#: s without a new frame before a read fails.
STALE_FRAME_S = 1.0


class X2CameraBus(CameraBus):
    def __init__(self, port: str, components: Dict[str, Camera], calibration=None):
        super().__init__(port, components, calibration)
        self.transport_name, self.sensor = port.split(":", 1)
        self._frame = threading.Condition()
        self._jpeg: bytes | None = None
        self._jpeg_at = -float("inf")
        self._subscription = None
        self._connected = False
        #: The JPEG is decoded at 1/scale, the most that still covers the configured size.
        self._scale: int | None = None

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self):
        if self.transport_name == "fake":
            self._connected = True
            return
        from sensor_msgs.msg import CompressedImage

        from solarian_agibot_x2 import ros

        # Kept once made, across reconnects: see ros.shared_node.
        if self._subscription is None:
            self._subscription = ros.shared_node().create_subscription(
                CompressedImage,
                f"/aima/hal/sensor/{self.sensor}/rgb_image/compressed",
                lambda msg: self.push(bytes(msg.data)),
                ros.qos(reliable=True, depth=2),
            )
        self._connected = True

    def disconnect(self):
        self._connected = False

    def push(self, jpeg: bytes) -> None:
        """A new compressed frame from the camera."""
        with self._frame:
            self._jpeg = jpeg
            self._jpeg_at = time.monotonic()
            self._frame.notify_all()

    def read(self, data_type: type[Data], component_names: list[str], normalize: bool = True) -> Dict[str, Any]:
        import cv2

        if not issubclass(data_type, ImageData):
            raise ValueError(f"X2CameraBus only supports ImageData, got {data_type}")
        if self.transport_name == "fake":
            cfg = next(iter(self.components.values())).cfg
            self.push(cv2.imencode(".jpg", np.zeros((cfg.height, cfg.width, 3), dtype=np.uint8))[1].tobytes())
        with self._frame:
            if self._jpeg is None and not self._frame.wait_for(
                lambda: self._jpeg is not None, timeout=FIRST_FRAME_TIMEOUT_S
            ):
                raise ConnectionError(f"no image from the X2's {self.port} camera in {FIRST_FRAME_TIMEOUT_S:.0f} s")
            jpeg, age = self._jpeg, time.monotonic() - self._jpeg_at
        if age > STALE_FRAME_S:
            raise ConnectionError(f"the X2's {self.port} camera sent nothing for {age:.1f} s")
        name = next(iter(self.components))
        cfg = self.components[name].cfg
        reduced = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), reduced[self._scale or 1])
        if frame is None:
            raise ValueError(f"the X2's {self.port} camera sent an image that is not a JPEG")
        if self._scale is None:
            # A 5 MP frame at full size costs the Orin tens of ms per decode.
            wide, tall = (cfg.height, cfg.width) if cfg.rotation in (90, -90) else (cfg.width, cfg.height)
            height, width = frame.shape[:2]
            self._scale = max((s for s in reduced if width // s >= wide and height // s >= tall), default=1)
        rotations = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, -90: cv2.ROTATE_90_COUNTERCLOCKWISE}
        if cfg.rotation in rotations:
            frame = cv2.rotate(frame, rotations[cfg.rotation])
        self.measured_capture_age = age
        return {name: self.archive_and_finish(name, frame, cfg)}

    def is_calibrated(self) -> bool:
        return True


class X2Camera(Camera):
    bus_class = X2CameraBus

    rgb_image = ImageData()


class X2CameraConfig(ModuleConfig):
    calibration_file: str | None = None


class X2CameraModule(Module):
    """One of the X2's head cameras."""

    kind: str = "camera"
    #: On the robot's one ROS node (ros.py), like the joints. OpenCV decodes
    #: the JPEG without holding the GIL.
    execution_mode = ExecutionMode.THREAD

    config_class = X2CameraConfig

    camera = X2Camera()

    def control_step(self):
        """Sensor-only: frames are published by ``update_observations``."""
