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

import logging
import math
import time
from typing import Any, Dict

import numpy as np

from solarian.core.camera import Camera
from solarian.core.camera_bus import CameraBus
from solarian.core.configs import ModuleConfig
from solarian.core.data import Data, ImageData
from solarian.core.execution import ExecutionMode
from solarian.core.module import Module
from solarian_agibot.camera import LatestFrame, rotate

logger = logging.getLogger(__name__)

#: s between warnings while the camera sends nothing.
WARN_EVERY_S = 10.0


class X2CameraBus(CameraBus):
    def __init__(self, port: str, components: Dict[str, Camera], calibration=None):
        super().__init__(port, components, calibration)
        self.transport_name, self.sensor = port.split(":", 1)
        self.latest = LatestFrame()
        #: Since when reads have found no usable frame, None while they do.
        self._lost_at: float | None = None
        self._warned_at = -math.inf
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
                lambda msg: self.latest.push(bytes(msg.data)),
                ros.qos(reliable=True, depth=2),
            )
        self._connected = True

    def disconnect(self):
        self._connected = False

    def read(self, data_type: type[Data], component_names: list[str], normalize: bool = True) -> Dict[str, Any]:
        """The latest frame, or a black one while the camera sends none.

        The robot goes without its camera rather than stop: a module that
        raises ends the robot's process, and with it the voice's "detenete".
        """
        if not issubclass(data_type, ImageData):
            raise ValueError(f"X2CameraBus only supports ImageData, got {data_type}")
        name = next(iter(self.components))
        cfg = self.components[name].cfg
        try:
            frame, age = self._read_frame(cfg)
            if self._lost_at is not None:
                logger.info("The X2's %s camera sends images again, after %.1f s", self.port, time.monotonic() - self._lost_at)
                self._lost_at = None
        except ConnectionError as exc:
            now = time.monotonic()
            if self._lost_at is None:
                self._lost_at, self._warned_at = now, -math.inf
            if now - self._warned_at > WARN_EVERY_S:
                self._warned_at = now
                logger.warning("%s; sending black frames until it does", exc)
            frame, age = np.zeros((cfg.height, cfg.width, 3), dtype=np.uint8), 0.0
        self.measured_capture_age = age
        return {name: self.archive_and_finish(name, frame, cfg)}

    def _read_frame(self, cfg) -> tuple[np.ndarray, float]:
        """The camera's latest frame, decoded and rotated, and its age in s."""
        import cv2

        if self.transport_name == "fake":
            return np.zeros((cfg.height, cfg.width, 3), dtype=np.uint8), 0.0
        jpeg, age = self.latest.get(f"the X2's {self.port} camera")
        reduced = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}
        # imdecode raises on no bytes at all, and returns None on a broken image.
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), reduced[self._scale or 1]) if jpeg else None
        if frame is None:
            raise ConnectionError(f"the X2's {self.port} camera sent an image that is not a JPEG")
        if self._scale is None:
            # A 5 MP frame at full size costs the Orin tens of ms per decode.
            wide, tall = (cfg.height, cfg.width) if cfg.rotation in (90, -90) else (cfg.width, cfg.height)
            height, width = frame.shape[:2]
            self._scale = max((s for s in reduced if width // s >= wide and height // s >= tall), default=1)
        return rotate(frame, cfg.rotation), age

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
