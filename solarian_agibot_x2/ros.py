"""The X2's ROS 2 side. The only module that imports ``rclpy``.

It runs on the robot's development computer (PC2), in the environment
Agibot's SDK sets up: ROS 2 Humble and the built ``aimdk_msgs`` workspace
sourced before ``solarian run-robot``. Nothing else in the plugin needs ROS,
so the sim and the tests run anywhere.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

_lock = threading.Lock()
_node: Any = None


def shared_node() -> Any:
    """This process's ROS node, spinning on a daemon thread.

    One per process. Agibot asks for no more than two new nodes a second
    while the robot balances, because DDS discovery competes with its
    motion controller.
    """
    global _node
    with _lock:
        if _node is None:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor

            if not rclpy.ok():
                rclpy.init()
            node = rclpy.create_node(f"solarian_{os.getpid()}")
            executor = SingleThreadedExecutor()
            executor.add_node(node)
            threading.Thread(target=executor.spin, name="ros", daemon=True).start()
            _node = node
        return _node


def qos(*, reliable: bool, transient_local: bool = False, depth: int = 10) -> Any:
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=depth,
        reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL if transient_local else DurabilityPolicy.VOLATILE,
    )


def now_msg() -> Any:
    return shared_node().get_clock().now().to_msg()


def call(client: Any, request: Any, header: Any, attempts: int = 8, timeout_s: float = 0.25) -> Any:
    """Call a service the way Agibot's examples do, re-sending until answered.

    A request between the robot's computers is sometimes lost, and the
    vendor's answer is to send it again with a fresh stamp. ``header`` is the
    request's header, whose ``stamp`` each attempt renews.
    """
    if not client.wait_for_service(timeout_sec=2.0):
        raise TimeoutError(f"the service {client.srv_name} is not available")
    for _ in range(attempts):
        header.stamp = now_msg()
        future = client.call_async(request)
        deadline = time.monotonic() + timeout_s
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.005)
        if future.done():
            return future.result()
        client.remove_pending_request(future)
    raise TimeoutError(f"{client.srv_name} did not answer in {attempts} attempts")
