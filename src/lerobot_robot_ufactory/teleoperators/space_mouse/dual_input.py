"""Two independent SpaceMouse links from the RoboStage USB client."""
import select
import socket
from struct import Struct
import time

import numpy as np

ARM_NAMES = ("left", "right")
POSE_KEYS = tuple(f"pose.{key}" for key in ("x", "y", "z", "rx", "ry", "rz"))

SAMPLE = Struct("!6fII")
CLOSE_GRIPPER = 1 << 0
OPEN_GRIPPER = 1 << 1


def sample(connection):
    connection.sendall(b"S")
    deadline = time.monotonic() + 0.15
    packet = bytearray()
    while len(packet) < SAMPLE.size:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("SpaceMouse sample deadline expired")
        connection.settimeout(remaining)
        data = connection.recv(SAMPLE.size - len(packet))
        if not data:
            raise ConnectionError("SpaceMouse client disconnected")
        packet.extend(data)
    *axes, held, pressed = SAMPLE.unpack(packet)
    if not np.isfinite(axes).all() or np.max(np.abs(axes)) > 1:
        raise ValueError("Invalid SpaceMouse axes")
    return np.asarray(axes), held, pressed


def target(name, inputs, obs, arm, fps):
    axes, held, pressed = inputs
    axes = np.where(np.abs(axes) >= 0.08, axes, 0)
    buttons = held | pressed
    grip = None
    if arm.gripper_type != 0:
        if buttons & CLOSE_GRIPPER:
            grip = 1.0
        elif buttons & OPEN_GRIPPER:
            grip = 0.0
    if not axes.any() and grip is None:
        return None
    pose = np.array([obs[f"{name}.{key}"] for key in POSE_KEYS], dtype=float)
    if not np.isfinite(pose).all():
        raise ValueError(f"{name}: invalid TCP feedback")
    pose[:3] += axes[:3] * (20 / fps)
    if pose[2] < arm.min_tcp_z_mm:
        return None
    if axes[3:].any():
        from .rotation import sdk_rpy_pose
        from lerobot_robot_ufactory.robots.uf_robot.local_kinematics import xarm_rpy_transform

        rotation = xarm_rpy_transform(np.r_[np.zeros(3), axes[3:] * np.deg2rad(10 / fps)])
        goal = xarm_rpy_transform(pose)
        goal[:3, :3] = rotation[:3, :3] @ goal[:3, :3]
        pose[3:] = sdk_rpy_pose(goal)[3:]
    command = {f"{name}.{key}": float(value) for key, value in zip(POSE_KEYS, pose)}
    command["_pose_is_rpy"] = True
    if arm.gripper_type != 0:
        gripper = float(obs[f"{name}.gripper.pos"])
        if not np.isfinite(gripper) or not 0 <= gripper <= 1:
            raise ValueError(f"{name}: invalid gripper feedback")
        command[f"{name}.gripper.pos"] = gripper if grip is None else grip
    return command


def listen(port, stack):
    listener = stack.enter_context(socket.socket())
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", port))
    listener.listen(1)
    return listener


def poll_inputs(listeners, clients, *, tolerate_disconnect=False):
    initial = {}
    for name, listener in listeners.items():
        if name not in clients and select.select([listener], [], [], 0)[0]:
            clients[name], _ = listener.accept()
        if name in clients:
            try:
                initial[name] = sample(clients[name])
            except (OSError, ValueError):
                clients.pop(name).close()
                if not tolerate_disconnect:
                    raise
    return initial


def centered(inputs):
    return len(inputs) == len(ARM_NAMES) and all(
        not held and np.max(np.abs(axes)) < 0.08 for axes, held, _ in inputs.values()
    )


def wait_ready(listeners, clients, fps):
    while not centered(poll_inputs(listeners, clients, tolerate_disconnect=True)):
        time.sleep(1 / fps)


def close_clients(clients):
    for client in clients.values():
        client.close()


