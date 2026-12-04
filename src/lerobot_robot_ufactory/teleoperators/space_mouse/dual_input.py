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
GRIPPER_BUTTONS = CLOSE_GRIPPER | OPEN_GRIPPER
CHORD_WINDOW_S = 0.08
LINEAR_INPUT_SPEED_MM_S = 20.0
LINEAR_LOOKAHEAD_S = 0.2
ANGULAR_LOOKAHEAD_S = 0.2


class SpaceMouseButtonChord:
    """Reserve a two-button press for switching modes on this mouse."""

    def __init__(self):
        self.held = 0
        self.single_since = 0.0
        self.pending = 0
        self.chord = False
        self.mode_version = 0

    def update(self, held, pressed, now):
        held &= GRIPPER_BUTTONS
        if held == GRIPPER_BUTTONS or self.chord:
            if not self.chord:
                self.mode_version += 1
            self.chord = bool(held)
            self.held = self.pending = 0
            return 0, 0, True

        if held != self.held:
            self.single_since = now
            self.held = held
        self.pending |= pressed & GRIPPER_BUTTONS
        if held and now - self.single_since < CHORD_WINDOW_S:
            return 0, 0, False
        taps = self.pending
        self.pending = 0
        return held, taps, False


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


def target(name, inputs, obs, arm, fps, *, position_lock=None, orientation_lock=None,
           linear_speed_mm_s=LINEAR_INPUT_SPEED_MM_S, rotation_speed_deg_s=15.0):
    axes, held, pressed = inputs
    axes = np.where(np.abs(axes) >= 0.08, axes, 0)
    if position_lock is not None:
        axes[:3] = 0
    if orientation_lock is not None:
        axes[3:] = 0
    buttons = held | pressed
    grip_direction = 0
    if arm.gripper_type != 0:
        grip_direction = bool(buttons & CLOSE_GRIPPER) - bool(buttons & OPEN_GRIPPER)
    if not axes.any() and not grip_direction:
        return None
    pose = np.array([obs[f"{name}.{key}"] for key in POSE_KEYS], dtype=float)
    if not np.isfinite(pose).all():
        raise ValueError(f"{name}: invalid TCP feedback")
    if position_lock is not None:
        pose[:3] = position_lock
    if orientation_lock is not None:
        pose[3:] = orientation_lock
    translation = axes[:3]
    # Give mode 7's planner a short target lead even at small stick deflections.
    # Bound the total position step, including diagonal inputs.
    distance = linear_speed_mm_s * LINEAR_LOOKAHEAD_S
    offset = translation * (distance / max(1.0, np.linalg.norm(translation)))
    if pose[2] >= arm.min_tcp_z_mm:
        offset[2] = max(offset[2], arm.min_tcp_z_mm - pose[2])
    pose[:3] += offset
    if pose[2] < arm.min_tcp_z_mm:
        return None
    angular_input = axes[3:]
    if angular_input.any():
        from .rotation import sdk_rpy_pose
        from lerobot_robot_ufactory.robots.uf_robot.local_kinematics import xarm_rpy_transform

        angles = angular_input * np.deg2rad(10 / fps)
        if position_lock is not None:
            lead_deg = rotation_speed_deg_s * ANGULAR_LOOKAHEAD_S
            angles = angular_input * (np.deg2rad(lead_deg) / max(1.0, np.linalg.norm(angular_input)))
        rotation = xarm_rpy_transform(np.r_[np.zeros(3), angles])
        goal = xarm_rpy_transform(pose)
        goal[:3, :3] = rotation[:3, :3] @ goal[:3, :3]
        pose[3:] = sdk_rpy_pose(goal)[3:]
    command = {f"{name}.{key}": float(value) for key, value in zip(POSE_KEYS, pose)}
    command["_pose_is_rpy"] = True
    if arm.gripper_type != 0:
        gripper = float(obs[f"{name}.gripper.pos"])
        if not np.isfinite(gripper) or not 0 <= gripper <= 1:
            raise ValueError(f"{name}: invalid gripper feedback")
        # Targets advance from the last accepted position at the gripper's update rate.
        interval = max(1 / fps, arm.gripper_command_interval_s)
        step = grip_direction * arm.manual_gripper_speed * interval
        command[f"{name}.gripper.pos"] = float(np.clip(gripper + step, 0, 1))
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


