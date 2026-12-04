"""Shared configuration and lifecycle for the dual xArm7 entries."""
from contextlib import ExitStack, contextmanager

ARM_NAMES = ("left", "right")
JOINT_KEYS = tuple(f"J{i}.pos" for i in range(1, 8)) + ("gripper.pos",)
POSE_KEYS = tuple(f"pose.{key}" for key in ("x", "y", "z", "rx", "ry", "rz"))


def decode_arms(values, control_space):
    import draccus
    import lerobot_robot_ufactory  # noqa: F401
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
    from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
    from lerobot.robots import RobotConfig

    config = draccus.decode(RobotConfig, values)
    if config.type != "uf::multiple_robot" or set(config.robots) != set(ARM_NAMES):
        raise ValueError("Expected uf::multiple_robot with left and right arms")
    addresses = set()
    for name in ARM_NAMES:
        arm = config.robots[name]
        if arm.type != "uf::robot" or arm.robot_dof != 7 or arm.control_space != control_space:
            raise ValueError(f"{name} must be a seven-axis xArm in {control_space} mode")
        if not arm.robot_ip or arm.robot_ip in addresses:
            raise ValueError("Configure distinct robot_ip values for left and right")
        if arm.manual_mode:
            raise ValueError(f"{name}: manual_mode must be false")
        addresses.add(arm.robot_ip)
    return config


@contextmanager
def connected_arms(config):
    from lerobot_robot_ufactory.robots.utils import make_robot_from_config

    if any(arm.robot_ip in ("192.0.2.10", "192.0.2.11") for arm in config.robots.values()):
        raise ValueError("Replace both example robot_ip values with the bench addresses")
    group = make_robot_from_config(config)
    with ExitStack() as stack:
        for name in ARM_NAMES:
            arm = group.robots[name]
            stack.callback(arm.disconnect)
            arm.connect(calibrate=False, defer_motion=True)
        yield group


def enable_arms(group):
    for arm in group.robots.values():
        arm._check_motion_code("dual xArm start", arm.real_arm.set_state(0))
