"""Convert a homogeneous transform to SDK Cartesian constants."""
import numpy as np


def sdk_rpy_pose(target: np.ndarray) -> list[float]:
    """SDK IK/Cartesian targets use Rz(yaw) Ry(pitch) Rx(roll), mm and radians."""
    rotation = target[:3, :3]
    cos_pitch = np.hypot(rotation[0, 0], rotation[1, 0])
    pitch = np.arctan2(-rotation[2, 0], cos_pitch)
    if cos_pitch > 1e-8:
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = np.arctan2(-rotation[1, 2], rotation[1, 1])
        yaw = 0.0
    return [*target[:3, 3].tolist(), float(roll), float(pitch), float(yaw)]
