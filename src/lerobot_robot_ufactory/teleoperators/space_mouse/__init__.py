#!/usr/bin/env python

from .space_mouse_config import SpaceMouseTeleopConfig
from .space_mouse import SpaceMouseTeleop

from .dual_teleop import DualSpaceMouseConfig, DualSpaceMouseTeleop

# LeRobot discovers the driver by removing "Config" from the config class name.
DualSpaceMouse = DualSpaceMouseTeleop
