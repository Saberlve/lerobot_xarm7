from dataclasses import dataclass, field
from lerobot.robots import RobotConfig
from .uf_robot_config import UFRobotConfig

@RobotConfig.register_subclass("uf::multiple_robot")
@dataclass
class MultipleUFRobotConfig(RobotConfig):
    robots: dict[str, RobotConfig] = field(
        default_factory=lambda: {}
    )
    async_connect: bool = True
    async_configure: bool = True
    async_action: bool = False
    cameras_args: dict = None
    prefix_camera_names: bool = True

    def __post_init__(self):
        super().__post_init__()
        self.id = 'multiple_uf_robot' if self.id is None else self.id
        if not self.prefix_camera_names:
            names = [name for robot in self.robots.values() for name in getattr(robot, "cameras", {})]
            if len(names) != len(set(names)):
                raise ValueError("Unprefixed camera names must be unique across arms")
